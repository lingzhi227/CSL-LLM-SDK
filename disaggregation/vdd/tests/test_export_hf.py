"""Needs torch and transformers 5; skipped without them.  Tiny random GPT-OSS models on the CPU, no checkpoint."""
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from vdd.send import Source, send
from vdd.state import State, to_f16
from vdd.wire import LoopbackServer

try:
    import torch
    from transformers import DynamicCache, GptOssConfig, GptOssForCausalLM
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding, apply_rotary_pos_emb
    from vdd import export_hf as X
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "torch and transformers are not installed")
class TestExport(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.cfg = GptOssConfig(num_hidden_layers=4, hidden_size=128, intermediate_size=64, num_local_experts=4, num_experts_per_tok=2,
                                num_attention_heads=8, num_key_value_heads=2, head_dim=64, vocab_size=300, sliding_window=16)
        self.P = torch.randint(0, 300, (40,)).tolist()

    def model(self, dtype):
        torch.manual_seed(2)
        return GptOssForCausalLM(self.cfg).eval().to(dtype)

    def cache(self): return DynamicCache(config=self.cfg)

    def decode(self, m, cache, tok, n=8):
        out = []
        with torch.no_grad():
            for _ in range(n):
                y = m(torch.tensor([[tok]]), past_key_values=cache, use_cache=True).logits[0, -1]
                out.append(y)
                tok = int(y.argmax())
        return torch.stack(out)

    def test_round_trip_over_the_wire(self):
        for dtype in (torch.float32, torch.bfloat16):
            m, c = self.model(dtype), self.cache()
            with torch.no_grad():
                m(torch.tensor([self.P[:-1]]), past_key_values=c, use_cache=True)
            st = X.export(c, self.P[:-1], "tiny", "r", "test")
            self.assertEqual(st.header, X.header(self.cfg, self.P[:-1], dtype, "tiny", "r", "test"))
            with tempfile.TemporaryDirectory() as d:
                v = LoopbackServer(Path(d) / "s")
                send(Source(st), v.connect, 2, chunk=3000)
                v.close()
                c2 = X.import_cache(State.load(Path(d) / "s"), self.cache())
            a, b = self.decode(m, c, self.P[-1]), self.decode(m, c2, self.P[-1])
            self.assertTrue(torch.equal(a, b), dtype)

    def test_live_equals_export(self):
        m, c = self.model(torch.bfloat16), self.cache()
        live = X.Live(m, self.P[:-1], "tiny", "r", "test")
        with tempfile.TemporaryDirectory() as d:
            v = LoopbackServer(Path(d) / "s")
            t = threading.Thread(target=lambda: send(live.source, v.connect, 2, chunk=3000))
            t.start()
            live.run(c)
            t.join()
            v.close()
            got = State.load(Path(d) / "s")
            want = X.export(c, self.P[:-1], "tiny", "r", "test")
            self.assertEqual(got.header, want.header)
            for k in want.arrays:
                np.testing.assert_array_equal(np.asarray(got.arrays[k]), want.arrays[k])

    def test_rotation_is_the_engines(self):
        """The keys a GPU caches and the keys the wafer stores are rotated alike (frequencies, YaRN scale, pairs, signs)."""
        try:
            from vdd import gptoss
            gptoss.sdk()
            from models.gptoss20b.ref import rope
            from models.gptoss20b.ref.pool_engine import DIMS
        except ImportError:
            self.skipTest("models/gptoss20b of the repository is missing")
        cfg = GptOssConfig()                                                    # the 20B model's own rotary settings
        emb = GptOssRotaryEmbedding(cfg)
        r = np.random.default_rng(0)
        for p in (0, 1, 127, 4095, 4096, 32000, 130000):
            k = r.normal(size=64).astype(np.float32)
            cos, sin = emb(torch.zeros(1, 1, 1), torch.tensor([[p]]))
            hf = apply_rotary_pos_emb(torch.from_numpy(k)[None, None, None], torch.from_numpy(k)[None, None, None], cos, sin)[1][0, 0, 0].numpy()
            mine = np.empty(64, np.float32)
            for c in range(4):                                                  # what a band PE does with its 16 values (ref/pool_engine.band_in)
                cs, sn = rope.cos_sin(p, rope.INV_FREQ[8 * c:8 * c + 8])
                x = k[DIMS[c]]
                a, b = x[:8], x[8:]
                mine[DIMS[c]] = np.concatenate([a * cs, b * cs]) + np.concatenate([b * -sn, a * sn])
            np.testing.assert_allclose(mine, hf, atol=2e-6, err_msg=f"position {p}")

    def test_bf16_cache_for_the_wafer(self):
        """The wafer stores f16.  BF16 keys and values convert without overflow; only tiny values lose bits."""
        m, c = self.model(torch.bfloat16), self.cache()
        with torch.no_grad():
            m(torch.tensor([self.P]), past_key_values=c, use_cache=True)
        st = X.export(c, self.P, "tiny", "r", "test")
        y, info = to_f16(st.arrays["kv_k.1"], "bf16")
        self.assertEqual((y.dtype, y.shape, info["overflow"]), (np.float16, (40, 2, 64), 0))


if __name__ == "__main__":
    unittest.main()
