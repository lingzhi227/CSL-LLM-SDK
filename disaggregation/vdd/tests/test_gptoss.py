"""The adapter for the real GPT-OSS engine, without a wafer: what the host would write into the PEs is recorded, read back with the PE program's own
counters, and decoded with the engine's bit-exact emulator (models/gptoss20b/ref/region_engine.py).  Random small weights, real layouts.
Needs the repository's models/gptoss20b and numpy."""
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from vdd import gptoss as A
from vdd.send import Source, send
from vdd.state import State, StateError
from vdd.wire import LoopbackServer

try:
    A.sdk()
    from models.gptoss20b.gen import pack
    from models.gptoss20b.gen.wafer import WaferPlan
    from models.gptoss20b.host.device import Region
    from models.gptoss20b.ref import region_engine as ref
    HAVE = True
except ImportError as e:
    HAVE, WHY = False, str(e)

W, H, VC = 48, 16, 8
BLOCKS = ["ewmfm", "wmfm", "wmfm", "wmfmh"]


def bf16(x):
    """f32 values that BF16 holds exactly, so that every weight is exact in f16 2^k too."""
    return (np.asarray(x, np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)


def spread(r, *s, scale=1.0):
    return bf16(r.choice([-1, 1], s) * r.uniform(0.05, 1.0, s) * scale)


def blocks(seed=1):
    r = np.random.default_rng(seed)
    hid, inter, G = 8 * H, 8 * W, W // pack.GW
    out, l = [], 0
    for b in BLOCKS:
        row = []
        for k in b:
            if k == "m":
                row.append(pack.MoeLayer(norm=spread(r, hid), router=spread(r, 32, hid, scale=2.0 ** -3), router_b=spread(r, 32, scale=0.1),
                                         gu=r.integers(0, 16, (32, 2 * inter, hid), np.uint8), gu_s=r.integers(116, 120, (32, 2 * inter, hid // 32), np.uint8),
                                         gu_b=spread(r, 32, 2 * inter, scale=0.1), down=r.integers(0, 16, (32, hid, inter), np.uint8),
                                         down_s=r.integers(114, 118, (32, hid, inter // 32), np.uint8), down_b=spread(r, 32, hid, scale=0.05)))
            elif k in "wf":
                s = 1 / np.sqrt(hid)
                row.append(pack.AttnLayer(full=k == "f", norm=spread(r, hid), q=spread(r, 512 * G, hid, scale=6 * s), k=spread(r, 64 * G, hid, scale=6 * s),
                                          v=spread(r, 64 * G, hid, scale=4 * s), o=spread(r, hid, 512 * G, scale=0.1), q_b=spread(r, 512 * G, scale=0.1),
                                          k_b=spread(r, 64 * G, scale=0.1), v_b=spread(r, 64 * G, scale=0.1), o_b=spread(r, hid, scale=0.05),
                                          sinks=spread(r, 8 * G)))
                l += 1
            else:
                w = (spread(r, W * VC, hid, scale=1.0 if k == "e" else 0.5).view(np.uint32) >> 16).astype(np.uint16)
                row.append(pack.Embedding(w, 9) if k == "e" else pack.Head(spread(r, hid), w, 9))
        out.append(row)
    return out


def run(wafer, bl, caches, tok, t):
    """One token through the emulated wafer: next token and all logits."""
    h = ref.emb_block(wafer.regions[0], bl[0][0], tok)
    for r, (p, b) in enumerate(zip(wafer.regions, bl)):
        h, _ = ref.run_region(p, b[1 if r == 0 else 0:-1 if r == 3 else None], h, t, caches[r])
    return ref.head_block(wafer.regions[3], bl[3][-1], h)


def empty(bl, T):
    return [[(np.zeros((T, b.groups, 64), np.float16), np.zeros((T, b.groups, 64), np.float16)) for b in x if isinstance(b, pack.AttnLayer)] for x in bl]


def export(wafer, caches, tokens, keep=127) -> State:
    """What a GPU would send: full layers whole, window layers the last `keep` positions."""
    T, e = len(tokens), []
    for layers, c in zip(A.attention_layers(wafer), caches):
        for (l, full), (K, V) in zip(layers, c):
            a = 0 if full else max(0, T - keep)
            e += [("kv_k" if full else "win_k", l, "f16", K[a:T].copy(), a), ("kv_v" if full else "win_v", l, "f16", V[a:T].copy(), a)]
    return State.build(A.NAME, A.REVISION, "wafer-emulator", tokens, e)


@unittest.skipUnless(HAVE, "models/gptoss20b of the repository is missing")
class TestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a = dict(R=6, segs=((0, 2, 1), (0, 6, 4)), vc=VC)
        cls.wafer = WaferPlan(W, H, BLOCKS, edge=True, **a)                     # one KV group
        cls.wide = WaferPlan(180, H, BLOCKS, **a)                               # four groups on both sides of the stream column, as in production

    def engine(self, mem, wafer=None):
        wafer = wafer or self.wafer
        regs = [Region(mem, p, [], at) for p, at in zip(wafer.regions, wafer.at)]
        return types.SimpleNamespace(regions=regs, dev=mem, max_positions=600)

    def test_same_memory_as_the_engines_own_entry(self):
        """Region.set_position is tested on the CS-3 by the engine's authors.  Both ways of writing must leave the same words in the same PEs."""
        rng = np.random.default_rng(5)
        for w, t in [(self.wafer, t) for t in (0, 1, 44, 91, 134, 136, 300, 589)] + [(self.wide, 0), (self.wide, 333)]:
            G = len(w.regions[0].group_x)
            caches = [[(rng.normal(size=(t, G, 64)).astype(np.float16), rng.normal(size=(t, G, 64)).astype(np.float16)) for _ in ls]
                      for ls in A.attention_layers(w)]
            st = export(w, caches, rng.integers(0, 300, t), keep=128)
            m1, m2 = A.Memory(), A.Memory()
            e1, e2 = self.engine(m1, w), self.engine(m2, w)
            info = A.load(e1, w, st)
            for reg, ls, c in zip(e2.regions, A.attention_layers(w), caches):
                reg.attn = [types.SimpleNamespace(full=f) for _, f in ls]
                reg.set_position(t, c, init=False)
            m2.launch("f_init", 0)
            self.assertEqual(m1.launches, m2.launches)
            self.assertEqual(m1.pe.keys(), m2.pe.keys(), t)
            for k in m1.pe:
                np.testing.assert_array_equal(m1.pe[k], m2.pe[k], err_msg=f"t {t} {k}")
            self.assertLess(m1.copies, m2.copies)
            self.assertEqual(info["copies"], m1.copies)

    def test_decode_from_a_transferred_state(self):
        """Emulated prefill, state over a loopback connection, into the recorded PE memories, back out with the PEs' counters, emulated decode:
        tokens and every logit equal the uninterrupted run."""
        bl = blocks()
        rng = np.random.default_rng(2)
        V, n, new = W * VC, 140, 4                                             # beyond the window (128) and into the second fill segment
        prompt = rng.integers(0, V, n).tolist()
        T = n + new
        c = empty(bl, T)
        toks, want = [], []
        snap = None
        for t in range(T - 1):
            if t == n - 1:
                snap = [[(K.copy(), v.copy()) for K, v in x] for x in c]
            tok = prompt[t] if t < n else toks[-1]
            nxt, logits = run(self.wafer, bl, c, tok, t)
            if t >= n - 1:
                toks.append(nxt)
                want.append(logits)
        st = export(self.wafer, snap, prompt[:-1])
        with tempfile.TemporaryDirectory() as d:
            v = LoopbackServer(Path(d) / "s")
            send(Source(st), v.connect, 3, chunk=5000, window=20000)
            v.close()
            got = State.load(Path(d) / "s")
            mem = A.Memory()
            e = self.engine(mem)
            A.load(e, self.wafer, got, tokens=prompt)
        c2 = [A.read_back(mem, reg, ls, n - 1, T) for reg, ls in zip(e.regions, A.attention_layers(self.wafer))]
        tok, out = prompt[-1], []
        for i in range(new):
            nxt, logits = run(self.wafer, bl, c2, tok, n - 1 + i)
            np.testing.assert_array_equal(logits, want[i])
            out.append(nxt)
            tok = nxt
        self.assertEqual(out, toks)
        # the check can fail: one value of one layer moved to the neighbouring slot
        c3 = [A.read_back(mem, reg, ls, n - 1, T) for reg, ls in zip(e.regions, A.attention_layers(self.wafer))]
        K = c3[1][1][0]
        K[[3, 4]] = K[[4, 3]]
        self.assertFalse(np.array_equal(run(self.wafer, bl, c3, prompt[-1], n - 1)[1], want[0]))

    def test_read_state_is_the_inverse(self):
        rng = np.random.default_rng(8)
        for w, t in ((self.wafer, 1), (self.wafer, 127), (self.wafer, 300), (self.wide, 200)):
            G = len(w.regions[0].group_x)
            caches = [[(rng.normal(size=(t, G, 64)).astype(np.float16), rng.normal(size=(t, G, 64)).astype(np.float16)) for _ in ls]
                      for ls in A.attention_layers(w)]
            st = export(w, caches, rng.integers(0, 300, t))
            e = self.engine(A.Memory(), w)
            A.load(e, w, st)
            back = A.read_state(e, w, st["tokens"], numerics="wafer-emulator")
            self.assertEqual(back.header, st.header)
            for k in st.arrays:
                np.testing.assert_array_equal(back.arrays[k], st.arrays[k], err_msg=k)

    def test_the_self_transfer_experiment(self):
        """The script that will run on the CS-3, against an engine made of the emulator and recorded PE memories."""
        from vdd.self_transfer import self_transfer
        test, bl, wafer = self, blocks(4), self.wafer

        class Emulated:
            """host/device.Engine's interface.  Between calls the conversation exists only in the recorded memories."""
            max_positions = 600

            def __init__(self):
                self.dev = A.Memory()
                self.regions = test.engine(self.dev).regions
                self.t = 0

            def new_conversation(self):
                self.dev.launch("f_init", 1)
                self.t = 0

            def _run(self, ids, new):
                if self.dev.launches[-1] == ("f_init", 0):                     # the position comes from what the host wrote
                    reg = self.regions[0]
                    x, y = reg.at.xy(reg.plan.group_x[0], reg.plan.RH)
                    self.t = int(self.dev.pe["ctl", x, y][0])
                T, out = self.t + len(ids) + new, []
                c = [A.read_back(self.dev, r, ls, self.t, T) for r, ls in zip(self.regions, A.attention_layers(wafer))] if self.t else empty(bl, T)
                feed = list(ids)
                while feed:
                    for x in feed:
                        nxt, _ = run(wafer, bl, c, x, self.t)
                        self.t += 1
                    if len(out) < new:
                        out.append(nxt)
                    feed = out[-1:] if len(out) < new else []
                toks = [0] * self.t                                             # (not looked at)
                cut = [[(K[:self.t], V[:self.t]) for K, V in x] for x in c]
                A.load(self, wafer, export(wafer, cut, toks))                   # as the PEs would hold it now
                self.dev.launches.append(("run",))
                return out

            def feed(self, ids):
                self._run(ids, 0)
                return 0

            def turn(self, ids, new, stops=()): return self._run(ids, new), None, 0
        prompt = np.random.default_rng(6).integers(0, W * VC, 50).tolist()
        r = self_transfer(Emulated(), wafer, prompt, 5)
        self.assertTrue(r["equal"] and r["loaded_bits_equal"], r)
        self.assertEqual((r["generated"], r["first_difference"]), (5, None))
        self.assertGreater(r["copied_bytes"], r["state_bytes"])                 # whole PEs travel, filled or not

    def test_refusals(self):
        c = empty(blocks(), 20)
        st = export(self.wafer, c, list(range(20)))
        e = self.engine(A.Memory())
        with self.assertRaisesRegex(StateError, "other tokens"):
            A.load(e, self.wafer, st, tokens=[5] * 30)
        with self.assertRaisesRegex(StateError, "runs"):
            A.load(e, self.wafer, st, revision="main")
        e.max_positions = 10
        with self.assertRaisesRegex(StateError, "holds"):
            A.load(e, self.wafer, st)
        short = export(self.wafer, empty(blocks(), 200), list(range(200)), keep=100)
        e.max_positions = 600
        with self.assertRaisesRegex(StateError, "127"):
            A.load(e, self.wafer, short)


if __name__ == "__main__":
    unittest.main()
