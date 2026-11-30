"""CPU stand-in for the wafer: the pinned reference's 64 decoder layers, one position per call.

Runs only where torch and the pinned CPU reference (models/qwen38-singlewse/reference of
github.com/lingzhi227/csl-llm-sdk) are installed.
It uses the reference unchanged — official Transformers Qwen3_5 layer classes
(reference/full/pinned.py) and the original FP8 tensors with group-128 W8A8
(reference/full/checkpoint.py) — and binds the layers once (24 GB of RAM).

Purpose: test the host loop (host/loop.py) end to end, and give the device's
tolerance gate a sequential-prefill oracle (the reference's own run prefills the
prompt in one chunk, which rounds differently from one position at a time).

KV format (`kv`): 'bf16' keeps the reference's bf16 cache (the official model). 'fp8' stores
the K and V of the 16 full-attention layers through the device's FP8 codec (host/kv_codec.py =
ref/kv_pages.py 'fp8': E4M3 codes and an E8M0 scale per 32 dims) when they are written to
the cache. That is a hook on DynamicLayer.update, which Qwen3_5Attention calls after
k_norm + RoPE for K and after v_proj for V. Attention then reads only the stored values,
those of the current position included, as on the device.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


KV_FORMATS = ("bf16", "fp8")


class ReferenceDevice:
    def __init__(self, model_dir, reference_dir, tensors_json, threads=8, trace=False, kv="bf16"):
        import torch
        from torch import nn
        sys.path.insert(0, str(Path(reference_dir) / "full"))
        from pinned import load, original_cache
        from checkpoint import Checkpoint

        assert kv in KV_FORMATS, kv
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.kv = kv
        self.kv_writes = 0                      # cache writes that went through the FP8 codec
        cfg = json.loads((Path(model_dir) / "config.json").read_text())["text_config"]
        cfg["_attn_implementation"] = "eager"
        self.config = SimpleNamespace(**cfg)
        self.official = load(Path(reference_dir) / "sources", self.config, observe=False)
        self._original_cache = original_cache
        store = Checkpoint(Path(model_dir), Path(tensors_json))
        layers = []
        for index in range(self.config.num_hidden_layers):
            with torch.device("meta"):
                module = self.official["Qwen3_5DecoderLayer"](self.config, index)
            layers.append(store.bind_layer(module, index))
        rotary = self.official["Qwen3_5TextRotaryEmbedding"](self.config)
        # Embedding and final norm are the host's job (host/vocab.py), so the model
        # takes inputs_embeds and its norm is the identity.
        self.model = SimpleNamespace(config=self.config, embed_tokens=None, layers=layers,
                                     rotary_emb=rotary, norm=nn.Identity())
        self.cache = None
        # trace: position -> (64, 3, 5120) bf16 bits of every layer's [mixer output, MLP output, layer output]
        self.trace = {} if trace else None
        self._rows = {}
        if trace:
            for l, module in enumerate(layers):
                mixer = module.linear_attn if hasattr(module, "linear_attn") else module.self_attn
                for k, m in enumerate((mixer, module.mlp, module)):
                    m.register_forward_hook(self._recorder(l, k))
        self.reset()

    def _recorder(self, l, k):
        def record(module, inputs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            self._rows[(l, k)] = out.detach().reshape(-1).view(self.torch.int16).numpy().view(np.uint16).copy()
        return record

    def _new_cache(self):
        cache = self._original_cache(self.official, self.config.layer_types)
        if self.kv == "fp8":
            from host import kv_codec
            for i, kind in enumerate(self.config.layer_types):
                if kind == "full_attention":
                    layer = cache.layers[i]
                    layer.update = self._fp8_update(layer.update, kv_codec.stored)
        return cache

    def _fp8_update(self, update, stored):
        def fp8_update(k, v, *args, **kw):     # k, v: [batch, kv heads, positions, 256] bf16
            self.kv_writes += 1
            return update(stored(k), stored(v), *args, **kw)
        return fp8_update

    def fork(self):
        """Run ahead on a copy of the cache (KV and GDN states); returns the cache to give back to `restore`.
        The copy's layers get their own FP8 hooks: a deep copy would share the original's (`_new_cache`
        binds each hook to its own layer), and the run-ahead would then write into the original."""
        import copy
        saved = self.cache
        with self.torch.inference_mode():
            cache = copy.deepcopy(saved)
        if self.kv == "fp8":
            from host import kv_codec
            for i, kind in enumerate(self.config.layer_types):
                if kind == "full_attention":
                    layer = cache.layers[i]
                    layer.update = self._fp8_update(type(layer).update.__get__(layer), kv_codec.stored)
        self.cache = cache
        return saved

    def restore(self, saved):
        """Back to the cache that `fork` returned."""
        self.cache = saved

    def reset(self):
        self.cache = self._new_cache()
        if self.trace is not None:
            self.trace.clear()

    def forward_chunk(self, h_bits, position):
        """Positions position .. position + T - 1 at once (teacher forcing): h_bits (T, hidden) bf16 bits in,
        the last layer's h (T, hidden) out. Rounds differently from forward() one position at a time
        (batched GEMMs, the GDN chunk kernel instead of the recurrent step), as the reference's own prefill
        does; the KV cache goes through the same codec."""
        torch = self.torch
        h_bits = np.ascontiguousarray(h_bits, np.uint16)
        T = h_bits.shape[0]
        assert self.cache.get_seq_length() == position, (self.cache.get_seq_length(), position)
        x = torch.from_numpy(h_bits.view(np.int16).copy()).view(torch.bfloat16).reshape(1, T, -1)
        keys = torch.arange(position + T)[None, :]
        queries = torch.arange(position, position + T)[:, None]
        mask = torch.where(keys <= queries, 0.0, torch.finfo(torch.bfloat16).min).to(torch.bfloat16)
        with torch.inference_mode():
            out = self.official["text_model_forward"](
                self.model, inputs_embeds=x, past_key_values=self.cache, use_cache=True,
                attention_mask={"full_attention": mask.reshape(1, 1, T, position + T), "linear_attention": None})
        y = out.last_hidden_state.reshape(T, -1)
        if not torch.isfinite(y).all():
            raise ValueError(f"non-finite hidden state in positions {position} .. {position + T - 1}")
        return y.view(torch.int16).numpy().view(np.uint16).copy()

    def forward(self, h_bits, position):
        torch = self.torch
        assert self.cache.get_seq_length() == position, (self.cache.get_seq_length(), position)
        x = torch.from_numpy(np.ascontiguousarray(h_bits, np.uint16).view(np.int16).copy())
        x = x.view(torch.bfloat16).reshape(1, 1, -1)
        mask = torch.zeros((1, 1, 1, position + 1), dtype=torch.bfloat16)   # one query sees every past key
        with torch.inference_mode():
            out = self.official["text_model_forward"](
                self.model, inputs_embeds=x, past_key_values=self.cache, use_cache=True,
                attention_mask={"full_attention": mask, "linear_attention": None})
        y = out.last_hidden_state.reshape(-1)
        if self.trace is not None:
            n = len(self.model.layers)
            self.trace[position] = np.stack([np.stack([self._rows[(l, k)] for k in range(3)]) for l in range(n)])
            self._rows = {}
        if not torch.isfinite(y).all():
            raise ValueError(f"non-finite hidden state at position {position}")
        return y.view(torch.int16).numpy().view(np.uint16).copy()
