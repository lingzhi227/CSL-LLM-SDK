"""The GPU side: a State out of a Hugging Face model's cache after it has read a prompt (torch, transformers 5).

Works for models whose cache has only full and sliding-window attention layers (GPT-OSS).  Their cached keys are stored after the rotary embedding,
with the pairs (d, d + 32) that the wafer engine uses too; tests/test_export_hf.py compares the two rotations, also at position 130,000.
Hybrid models (Qwen3.8 with Gated DeltaNet) need the recurrent state and the convolution history as well: not written yet.

    tokens = prompt[:-1]                     # the wafer feeds the last prompt token itself and makes the first answer token
    with torch.no_grad(): out = model(ids(tokens), use_cache=True, logits_to_keep=1)
    export(out.past_key_values, tokens, name, revision, "hf-bf16").save(dir)          # then leave the GPU; the transfer happens later

`Live` announces the state before the run and hands over each layer as soon as it is done, for short demonstrations."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from .send import LiveSource
from .state import Header, Spec, State, StateError, token_hash

TAG = {torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16"}


def to_numpy(x: torch.Tensor) -> np.ndarray:
    """[1, kv heads, rows, dim] on any device -> [rows, kv heads, dim]; BF16 as its bits."""
    x = x[0].transpose(0, 1).contiguous().cpu()
    return x.view(torch.int16).numpy().view("<u2") if x.dtype == torch.bfloat16 else x.numpy()


def layer_of(cache, l) -> Tuple[bool, torch.Tensor, torch.Tensor]:
    """(full attention?, keys, values) of a cache layer."""
    c = cache.layers[l]
    if not hasattr(c, "keys") or c.keys is None or c.keys.shape[0] != 1:
        raise StateError(f"layer {l}: {type(c).__name__} is not an attention cache of one conversation")
    return not getattr(c, "is_sliding", False), c.keys, c.values


def arrays(cache, l, T) -> Dict[str, Tuple[str, str, np.ndarray, int]]:
    full, k, v = layer_of(cache, l)
    if full and k.shape[2] != T:
        raise StateError(f"layer {l}: {k.shape[2]} positions, {T} tokens")
    first = T - k.shape[2]
    a, b = ("kv_k", "kv_v") if full else ("win_k", "win_v")
    return {f"{a}.{l}": (a, TAG[k.dtype], to_numpy(k), first), f"{b}.{l}": (b, TAG[v.dtype], to_numpy(v), first)}


def export(cache, tokens: Sequence[int], name: str, revision: str, numerics: str) -> State:
    e = []
    for l in range(len(cache.layers)):
        for n, (kind, tag, a, first) in arrays(cache, l, len(tokens)).items():
            e.append((kind, l, tag, a, first))
    return State.build(name, revision, numerics, tokens, e)


def header(config, tokens: Sequence[int], dtype, name: str, revision: str, numerics: str) -> Header:
    """What export() will produce, before the model has run."""
    T, tag, specs = len(tokens), TAG[dtype], [Spec("tokens", "tokens", -1, "u32", (len(tokens),))]
    for l, kind in enumerate(config.layer_types):
        full = kind == "full_attention"
        if not full and kind != "sliding_attention":
            raise StateError(f"layer {l}: {kind}")
        n = T if full else min(T, config.sliding_window - 1)
        for k in ("k", "v"):
            c = ("kv_" if full else "win_") + k
            specs.append(Spec(f"{c}.{l}", c, l, tag, (n, config.num_key_value_heads, config.head_dim), T - n))
    h = Header(name, revision, numerics, T, token_hash(tokens), tuple(specs))
    h.validate()
    return h


class Live:
    """Layers leave the GPU while the next ones are still computed.  One forward over the whole prompt."""

    def __init__(self, model, tokens, name, revision, numerics):
        self.model, self.tokens = model, list(tokens)
        self.source = LiveSource(header(model.config, tokens, next(model.parameters()).dtype, name, revision, numerics))

    def run(self, cache) -> Optional[torch.Tensor]:
        hooks = []
        self.source.put("tokens", np.asarray(self.tokens, "<u4"))

        def done(l):
            def hook(*_):
                for n, (_, _, a, _) in arrays(cache, l, len(self.tokens)).items():
                    self.source.put(n, a)
            return hook
        try:
            for l, layer in enumerate(self.model.model.layers):
                hooks.append(layer.register_forward_hook(done(l)))
            with torch.no_grad():
                return self.model(torch.tensor([self.tokens], device=self.model.device), past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        except Exception as e:
            self.source.fail(repr(e))
            raise
        finally:
            for h in hooks:
                h.remove()


def to_torch(a: np.ndarray, tag: str) -> torch.Tensor:
    a = np.array(a)
    x = torch.from_numpy(a.view(np.int16)).view(torch.bfloat16) if tag == "bf16" else torch.from_numpy(a)
    return x.transpose(0, 1)[None].contiguous()


def import_cache(state: State, cache):
    """Back into an empty cache of the same model: for tests, and for a GPU that continues what another machine has read."""
    T, s = state.header.position, {x.name: x for x in state.header.specs}
    for l, c in enumerate(cache.layers):
        a, b = ("win_k", "win_v") if getattr(c, "is_sliding", False) else ("kv_k", "kv_v")
        k, v = (to_torch(state.arrays[f"{n}.{l}"], s[f"{n}.{l}"].dtype) for n in (a, b))
        c.update(k, v)
        if getattr(c, "is_sliding", False):
            c.cumulative_length = T
    return cache
