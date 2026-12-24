"""The image encoder of Inkling 2 Mini: from tiles to one vector per image token (docs/images.md).

    tiles, (rows, columns) = images.prepare(images.read(file))
    v = Encoder(Checkpoint(dir, prefix=PREFIX)).encode(tiles, rows, columns)      # [rows x columns][hidden] f32, in reading order

A tile is one token of the language model. The encoder sees it as 2 x 2 patches of 20 x 20 pixels: a class token and all patches of one image go through 23 layers in which every patch attends to every other; images
do not see each other. Then the 4 vectors of a tile become one of the language model's.
num "golden": f32 everywhere, the checkpoint's exact weights. "official": BF16, as Transformers runs the checkpoint. tests/check_vision.py compares both with Transformers itself.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

PREFIX = "model.visual."
PATCH, MERGE = 20, 2                                                    # pixels of a patch's side, patches of a tile's side
D, LAYERS, HEADS, GRID, EPS, THETA = 1024, 23, 16, 32, 1e-5, 10000.0


# ---- the encoder ----
def places(rows, columns):
    """(row, column) of every patch, in the order of the tokens: tile by tile, 2 x 2 in a tile"""
    r, c = torch.meshgrid(torch.arange(rows * MERGE), torch.arange(columns * MERGE), indexing="ij")
    order = lambda x: x.reshape(rows, MERGE, columns, MERGE).transpose(1, 2).flatten()
    return order(r), order(c)


def taps(i, n):
    """bilinear reading of the learned 32 places along a side of n patches: (two places, two weights)"""
    x = (i.float() + 0.5) * (GRID / n) - 0.5
    a = x.floor()
    b = x - a
    a = a.long()
    return torch.stack([a.clamp(0, GRID - 1), (a + 1).clamp(0, GRID - 1)], 1), torch.stack([1 - b, b], 1)


def turn(x, cos, sin):
    """rotary positions: neighbouring values are pairs. x [patches][heads][dims], cos, sin [patches][dims / 2]"""
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = cos[:, None], sin[:, None]
    return torch.stack([a * cos - b * sin, b * cos + a * sin], -1).flatten(-2).to(x.dtype)


class Encoder:
    def __init__(self, ck, num="golden", device="cpu"):
        self.type, self.device = {"golden": torch.float32, "official": torch.bfloat16}[num], device
        t = lambda n: torch.from_numpy(np.ascontiguousarray(ck.f32(n))).to(device, self.type)
        both = lambda n: (t(n + ".weight"), t(n + ".bias"))
        e = "backbone.embeddings."
        self.patch, self.place, self.first = t(e + "patch_embedding.weight"), t(e + "position_embedding"), t(e + "class_embedding") + t(e + "cls_position_embedding")
        self.ln_pre, self.inner, self.outer = both("backbone.ln_pre"), t("proj_in.weight"), t("proj_out.weight")
        names = dict(n1="ln_1", q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.out_proj", n2="ln_2", up="mlp.c_fc", down="mlp.c_proj")
        self.layers = [{s: both(f"backbone.layers.{l}.{n}") for s, n in names.items()} | {s: t(f"backbone.layers.{l}.{n}.gamma") for s, n in (("g1", "ls_1"), ("g2", "ls_2"))} for l in range(LAYERS)]

    def _embed(self, tiles, r, c, rows, columns):
        x = torch.as_tensor(tiles).to(self.device, self.type).reshape(-1, MERGE, PATCH, MERGE, PATCH, 3).transpose(2, 3).reshape(-1, PATCH * PATCH * 3) @ self.patch.T
        (ir, wr), (ic, wc) = taps(r, rows * MERGE), taps(c, columns * MERGE)
        at, by = (ir[:, :, None] * GRID + ic[:, None]).flatten(1), (wr[:, :, None] * wc[:, None]).flatten(1)
        return torch.cat([self.first[None], x + (self.place[at.to(self.device)] * by.to(self.device)[..., None]).sum(1).to(self.type)])

    @torch.inference_mode()
    def encode(self, tiles, rows, columns) -> torch.Tensor:
        r, c = places(rows, columns)
        x = F.layer_norm(self._embed(tiles, r, c, rows, columns), (D,), *self.ln_pre, EPS)
        # rotary angles: a quarter of a head's dims per axis, column first; patches count from 1, the class token is at (0, 0)
        f = THETA ** (-torch.arange(0, D // HEADS // 2, 2).float() / (D // HEADS // 2))
        a = F.pad(torch.cat([(c + 1)[:, None] * f, (r + 1)[:, None] * f], 1), (0, 0, 1, 0)).to(self.device)
        cos, sin = a.cos(), a.sin()
        heads = lambda y: y.view(-1, HEADS, D // HEADS)
        for w in self.layers:
            y = F.layer_norm(x, (D,), *w["n1"], EPS)
            q, k, v = (heads(F.linear(y, *w[s])) for s in "qkv")
            q, k, v = (z.transpose(0, 1)[None] for z in (turn(q, cos, sin), turn(k, cos, sin), v))
            y = torch.cat([F.scaled_dot_product_attention(part, k, v) for part in q.split(4096, 2)], 2)[0].transpose(0, 1).flatten(1)          # (in parts: a GPU's memory)
            x = x + w["g1"] * F.linear(y, *w["o"])
            x = x + w["g2"] * F.linear(F.gelu(F.linear(F.layer_norm(x, (D,), *w["n2"], EPS), *w["up"])), *w["down"])
        return (F.gelu(x[1:].reshape(-1, MERGE * MERGE * D) @ self.inner.T) @ self.outer.T).float()


def flops(tokens):
    """multiplications and additions for an image of so many tokens (estimate for docs/images.md)"""
    p = tokens * MERGE * MERGE + 1
    return LAYERS * (2 * p * 12 * D * D + 4 * p * p * D) + 2 * tokens * (4096 * 4096 + 4096 * 2304)
