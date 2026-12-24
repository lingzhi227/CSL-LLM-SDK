"""Inkling 2 Mini's image encoder for the wafer: the checkpoint's tensors as vit/pack.py takes them, and the encoder of host/engine.py's image tokens. numpy only.

    e = vit.host.OnDevice(dev, INKLING, x0, y0); e.load(weights(Checkpoint(dir, prefix=PREFIX)))
    images.Images(OnWafer(...))
"""
import threading
import time

import numpy as np

from models.inkling2_mini.vit.pack import Weights
from models.inkling2_mini.vit.shape import INKLING
from .images import read, shape, tiles

PREFIX = "model.visual."


def weights(ck) -> Weights:
    both = lambda n: (ck.f32(n + ".weight"), ck.f32(n + ".bias"))
    e, names = "backbone.embeddings.", dict(n1="ln_1", q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.out_proj", n2="ln_2", up="mlp.c_fc", down="mlp.c_proj")
    layer = lambda i: {k: both(i + n) for k, n in names.items()} | dict(g1=ck.f32(i + "ls_1.gamma"), g2=ck.f32(i + "ls_2.gamma"))
    patch = ck.f32(e + "patch_embedding.weight")                        # of pixels (v - 127.5) / 127.5: the PEs get v
    return Weights(patch=(patch / 127.5).astype(np.float32), patch_bias=-patch.astype(np.float64).sum(1).astype(np.float32),
                   first=ck.f32(e + "class_embedding") + ck.f32(e + "cls_position_embedding"), places=ck.f32(e + "position_embedding"), pre=both("backbone.ln_pre"),
                   layers=[layer(f"backbone.layers.{l}.") for l in range(INKLING.LAYERS)], inner=ck.f32("proj_in.weight"), outer=ck.f32("proj_out.weight"))


class OnWafer:
    """encode(file) of images.Images: pictures that the region holds go to it, the others to `other` (images.Worker), and those too whose result is not finite. region: vit.host.OnDevice, None while there is no wafer"""

    def __init__(self, other=None): self.region, self.other, self.lock, self.seconds = None, other, threading.Lock(), {}

    def __call__(self, data):
        p, region = read(data), self.region
        r, c = shape(p)
        if region and r * c <= region.s.tiles:
            with self.lock:
                t = time.monotonic(); x, _ = tiles(p, 0, np.uint8); t = time.monotonic() - t
                v = region.encode(x, r, c, p.height, p.width).astype(np.float32)
                self.seconds = dict(tiles=t, **region.seconds, cycles=region.cycles)             # (of the last picture)
                if np.isfinite(v).all(): return v                                               # (else a score left the range: docs/encoder.md)
        if self.other: return self.other(data)
        if region and r * c > region.s.tiles: raise ValueError(f"the image makes {r * c} tokens, more than {region.s.tiles}: send it smaller")
        raise RuntimeError("the image encoder has no result" if region else "the image encoder is not loaded")
