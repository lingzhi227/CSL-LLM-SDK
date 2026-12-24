#!/usr/bin/env python3
"""Do the attention scores of real pictures stay in the range of the encoder on the wafer? It makes 2^(score - 86) in f32 without looking for the largest score first (docs/encoder.md): a query's largest score must lie well above
-39 (at -20 there are 19 bits below it) and all weighted values together below 2^213, in bits (score = q k / sqrt(64) x log2 e; 4,097 patches with values up to 10: 15 bits).

    python models/inkling2_mini/tests/check_scores.py MODEL PICTURE_FILES .. [--made] [--layers N] [--threads 8]            needs torch;  --made: and made ones: plain, stripes, noise;  --layers: only the first N
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini import images                                 # noqa: E402
from models.inkling2_mini.ref import vision                              # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint              # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("files", nargs="*"); p.add_argument("--threads", type=int, default=8); p.add_argument("--layers", type=int, default=vision.LAYERS); p.add_argument("--made", action="store_true")
a = p.parse_args()
torch.set_num_threads(a.threads)
e, plain, seen = vision.Encoder(Checkpoint(a.model, prefix=vision.PREFIX)), F.scaled_dot_product_attention, []
e.layers = e.layers[:a.layers]


def look(q, k, v):
    best = torch.cat([(x @ k.transpose(-1, -2)).max(-1)[0] for x in q.split(512, 2)], 2) * (math.log2(math.e) / math.sqrt(q.shape[-1]))
    seen.append((float(best.min()), float(best.max())))
    return plain(q, k, v)


def made():
    """pictures at the edge: one color, stripes, boards, noise, of several sizes"""
    rng, o = np.random.default_rng(0), {}
    for h, w in ((40, 40), (400, 400), (800, 1000), (40, 1600)):
        y, x = np.mgrid[:h, :w]
        plane = lambda m: np.repeat((np.asarray(m) * 255).astype(np.uint8)[..., None], 3, 2)          # pylint: disable=cell-var-from-loop
        d = dict(white=plane(np.ones((h, w))), black=plane(np.zeros((h, w))), gray=np.full((h, w, 3), 128, np.uint8), board1=plane((x + y) % 2), board20=plane((x // 20 + y // 20) % 2), lines=plane(y % 2), columns=plane(x % 2),
                 bars=plane(x // 10 % 2), noise=rng.integers(0, 256, (h, w, 3)).astype(np.uint8), bits=plane(rng.integers(0, 2, (h, w))), half=plane(x < w // 2), ramp=np.repeat((x * 255 // w).astype(np.uint8)[..., None], 3, 2))
        d |= {c: np.broadcast_to(np.array(v, np.uint8), (h, w, 3)).copy() for c, v in dict(red=(255, 0, 0), green=(0, 255, 0), blue=(0, 0, 255), yellow=(255, 255, 0), cyan=(0, 255, 255), magenta=(255, 0, 255)).items()}
        o |= {f"{k} {h}x{w}": Image.fromarray(v) for k, v in d.items()}
    return o


F.scaled_dot_product_attention = look
pictures = {Path(f).name: images.read(Path(f).read_bytes()) for f in a.files} | (made() if a.made else {})
low, high = [math.inf] * len(e.layers), [-math.inf] * len(e.layers)
for name, q in pictures.items():
    t, (r, c) = images.prepare(q)
    seen.clear(); e.encode(t, r, c)
    lo, hi = min(range(len(seen)), key=lambda i: seen[i][0]), max(range(len(seen)), key=lambda i: seen[i][1])
    low, high = [min(x, y[0]) for x, y in zip(low, seen)], [max(x, y[1]) for x, y in zip(high, seen)]
    print(f"{name}: {r * c} tokens; a query's largest score: least {seen[lo][0]:.1f} (layer {lo}), most {seen[hi][1]:.1f} (layer {hi})", flush=True)
for l, (x, y) in enumerate(zip(low, high)): print(f"layer {l}: a query's largest score {x:.1f} .. {y:.1f}")
ok = min(low) > -20 and max(high) < 195
print(f"{len(pictures)} pictures: {min(low):.1f} .. {max(high):.1f}\n{'OK' if ok else 'WRONG'}"); sys.exit(not ok)
