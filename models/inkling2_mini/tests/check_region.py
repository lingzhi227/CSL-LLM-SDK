#!/usr/bin/env python3
"""The encoder region's arithmetic (vit/twin.py, bit for bit what the PEs compute) with the checkpoint's weights against the exact encoder (ref/vision.py "golden"), on pictures of tests/check_vision.py:

    python -m models.inkling2_mini.tests.check_region MODEL_DIR [--only NAME,..] [--threads 4] [--save DIR]          (DIR: for tests/run_region.py)

Reported: distance of the worst token's vector, relative; the published BF16 arithmetic's for comparison; the ranges that vit/ relies on."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini.encoder import weights                       # noqa: E402
from models.inkling2_mini.images import TILE, prepare, tiles             # noqa: E402
from models.inkling2_mini.ref import vision                             # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint              # noqa: E402
from models.inkling2_mini.tests.check_vision import pictures            # noqa: E402
from models.inkling2_mini.vit import pack                                                    # noqa: E402
from models.inkling2_mini.vit.shape import INKLING as S                                      # noqa: E402
from models.inkling2_mini.vit.twin import Twin                                               # noqa: E402

LIMIT = 2e-2                                                            # the published arithmetic is 4e-2 .. 1.6e-1 away
far = lambda a, b: float((np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)).max())


def main():
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--only", default="small,grey"); p.add_argument("--threads", type=int, default=4); p.add_argument("--save")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    ck = Checkpoint(a.model, prefix=vision.PREFIX)
    exact, published = (vision.Encoder(ck, n) for n in ("golden", "official"))
    t = time.time()
    twin = Twin(S, pack.packed(S, w := weights(ck)))
    print(f"weights packed: {time.time() - t:.0f} s", flush=True)
    ok, pics = True, pictures()
    for name in a.only.split(","):
        y, (r, c) = prepare(pics[name])
        want = exact.encode(y, r, c).numpy()
        t = time.time()
        u, n = tiles(pics[name], 0, np.uint8)[0], r * c
        wide, high = pics[name].size
        x = pack.pixels(S, u, n)                                        # [R][W][CAP][PIX][B] -> [patches][W][pix]
        raw = twin.run(x.transpose(0, 2, 4, 1, 3).reshape(-1, S.W, S.pix), n, r, c, fill=pack.fill(pack.corners(S, w), high, wide), filled=(high // (TILE // 2), wide // (TILE // 2))).reshape(n, -1)[:, :S.OUT]
        got = raw.astype(np.float32)
        if a.save: np.savez(Path(a.save) / f"{name}.npz", tiles=u, shape=(r, c), size=(high, wide), exact=want, region=raw)
        d = far(got, want); ok &= d < LIMIT
        print(f"{name}: {n} tokens, distance {d:.1e} (published BF16 {far(published.encode(y, r, c).numpy(), want):.1e}), largest value {np.abs(want).max():.2f}, {time.time() - t:.0f} s", flush=True)
    print("OK" if ok else "WRONG")
    return not ok


if __name__ == "__main__": sys.exit(main())
