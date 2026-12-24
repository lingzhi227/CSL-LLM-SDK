"""Time of the reference encoder on a CPU or GPU, for square pictures of random values (docs/images.md, "Where the encoder runs").
python models/inkling2_mini/tests/time_encoder.py DIR cuda|cpu THREADS golden,official 400,1024,2048
DIR: the checkpoint; golden: f32, official: BF16."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini.ref import vision                             # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint              # noqa: E402

if len(sys.argv) < 6: sys.exit(__doc__)
model, dev, threads, kinds, sizes = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","), [int(v) for v in sys.argv[5].split(",")]
torch.set_num_threads(threads)
ck = Checkpoint(model, prefix=vision.PREFIX)
for k in kinds:
    e = vision.Encoder(ck, k, dev)
    for px in sizes:
        n = -(-px // 40)
        x = np.random.default_rng(1).normal(0, .5, (n * n, 40, 40, 3)).astype(np.float32)
        ts = []
        for _ in range(4 if dev == "cuda" else 2):
            t = time.time(); e.encode(x, n, n).cpu(); ts.append(round(time.time() - t, 3))
        print(k, px, n * n, "tokens", ts, "s, operations", round(vision.flops(n * n) / 1e12, 3), "T", flush=True)
