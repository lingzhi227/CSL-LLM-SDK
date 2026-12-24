#!/usr/bin/env python3
"""The image encoder as a process: picture files on stdin, their vectors on stdout (framework/serve/images.py Worker). Needs torch and Pillow; the service that uses it does not.

    python models/inkling2_mini/serve/encoder.py MODEL_DIR [--threads 8] [--device cpu]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.serve.images import answer                                     # noqa: E402
from models.inkling2_mini.images import prepare, read                    # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint              # noqa: E402
from models.inkling2_mini.ref.vision import PREFIX, Encoder             # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("--threads", type=int, default=8); p.add_argument("--device", default="cpu")
a = p.parse_args()
torch.set_num_threads(a.threads)
e = Encoder(Checkpoint(a.model, prefix=PREFIX), "golden", a.device)


def encode(data):
    tiles, (rows, columns) = prepare(read(data))
    return e.encode(tiles, rows, columns).cpu().numpy()


answer(encode)
