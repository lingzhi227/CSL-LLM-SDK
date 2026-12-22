#!/usr/bin/env python3
"""The engine's token gate (models/gptoss20b/tests/gate.py of this repository) on a GPU instead of hours on a CPU.

    python gpu/gate_gpu.py --model DIR --tokens tokens.json --out gate.json        (one 80 GB card: the experts are 42 GB as BF16)

Nothing of the reference changes: the published formulas with f32 everywhere, the checkpoint's weights.  Only the tensors live on the GPU.  f32 sums on a GPU are
added in another order than on the CPU, which moves a logit by about 1e-5; the margin of the gate is 0.5.
tokens.json: {name: {"prompt": [...], "generated": [...]}}"""
import argparse
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]                          # the repository root, for models/gptoss20b
sys.path.insert(0, str(ROOT))
from models.gptoss20b.ref import model as M                         # noqa: E402
from models.gptoss20b.tests.gate import judge                       # noqa: E402


def weights(root, dev):
    """M.Weights, layer by layer onto the GPU, so that the host never holds the whole model."""
    out = None
    for l in range(M.C.layers):
        w = M.Weights(root, [l], verbose=False)
        L = w.layers[l]
        for f in fields(L):
            setattr(L, f.name, getattr(L, f.name).to(dev))
        if out is None:
            out = w
            out.norm, out.embed, out.head = (x.to(dev) for x in (w.norm, w.embed, w.head))
        out.layers[l] = L
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--chunk", type=int, default=512)
    a = p.parse_args()
    dev, t0 = torch.device("cuda"), time.time()
    w = weights(a.model, dev)
    torch.set_default_device(dev)
    M._T0, M._T1 = M._T0.to(dev), M._T1.to(dev)
    print(f"weights on the GPU after {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    m, res = M.Model(w, "golden"), {}
    with torch.inference_mode():
        for name, t in json.loads(Path(a.tokens).read_text()).items():
            t1 = time.time()
            res[name] = judge(m, t["prompt"], t["generated"], a.margin, a.chunk)
            print(name, f"{time.time() - t1:.0f} s", json.dumps({k: v for k, v in res[name].items() if not isinstance(v, list) or len(v) < 12})[:900], flush=True)
            Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
