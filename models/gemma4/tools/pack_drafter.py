"""Google's drafter for the wafer: its matrices as 4-bit integers times steps (exactly, or the tool stops), cut up and packed for the array's cells, its own head for the vocabulary PEs.

    python models/gemma4/tools/pack_drafter.py --drafter model.safetensors --out drafter.npz [--procs 8]

The scales that keep the array's f16 numbers in range come from ref/drafter_sizes.json (tests/check_drafter.py measures them on real steps).
"""
import argparse
import json
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert import grid                                                                    # noqa: E402
from models.gemma4.host.drafter import SHAPE, Grid, Weights, head_grid                      # noqa: E402
from models.gemma4.ref.drafter_array import LAYERS                                          # noqa: E402

SIZES = ROOT / "models/gemma4/ref/drafter_sizes.json"
OWN = "model.embed_tokens.weight"
HEAD_RMS = 128.                                                                             # of the numbers in the packets to the vocabulary PEs


class File:
    def __init__(self, path):
        self.path, self.raw = path, np.memmap(path, np.uint8, "r")
        n = struct.unpack("<Q", self.raw[:8].tobytes())[0]
        self.at, self.map = 8 + n, json.loads(self.raw[8:8 + n].tobytes())

    def get(self, name, r0=0, r1=None):
        """Rows r0 .. r1 - 1 as f32"""
        t = self.map[name]; assert t["dtype"] == "BF16"
        cols = int(np.prod(t["shape"][1:])); r1 = t["shape"][0] if r1 is None else r1
        a = self.at + t["data_offsets"][0]
        x = self.raw[a + 2 * cols * r0:a + 2 * cols * r1].tobytes()
        return (np.frombuffer(x, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, *t["shape"][1:])


def _job(q):
    path, name, r0, r1 = q
    w = File(path).get(name, r0, r1)
    c, s, _ = grid(w.reshape(-1, 32))
    return c.reshape(w.shape), s.reshape(len(w), -1)


def grids(path, names, procs):
    """{name: Grid}"""
    f = File(path)
    jobs = [(path, n, r, min(r + 4096, f.map[n]["shape"][0])) for n in names for r in range(0, f.map[n]["shape"][0], 4096)]
    got = {}
    with Pool(procs) as pool:
        for j, x in zip(jobs, pool.imap(_job, jobs)): got.setdefault(j[1], []).append(x)
    return {n: Grid(np.concatenate([c for c, _ in v]), np.concatenate([s for _, s in v])) for n, v in got.items()}


def tensors(path, procs):
    """(T of ref/drafter_array.py with matrices as Grid, HEAD the unit matrix of host/drafter.head_grid; the drafter's own head as Grid)"""
    f = File(path)
    per = dict(q="self_attn.q_proj", o="self_attn.o_proj", gate="mlp.gate_proj", up="mlp.up_proj", down="mlp.down_proj")
    norms = dict(in_norm="input_layernorm", after_norm="post_attention_layernorm", before_norm="pre_feedforward_layernorm", behind_norm="post_feedforward_layernorm")
    full = lambda l, n: f"model.layers.{l}.{n}.weight"
    G = grids(path, ["pre_projection.weight", "post_projection.weight", OWN] + [full(l, n) for l in range(LAYERS) for n in per.values()], procs)
    T = dict(pre=G["pre_projection.weight"], next=G["post_projection.weight"], head=head_grid(SHAPE), norm=f.get("model.norm.weight"))
    for k, n in per.items(): T[k] = [G[full(l, n)] for l in range(LAYERS)]
    for k, n in norms.items(): T[k] = [f.get(full(l, n)) for l in range(LAYERS)]
    qn = [f.get(full(l, "self_attn.q_norm")) for l in range(LAYERS)]
    assert all((v == v[0]).all() for v in qn)
    T["q_norm"] = [float(v[0]) for v in qn]
    T["scalar"] = [float(f.get(f"model.layers.{l}.layer_scalar")[0]) for l in range(LAYERS)]
    return T, G[OWN]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--drafter", required=True); p.add_argument("--out", required=True); p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    T, own = tensors(a.drafter, a.procs)
    w = Weights(SHAPE, T, json.loads(SIZES.read_text()), head_rms=HEAD_RMS)
    assert np.isfinite(w.cells.view(np.float16)[..., -64:]).all()
    c = own.codes & 15
    tmp = Path(a.out).with_suffix(".tmp.npz")
    np.savez(tmp, own_codes=(c[:, 0::2] | c[:, 1::2] << 4).astype(np.uint8), own_steps=own.steps.astype(np.float32), own_mult=1 / float(np.median(np.abs(own.steps[own.steps != 0]))),
             **{k: getattr(w, k) for k in Weights.PARTS})
    tmp.rename(a.out)
    print(json.dumps(dict(cells=w.cells.shape, own=own.codes.shape, bytes=Path(a.out).stat().st_size)))


if __name__ == "__main__":
    main()
