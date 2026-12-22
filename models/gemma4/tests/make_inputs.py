"""Corner of real layers as a region's test blocks: arrays in an .npz, for tests that run where there is no torch (cs_python).

    python models/gemma4/tests/make_inputs.py --model MODEL --q4 Q4 --W 32 --H 16 --blocks mm --layer0 4 --ex 16 --out in.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen import pack                                # noqa: E402


def load_blocks(ck, q4, blocks, layer0, W, H, ex=128):
    """The region's blocks in order; an attention block and the feed-forward block after it are one layer."""
    out, l = [], layer0
    for b in blocks:
        if b == "m": out.append(pack.load_ff(ck, q4, l, W, H, ex)); l += 1
        else: out.append((pack.load_full if b == "f" else pack.load_window)(ck, q4, l, W, H))
    return out


def read_blocks(path):
    z = np.load(path)
    return [getattr(pack, str(n))(**{k.split(".", 1)[1]: (z[k] if z[k].ndim else z[k].item()) for k in z.files if k.startswith(f"{i}.")}) for i, n in enumerate(z["kinds"])]


if __name__ == "__main__":
    from models.gemma4.ref.checkpoint import Checkpoint, Q4
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--q4", required=True)
    p.add_argument("--W", type=int, required=True); p.add_argument("--H", type=int, required=True)
    p.add_argument("--blocks", required=True); p.add_argument("--layer0", type=int, default=4); p.add_argument("--ex", type=int, default=128); p.add_argument("--out", required=True)
    p.add_argument("--table", type=int, default=0, help="also the corner of the embedding for so many tokens, and of the last norm")
    a = p.parse_args()
    ck, q4 = Checkpoint(a.model), Q4(a.q4)
    b = load_blocks(ck, q4, a.blocks, a.layer0, a.W, a.H, a.ex)
    more = {}
    if a.table:
        from models.gemma4.host import table
        more = dict(table=table.rows(q4, 1000, 1000 + a.table)[:, :16 * a.H], norm=ck.f32("norm.weight")[:16 * a.H])
    np.savez(a.out, **more, kinds=np.array([type(x).__name__ for x in b]), **{f"{i}.{k}": v for i, x in enumerate(b) for k, v in vars(x).items()})
    print(a.out, [type(x).__name__ for x in b], f"{Path(a.out).stat().st_size / 2**20:.1f} MiB")
