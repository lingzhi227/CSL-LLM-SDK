"""Every layer's words as the region's programs hold them (gen/pack.py), with the experts' 4-bit codes of
tools/quantize.py, packed once where the weights are (ALCF), loaded by host/region.py.

    python models/qwen4/tools/pack_wafer.py --model M --q4 Q --table T --out DIR [--layers 0 40] [--procs 4]
      -> DIR/L00.npz .. L39.npz, DIR/M.npz (the drafting layer, number 40 here)   (about 0.5 GB each)

A file that exists is kept (--force packs it again). The words depend on the weights and on N = 128, not on the place
of the region or on the program's colors.
"""
import argparse, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen import pack                                  # noqa: E402


def one(job):
    l, a = job
    f = Path(a.out) / (f"L{l:02}.npz" if l < 40 else "M.npz")
    if f.exists() and not a.force: return l, 0.0, 0.0
    import torch
    torch.set_num_threads(2)
    from models.qwen4.tests import real
    t0 = time.time()
    W = real.Table(a.model, a.table)
    P = real.numbers(W, l if l < 40 else -1, pack.codes_q4(a.q4, l if l < 40 else -1), W.books)
    d = dict(cells=pack.cells(P), stream=pack.stream(P), mid=pack.mid(P), router=pack.router(P))
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **{f"{k}/{n}": np.asarray(v) for k, x in d.items() for n, v in x.items()})
    tmp.rename(f)
    return l, time.time() - t0, f.stat().st_size / 2 ** 30


def pools(a):
    """DIR/pools.npz: the host's words of every pool (host/pool.from_model with production_constants), c32/<layer> and
    lim/<layer>, layer 40 = M"""
    import torch
    torch.set_num_threads(2)
    from models.qwen4.gen.qsa import QsaPlan
    from models.qwen4.host.pool import from_model, production_constants
    from models.qwen4.ref.model import Weights
    W = Weights(a.model)
    plan = QsaPlan(128, 212, 512, "band", "CS3", links=(4, 5), passing=(4, 5, 6, 7))
    o = {}
    for l in [*range(3, 40, 4), 40]:
        c = from_model(plan, W, f"layers.{l}.self_attn." if l < 40 else "mtp.layers.0.self_attn.",
            *production_constants(l if l < 40 else "M"))
        o[f"c32/{l}"], o[f"lim/{l}"] = c["c32"], c["lim"]
    np.savez(Path(a.out) / "pools.npz", **o)
    print("pools.npz written", flush=True)


def read(f):
    """a file of this tool -> the dict of dicts that host/region.Region.load takes"""
    z = np.load(f)
    d = {}
    for k in z.files:
        part, n = k.split("/")
        d.setdefault(part, {})[n] = z[k]
    d["cells"]["rt_cols"] = d["cells"]["rt_cols"].tolist()
    d["cells"]["rt_words"] = int(d["cells"]["rt_words"])
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("model", "q4", "table", "out"): p.add_argument("--" + k, required=True)
    p.add_argument("--layers", type=int, nargs=2, default=(0, 41))
    p.add_argument("--procs", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--pools-only", action="store_true")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pools(a)
    if a.pools_only: sys.exit(0)
    with Pool(a.procs) as pool:
        for l, t, g in pool.imap_unordered(one, [(l, a) for l in range(*a.layers)]):
            print(f"layer {l}: {t:.0f} s, {g:.2f} GiB" if t else f"layer {l}: there already", flush=True)
    print("PACK-END")
