"""The cells' words and all constants of every region of a wafer plan (gen/wafer.py), packed once on the machine that will talk to the CS-3. numpy only.

    python models/gemma4/tools/pack_wafer.py --plan hw/gemma4/plan.json --model M --q4 Q --out DIR [--procs 4]          -> DIR/r00.npz ..

A file that exists is kept (--force packs it again): the words depend on the weights and on the shape of the regions, not on the program.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen import pack                                     # noqa: E402
from models.gemma4.gen.wafer import plan_from_json                     # noqa: E402
from models.gemma4.ref.checkpoint import Checkpoint, Q4                # noqa: E402
from models.gemma4.tests.make_inputs import load_blocks                # noqa: E402


def one(job):
    r, a = job
    f = Path(a.out) / f"r{r:02}.npz"
    if f.exists() and not a.force: return r, 0.0, 0.0
    t0 = time.time()
    w = plan_from_json(json.loads(Path(a.plan).read_text()))
    p = w.regions[r]
    blocks = load_blocks(Checkpoint(a.model), Q4(a.q4), p.blocks, sum(q.LM for q in w.regions[:r]), p.W, p.H, p.experts)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **pack.region_data(p, blocks))
    tmp.rename(f)
    return r, time.time() - t0, f.stat().st_size / 2 ** 30


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("plan", "model", "q4", "out"): p.add_argument("--" + k, required=True)
    p.add_argument("--procs", type=int, default=4); p.add_argument("--force", action="store_true"); p.add_argument("--regions", default="")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    n = len(json.loads(Path(a.plan).read_text())["path"])
    rs = [int(r) for r in a.regions.split(",")] if a.regions else range(n)
    with Pool(a.procs) as pool:
        for r, t, g in pool.imap_unordered(one, [(r, a) for r in rs]): print(f"region {r}: {t:.0f} s, {g:.2f} GiB" if t else f"region {r}: there already", flush=True)
