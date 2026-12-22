#!/usr/bin/env python3
"""Packs the checkpoint for the wafer: one directory per region with what gen/pack.py region_data makes, as .npy files that the host maps into memory.

    python3 -m models.inkling2_mini.tools.convert MODEL_DIR OUT_DIR [--regions 0,3,13] [--jobs 4]

Only the checkpoint and the choices of gen/ (formats, scales) go in, not the floorplan. A region takes about 1.5 GB and a minute.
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
from models.inkling2_mini.gen import pack, real                        # noqa: E402
from models.inkling2_mini.gen.wafer import KINDS, SPOTS                # noqa: E402
from models.inkling2_mini.gen.region import RegionPlan                 # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint             # noqa: E402


def one(job):
    model, out, r = job
    t, k = time.time(), KINDS[SPOTS[r].kind]
    plan = RegionPlan(288, 144, k.blocks, gates=k.gates, model="CS3", looped=True, fmt=k.fmt)
    blocks, scs, ctl, last = real.region(Checkpoint(model), real.LAYERS[r])
    d = Path(out) / f"region{r:02d}"
    d.mkdir(parents=True, exist_ok=True)
    for n, a in pack.region_data(plan, blocks, scs, last).items(): np.save(d / f"{n}.npy", np.ascontiguousarray(a))
    (d / "ctl.json").write_text(json.dumps(dict(layers=real.LAYERS[r], ctl=ctl)) + "\n")
    print(f"region {r}: layers {real.LAYERS[r]}, {time.time() - t:.0f} s", flush=True)


def load(root, r):
    """a region's data, mapped into memory, and its control words"""
    d = Path(root) / f"region{r:02d}"
    return {f.stem: np.load(f, mmap_mode="r") for f in d.glob("*.npy")}, json.loads((d / "ctl.json").read_text())["ctl"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model"); p.add_argument("out"); p.add_argument("--regions", default=""); p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    rs = [int(v) for v in a.regions.split(",")] if a.regions else range(len(SPOTS))
    with Pool(a.jobs) as pool: pool.map(one, [(a.model, a.out, r) for r in rs], 1)
