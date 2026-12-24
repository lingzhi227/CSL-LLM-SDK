#!/usr/bin/env python3
"""The encoder region alone, full size, with the checkpoint's weights, on a CS-3 (framework/tools/alcf_job.py submit, layout of `python3 -m models.inkling2_mini.vit.gen --shape INKLING --out hw/vit`):

    run_region.py --dir hw/vit --vision FILE.safetensors --pictures DIR,.. [--times 3]

DIR: *.npz of tests/check_region.py --save (with the twin's values: they must be equal bit for bit) and tests/region_pictures.py. Every picture: distance of the worst token's vector from the exact encoder, relative; cycles of the PEs;
seconds of the host's steps: packing, pixels and control words to the wafer, encoder, vectors back (the last one ends with the read of the cycle counters)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.inkling2_mini.host.device import Device, log                                 # noqa: E402
from models.inkling2_mini.encoder import PREFIX, weights                # noqa: E402
from models.inkling2_mini.ref.checkpoint import Checkpoint              # noqa: E402
from models.inkling2_mini.vit.host import OnDevice                                           # noqa: E402
from models.inkling2_mini.vit.shape import INKLING                                           # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--vision", required=True); p.add_argument("--pictures", required=True); p.add_argument("--times", type=int, default=3); p.add_argument("--limit", type=float, default=2e-2); p.add_argument("--out", default="region.json")
p.add_argument("--mode", choices=["hw", "sim"], default="hw"); p.add_argument("--artifact", default=""); p.add_argument("--pause", type=float, default=.001); p.add_argument("--wait", type=float, default=60, help="seconds for a picture, at most"); p.add_argument("--only", default="")
a = p.parse_args()
v = Path(a.vision)
files = sorted((f for d in a.pictures.split(",") for f in Path(d).glob("*.npz") if a.only in f.stem), key=lambda f: f.stat().st_size)
w = weights(Checkpoint(v.parent, v.name, PREFIX))
dev = Device(a.artifact or Path(a.dir) / "out", a.mode)
rows, ok = [], True
try:
    e = OnDevice(dev, INKLING); e.pause = a.pause
    t = time.time(); e.load(w); dev.launch("f_init", 0)
    log(f"weights loaded: {time.time() - t:.1f} s")
    for f in files:
        q = np.load(f)
        r, c = (int(i) for i in q["shape"])
        if r * c > INKLING.tiles: log(f"{f.name}: {r * c} tokens, too large"); continue
        for k in range(a.times):
            got = e.encode(q["tiles"], r, c, *(int(i) for i in q["size"]), limit=a.wait)
            x, z = got.astype(np.float32), q["exact"]
            d = float((np.linalg.norm(x - z, axis=1) / np.linalg.norm(z, axis=1)).max())
            row = dict(picture=f.stem, tokens=r * c, distance=d, cycles=e.cycles, ms={k: round(1e3 * s, 2) for k, s in e.seconds.items()})
            if "region" in q: row["differ_from_twin"] = int((got != q["region"]).sum())
            ok &= d < a.limit and not row.get("differ_from_twin")
            rows.append(row); log(json.dumps(row))
finally: dev.stop()
Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")
print("OK" if ok and rows else "WRONG"); sys.exit(not (ok and rows))
