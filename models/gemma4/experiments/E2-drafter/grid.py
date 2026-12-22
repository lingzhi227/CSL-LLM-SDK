"""Are the drafter's weights 4-bit integers times a step per 32 inputs, as Gemma's are?  python grid.py model.safetensors [--procs 12]"""
import argparse
import json
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from convert import grid                                                # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("file"); p.add_argument("--procs", type=int, default=12); a = p.parse_args()
raw = np.memmap(a.file, np.uint8, "r")
n = struct.unpack("<Q", raw[:8].tobytes())[0]
T = {k: t for k, t in json.loads(raw[8:8 + n].tobytes()).items() if k != "__metadata__" and len(t["shape"]) == 2}


def job(q):
    k, r0, r1 = q
    (rows, cols), (b, _) = T[k]["shape"], T[k]["data_offsets"]
    x = np.array(raw[8 + n + b + 2 * cols * r0:8 + n + b + 2 * cols * r1]).view(np.uint16)
    w = (x.astype(np.uint32) << 16).view(np.float32).reshape(-1, 32)
    try: _, s, n12 = grid(w)
    except ValueError as e: return k, len(w), 0, str(e)
    return k, len(w), int(n12.sum()), None


if __name__ == "__main__":
    jobs = [(k, r, min(r + 4096, t["shape"][0])) for k, t in T.items() for r in range(0, t["shape"][0], 4096)]
    out = {}
    with Pool(a.procs) as pool:
        for k, m, n12, err in pool.imap_unordered(job, jobs):
            d = out.setdefault(k, [0, 0, []]); d[0] += m; d[1] += n12
            if err: d[2].append(err)
    for k in T: print(f"{k:48} {str(T[k]['shape']):16} blocks {out[k][0]:>9}, 12-bit steps {out[k][1]:>7}", "exact" if not out[k][2] else out[k][2][:2])
