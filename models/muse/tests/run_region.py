#!/usr/bin/env python3
"""A full-size region without a pool on the CS-3 with the real weights, against the twin's answers of tests/export_region.py: bit-exact, cycles per block.

    python3 models/muse/gen/region.py --nl 11 --nw 16368 --model CS3 --out hw/muse-region1          (layers 11 to 21, as in region1-hw-001 to 007)
    python models/muse/tests/run_region.py --artifact A --dir hw/muse-region1 --data DIR --out result.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                         # noqa: E402
from models.muse.gen.region import plan_from_json                        # noqa: E402
from models.muse.host.device import Device, Region, log                  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--artifact", required=True); p.add_argument("--mode", default="hw"); p.add_argument("--dir", required=True, help="the layout directory (plan.json)"); p.add_argument("--data", required=True); p.add_argument("--out", default="result.json"); p.add_argument("--repeat", type=int, default=3)
p.add_argument("--stamps", default="", help="save all time stamps as NAME-MODE.npz")
p.add_argument("--modes", default="0", help="csl/cell.csl: how a decode gets its time, several to compare: steps per turn, + 16: after the reduce has left")
a = p.parse_args()
plan = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
d = np.load(Path(a.data) / "region.npz")
words = np.load(Path(a.data) / "words.npy", mmap_mode="r")
F32, U32 = np.float32, np.uint32
differ = lambda u, v: int((np.ascontiguousarray(u).astype(F32).view(U32) != np.ascontiguousarray(v).astype(F32).view(U32)).sum())
dev = Device(a.artifact, "hw")
res = dict(layers=d["layers"].tolist(), passes=[])
try:
    rg = Region(dev, plan)
    s = plan.shape
    step = 16
    for i in range(0, s.H, step):                                              # rows of cells
        for y, n, k in rg.ys:
            lo, hi = max(i, k), min(i + step, k + n)
            if lo >= hi: continue
            for x, m, j in rg.xs: rg.put("w", np.asarray(words[lo:hi, j:j + m]), x, y + lo - k, m, hi - lo)
        if i % 64 == 0: log(f"cell row {i}")
    f = d["fmt"][d["role"]]
    rg.put_cells("fmt", np.broadcast_to(f[None], (s.H, *f.shape)))
    rg.put_cells("role", np.broadcast_to(d["role"].astype(U32)[None, :, None], (s.H, s.W, 1)))
    rg.put_stream("c32", d["stream"].reshape(s.H, -1))
    rg.put("c32", d["norm"], plan.XC, plan.YC, 1, 1)
    rg.put_row("tab", np.tile(pack.sigma_table(), (s.W, 1)), plan.YC)
    rg.put_row("k32", np.tile(d["mid"], (s.W, 1)), plan.YC)
    log("weights and constants uploaded")
    rg.set_position(0)
    res["modes"] = {}
    for mode in (int(v) for v in a.modes.split(",")):
        rg.put_cells("role", np.broadcast_to((d["role"].astype(U32) | mode << 16)[None, :, None], (s.H, s.W, 1)))
        res["passes"] = []
        for t in range(len(d["h0"]) * a.repeat):
            k = t % len(d["h0"])
            rg.put_stream("h", d["h0"][k])
            dev.launch("f_run")
            hd = rg.get_stream("h", 32)
            st = rg.get_stream("stats", 4 + plan.NB, U32).astype(np.int64)
            ends, s0 = st[:, 4:], st[:, 0]
            per = [int(np.median((ends[:, b] - (s0 if b == 0 else ends[:, b - 1])) & 0xFFFFFFFF)) for b in range(plan.NB)]
            rec = dict(t=t, total=int(np.median((ends[:, -1] - s0) & 0xFFFFFFFF)), attention=per[0::2], mlp=per[1::2], h_wrong=differ(hd, d["h1"][k]))
            if k == 0:
                mid = rg.get_row("dbg", 112, plan.YC)
                rec.update(sums_attention_wrong=differ(mid[:, 96:], d["sums_a"]), sums_mlp_wrong=differ(mid[:, :64], d["sums_m"]), packet_wrong=differ(mid[:, 64:96], d["packet_m"]))
            log(json.dumps(rec))
            res["passes"].append(rec)
        c = rg.get_cells("stats", 20).astype(np.int64).reshape(plan.H, plan.W, 4, 5)
        q = [j for j in range(plan.W) if pack.role_of(plan.shape, j) == 1]                  # query columns: they have tiles in every phase
        res["cell"] = {}
        for k, n in enumerate(("mlp_A", "mlp_B", "attention_A", "attention_B")):
            v = c[:, q, k]
            f = lambda a, b: np.percentile((v[..., b] - v[..., a] + 2 ** 31) % 2 ** 32 - 2 ** 31, (0, 50, 100)).astype(int).tolist()
            res["cell"][n] = dict(values_to_mean=f(0, 1), values_to_products=f(0, 2), products=f(2, 3), products_to_sent=f(3, 4), values_to_sent=f(0, 4))
        sm = rg.get_stream("stats", 4 + plan.NB, U32).astype(np.int64)
        st = lambda a, b: np.percentile((sm[:, b] - sm[:, a]) & 0xFFFFFFFF, (0, 50, 100)).astype(int).tolist()
        res["stream_last_block"] = dict(start_to_totals=st(4 + plan.NB - 2, 1), totals_to_r_post=st(1, 2), r_post_to_end=st(2, 4 + plan.NB - 1))
        dd = lambda x, y: np.percentile((x - y) & 0xFFFFFFFF, (0, 50, 100)).astype(int).tolist()
        m = rg.get_row("stats", 8, plan.YC, U32).astype(np.int64)
        res["mid"] = dict(sums_to_packet=dd(m[:, 1], m[:, 0]), attention_sums_to_packet=dd(m[:, 5], m[:, 2]))
        if a.stamps: np.savez_compressed(f"{a.stamps}-{mode}.npz", cell=c.astype(U32), stream=sm.astype(U32), mid=m.astype(U32))          # every PE's stamps of the last pass, for tests/wires.py
        bad_here = sum(v for q in res["passes"] for k, v in q.items() if k.endswith("wrong"))
        res["modes"][mode] = dict(wrong=bad_here, total=int(np.median([q["total"] for q in res["passes"]])), mlp=int(np.median([v for q in res["passes"] for v in q["mlp"]])), attention=int(np.median([v for q in res["passes"] for v in q["attention"]])),
                                  **{k: res[k] for k in ("cell", "stream_last_block", "mid")})
        log(f"mode {mode}: " + json.dumps(res["modes"][mode]))
finally:
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    dev.stop()
bad = sum(m["wrong"] for m in res["modes"].values())
print("EXACT" if bad == 0 and res["modes"] else f"WRONG: {bad} values", json.dumps({k: {q: v[q] for q in ("total", "mlp", "attention")} for k, v in res["modes"].items()}))
sys.exit(bad != 0)
