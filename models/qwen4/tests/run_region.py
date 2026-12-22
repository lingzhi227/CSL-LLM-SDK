#!/usr/bin/env python3
"""A GDN region bit for bit against the twin's results of tests/export_region.py, cycles per position and per stage. On
the CS-3 framework/tools/alcf_job.py adds --mode hw --artifact.

    --dir hw/region --data DIR                       simulator: cs_python models/qwen4/tests/run_region.py --mode sim
      --dir build/p --data DIR
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen.region import plan_from_json                 # noqa: E402
# noqa: E402
from models.qwen4.tests.test_region import ORDER, Device, OnDevice, bits, compare, counters, log, of_device, stages

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--data", required=True)
p.add_argument("--mode", default="hw")
p.add_argument("--artifact")
p.add_argument("--threads", type=int, default=8)
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
N, U32 = plan.N, np.uint32
E = np.load(Path(a.data) / "expect.npz")
D = np.load(Path(a.data) / "data.npz")
data = {}
for k in D.files:
    part, n = k.split("/")
    data.setdefault(part, {})[n] = D[k]
data["cells"]["rt_cols"] = data["cells"]["rt_cols"].tolist()
log(f"data read: {sum(v.nbytes for x in data.values() for v in x.values() if hasattr(v, 'nbytes')) / 2 ** 20:.0f} MiB")
dev = OnDevice(Device(a.artifact if a.mode == "hw" else d / "out", a.threads, a.mode), plan)
log("runtime up")
res = dict(N=N, V=plan.V, runs=[])
wrong = 0
try:
    dev.load_packed(data, bands=8 if N > 64 else 1)
    log("weights and constants uploaded, every PE has answered")
    dev.dev.launch("f_init", 0)
    dev.settle()
    for i, t in enumerate(E["positions"].tolist()):
        dev.put_h(E["h_in"][i], t)
        dev.dev.launch("f_run")
        got = of_device(dev)
        want = {k: E[f"q/{k}"][i] for k in ORDER}
        n, first = compare(got, want)
        st = dev.get_stream("stats", 10, U32).astype(np.int64)
        cyc = (st[:, 9] - st[:, 0]) & 0xFFFFFFFF
        rec = dict(run=i, t=t, cycles=int(np.median(cyc)), cycles_min_max=[int(cyc.min()), int(cyc.max())],
            wrong=sum(n.values()), values=int(sum(want[k].size for k in ORDER)))
        if first: rec.update(first=first, per_quantity={k: v for k, v in n.items() if v})
        wrong += rec["wrong"]
        res["runs"].append(rec)
        log(json.dumps(rec))
    S = dev.get_cells("s", 32 * plan.V).reshape(N, N, plan.V, 32).transpose(2, 3, 0, 1)
    t = int(E["positions"][-1])
    b = bits(S) != bits(E["S"])
    c = bits(S[t % plan.V]) != bits(E["S_clean"])
    res["state"] = dict(values=int(b.size), wrong_in_all_versions=int(b.sum()),
        wrong_against_a_twin_without_the_wrong_positions=int(c.sum()))
    wrong += int(b.sum()) + int(c.sum())
    if b.any():
        v, h, r, k = (int(x[0]) for x in np.nonzero(b))
        res["state"]["first"] = f"version {v}, head {h}, cell of row {r} and column {k}: device {S[v, h, r, k]}, twin {E['S'][v, h, r, k]}; versions with differences {sorted(set(np.nonzero(b)[0].tolist()))}"
    log(json.dumps(res["state"]))
    res["stages"] = stages(dev)
    res["counters"] = counters(dev)
    wrong += sum(res["counters"])
finally: dev.dev.stop()
res["exact"] = wrong == 0
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(dict(exact=res["exact"], runs=len(res["runs"]), cycles=[r["cycles"] for r in res["runs"]],
    state=res["state"], small_or_infinite_streams=res["counters"], stages=res["stages"]), indent=1))
print("ALL EQUAL" if wrong == 0 else f"{wrong} WRONG")
