#!/usr/bin/env python3
"""tree_tune: run every line R times, print cycles from the root's go to the sum at the root per (axis, n, S), and the
  model's figure. python3 run.py --dir hw/tree [--mode hw --artifact A]"""
import argparse, json
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--dir", default=".")
p.add_argument("--mode", default="sim")
p.add_argument("--artifact")
p.add_argument("--runs", type=int, default=5)
a = p.parse_args()
plan = json.loads((Path(a.dir) / "plan.json").read_text())
U32 = np.uint32
if a.mode == "hw":
    from cerebras.sdk.client import SdkRuntime
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as DT, MemcpyOrder as ORD
    rt = SdkRuntime(a.artifact, simulator=False, disable_version_check=True)
    rt.__enter__()
    stop = lambda: rt.__exit__(None, None, None)
else:
    from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD
    rt = SdkRuntime(f"{a.dir}/out")
    rt.load()
    rt.run()
    stop = rt.stop
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
t = np.zeros((a.runs, len(plan)), np.int64)
try:
    rt.launch("f_init", np.int16(0), nonblock=False)
    for k in range(a.runs):
        rt.launch("f_run", nonblock=False)
        for i, q in enumerate(plan):
            b = np.zeros(2, U32)
            rt.memcpy_d2h(b, rt.get_id("tm"), q["root"][0], q["root"][1], 1, 1, 2, **kw)
            t[k, i] = (int(b[1]) - int(b[0])) & 0xFFFFFFFF
finally: stop()
res = [dict(q, cycles=int(np.median(t[:, i])), spread=[int(t[:, i].min()), int(t[:, i].max())])
    for i, q in enumerate(plan)]
for q in res: print(json.dumps(q))
best = {}
for q in res:
    k = (q["axis"], q["n"])
    best[k] = min(best.get(k, (1e9, 0)), (q["cycles"], q["S"]))
print("best S:", {f"{k[0]} n={k[1]}": f"S={v[1]}: {v[0]}" for k, v in best.items()})
(Path(a.dir) / "result.json").write_text(json.dumps(res) + "\n")
