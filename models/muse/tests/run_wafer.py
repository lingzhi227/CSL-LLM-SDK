#!/usr/bin/env python3
"""The whole wafer on the CS-3: load, read prompts, generate, write tokens, logits and times.

    python models/muse/tests/run_wafer.py --artifact ARTIFACT --dir hw/muse --data PACKED --prompts P --draft 6:1032 --out out.json       on the user node
    framework/tools/alcf_job.py submit NAME --layout hw/muse/layout.csl --channels 16 --include hw/muse ... --test "models/muse/tests/run_wafer.py --dir hw/muse --data PACKED --prompts P --draft 6:1032 --out out.json"
P: json, a list of dict(name, tokens, new, guesses [list, default 0 and the most]); the first one is run twice (with and without guesses) if it says nothing.
--draft BLOCK:CONTEXT (a wafer with a drafter): every text also with drafts alone and with drafts and the lookup behind them; the tokens and logits must not change.
--fills F,..: after that, the same texts without guesses once more with each of these fill orders instead of models/muse/plan/fill.json (file names there, e.g. fill-wide.json): the tokens and logits must not change, the times may.
--expect E: json of tests/export_loop.py, the tokens and logits a run without attention must give (a wafer without pools).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                         # noqa: E402
from models.muse.gen.front import GMAX                                   # noqa: E402
from models.muse.gen.wafer import plan_from_json                         # noqa: E402
from models.muse.host.device import Device, log                          # noqa: E402
from models.muse.host.engine import FILL, Engine                         # noqa: E402
from models.muse.host.loader import Packed                               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--artifact", required=True); p.add_argument("--mode", default="hw"); p.add_argument("--dir", required=True); p.add_argument("--data", required=True); p.add_argument("--prompts", required=True)
p.add_argument("--expect"); p.add_argument("--out", default="out.json"); p.add_argument("--scales", default="", help="XS:CA:CV"); p.add_argument("--clock", type=float, default=749e6)
p.add_argument("--fills", default=""); p.add_argument("--draft", default="")
p.add_argument("--sweep-below", type=int, default=1000, help="--leads and --blocks take the texts with fewer tokens than this")
p.add_argument("--leads", default="", help="with --draft: the short texts (--sweep-below) once more with drafts and lookup and these values of the driver's `lead` (csl/driver.csl, pace)")
p.add_argument("--blocks", default="", help="with --draft: the texts below 1,000 tokens once more with drafts and lookup and blocks of these lengths")
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
z = pack.Scales(*(int(v) for v in a.scales.split(":"))) if a.scales else pack.Scales()
packed = Packed(a.data, z)
jobs = json.loads(Path(a.prompts).read_text())
expected = lambda: json.loads(Path(a.expect).read_text()) if a.expect and Path(a.expect).exists() else {}          # (read when a run has ended: the twin may still be working on it)
res, bad = [], 0


draft = tuple(int(v) for v in a.draft.split(":")) if a.draft else None


def run(j, g, fill, block=0, lead=0):
    global bad
    e.init(1)
    t0 = time.monotonic()
    toks, logit, ts, cnt = e.generate(j["tokens"], j["new"], stop=j.get("stop", ()), guesses=g, draft=(block, draft[1], lead) if draft else None)
    dt = np.diff(ts) & 0xFFFFFFFF
    r = dict(name=j["name"], prompt=len(j["tokens"]), guesses=g, tokens=toks, logits=[float(v) for v in logit], new=len(toks), seconds=round(time.monotonic() - t0, 3),
             tokens_per_s=float(a.clock * len(dt) / dt.sum()) if len(dt) else None, cycles_per_token=float(np.median(dt)) if len(dt) else None, fed=int(cnt[4]), right=int(cnt[5]), wrong_tags=int(cnt[7]))
    if fill: r["fill"] = fill
    if block: r["block"] = block
    if lead: r["lead"] = lead
    first = next((x for x in res if x["name"] == j["name"]), None)                                      # every run of a text must give the same bits
    if first: r["same"] = first["tokens"] == toks and first["logits"] == r["logits"]; bad += not r["same"]
    want = expected()
    if j["name"] in want:
        x = want[j["name"]]
        n = min(len(toks), len(x["tokens"]))
        r["exact"] = toks[:n] == x["tokens"][:n] and np.array_equal(np.asarray(logit[:n], np.float32).view(np.uint32), np.asarray(x["logit_bits"][:n], np.uint32))
        r["compared"] = n; bad += not r["exact"]
    if "golden" in j:
        g_ = j["golden"]
        r["golden"] = next((i for i, (u, v) in enumerate(zip(toks, g_)) if u != v), min(len(toks), len(g_)))
    log(json.dumps({k: v for k, v in r.items() if k not in ("tokens", "logits")}) + f" {toks[:12]}")
    res.append(r)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


dev = Device(a.artifact, a.mode)
try:
    e = Engine(dev, w)
    t0 = time.monotonic()
    e.load(packed)
    log(f"model loaded in {time.monotonic() - t0:.0f} s")
    for fill in [None] + [f for f in a.fills.split(",") if f]:
        if fill: e.fill(FILL.parent / fill, z)
        for j in jobs:
            for g in j.get("guesses", [0, GMAX]) if not fill else [0]: run(j, g, fill)
            if draft and not fill:
                for g in (0, GMAX): run(j, g, fill, draft[0])
    for lead in (int(v) for v in a.leads.split(",") if v):
        for j in jobs:
            if len(j["tokens"]) < a.sweep_below: run(j, GMAX, None, draft[0], lead)
    for block in (int(v) for v in a.blocks.split(",") if v):
        for j in jobs:
            if len(j["tokens"]) < a.sweep_below: run(j, GMAX, None, block)
finally:
    dev.stop()
n = sum("exact" in r for r in res)
print("DONE", len(res), "runs;", f"{n} compared with the twin," if n else "", f"{sum('same' in r for r in res)} compared with an earlier run of the same text, {bad} wrong")
sys.exit(bad != 0)
