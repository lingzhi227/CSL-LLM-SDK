#!/usr/bin/env python3
"""S1, validation of the GPU part: loads, predicted by the simulation and committed, then run for real with gpu/replay_vllm.py.

    python3 sim/validate.py predict            -> sim/loads3/*.json, data/derived/s1_validation3_prediction.csv
    python3 sim/validate.py compare REPLAY...  -> data/derived/s1_validation3_result.csv
    python3 sim/validate.py dev                   the 35 loads of the first two checks again (development data), against their real runs

History.  Version 1 of the engine model: 20 loads (sim/loads), predictions at c00919b, FAILED: median error of the mean times 13 %, largest 70 %, because the cache was modelled as "room for so many tokens".  Version 2 follows
vLLM's block pool and has measured mixed steps; 15 new loads (sim/loads2), predictions at b2d6701: TTFT 4.9 %, TPOT 13.6 %, time of a call 3.2 %: FAILED by TPOT.  Version 3 also knows conversations of different lengths
(measured); it was developed on these 35 loads, so they prove nothing for it.  The 15 loads of `predict` are new again: other seeds, other sizes.

Two models, two traces each, eight minutes.  ToolAgent: the recorded hour at several speeds.  Copilot and TraceLab: a fixed number of conversations at the same time, each from somewhere inside an episode on (sim/load.py:
sessions), pauses cut to 60 s.  After eight minutes no call is sent any more and what runs is finished.
Accepted, fixed before the run: for mean TTFT, mean TPOT and mean time of a call, the median over the 15 loads of the absolute error is at most 10 %.  Every load, the largest error and P99 are reported whatever they are.
Also fixed before the third run: the capacity question may use the simulation only where the predicted cache hit is at least 0.97.  In this region the mean time of a call should be within 10 % in every single load (claim 2).  Outside, near the limit
of the cache, errors up to 40 % were seen on development data.
Nothing is fitted to a replay."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim"))
import engine as E          # noqa: E402
import load as L            # noqa: E402

MODELS = {"gptoss20b": dict(tables=["s1-oss-40-003", "s1-oss-40-004", "s1-mix-oss-001", "s1-uneven-oss-001"], limit=131_000, gpus="1 x A100 40 GB", traces=dict(toolagent=(1000, 2000, 2700), copilot=(2, 5, 7, 10))),
          "qwen38_27b": dict(tables=["s1-qwen-4x40-002", "s1-mix-qwen-001", "s1-uneven-qwen-001"], limit=256_000, gpus="4 x A100 40 GB", traces=dict(copilot=(4, 6, 11, 17), tracelab=(2, 4, 6, 9)))}
MINUTES, MAXGAP = 8, 60


def tables(m):
    return E.Tables(m, [ROOT / f"data/gpu/{f}.json" for f in MODELS[m]["tables"]])


def simulate(m, episodes, minutes):
    g = E.Engine(tables(m))
    rows = E.as_rows(E.run(g, episodes, 60 * minutes))
    return g, rows


def dev():
    import glob
    for f in sorted(glob.glob(str(ROOT / "data/gpu/s1-replay-*-001.json"))) + sorted(glob.glob(str(ROOT / "data/gpu/s1-replay2-*-001.json"))):
        for run in json.load(open(f))["runs"]:
            n, q = run["load"][:-5], E.summary(run["calls"])
            d = json.load(open(ROOT / f"sim/{'loads2' if 'replay2' in f else 'loads'}/{n}.json"))
            p = E.summary(simulate("gptoss20b" if n.startswith("gpt") else "qwen38_27b", d["episodes"], d["minutes"])[1])
            print(n, f"hit {p['cache_hit']:.2f}/{q['cache_hit']:.2f} ", "  ".join(f"{k} {p[k + '_mean']:.3f}/{q[k + '_mean']:.3f} ({100 * (p[k + '_mean'] / q[k + '_mean'] - 1):+.0f} %)" for k in ("ttft", "tpot", "total")))


def main():
    if sys.argv[1] == "dev":
        return dev()
    if sys.argv[1] == "predict":
        (ROOT / "sim/loads3").mkdir(exist_ok=True)
        out = []
        for m, c in MODELS.items():
            for trace, sizes in c["traces"].items():
                for k, f in enumerate(sizes):
                    name = f"{m}_{trace}_{f}"
                    e = L.make(trace, f, MINUTES, c["limit"], MAXGAP, 900 + f) if trace == "toolagent" else L.sessions(trace, f, MINUTES, c["limit"], MAXGAP, 900 + f)
                    json.dump(dict(trace=trace, size=f, minutes=MINUTES, limit=c["limit"], max_gap=MAXGAP, seed=900 + f, episodes=e), open(ROOT / f"sim/loads3/{name}.json", "w"))
                    g, rows = simulate(m, e, MINUTES)
                    out.append(dict(load=name, model=m, gpus=c["gpus"], trace=trace, size=f, places=len(e), busy=round(g.busy / max(g.now, 1), 3), seconds=round(g.now, 1), **{k2: round(v, 5) for k2, v in E.summary(rows).items()}))
                    print(json.dumps(out[-1]), flush=True)
        with open(ROOT / "data/derived/s1_validation3_prediction.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
        return
    pred = {r["load"]: r for r in csv.DictReader(open(ROOT / "data/derived/s1_validation3_prediction.csv"))}
    out = []
    for f in sys.argv[2:]:
        for run in json.load(open(f))["runs"]:
            p, s = pred[run["load"][:-5]], E.summary(run["calls"])
            r = dict(load=run["load"][:-5], calls_predicted=int(p["calls"]), calls=s["calls"], hit_predicted=float(p["cache_hit"]), hit=round(s["cache_hit"], 4))
            for k in ("ttft", "tpot", "total"):
                for q in ("mean", "p50", "p90", "p99"):
                    a, b = float(p[f"{k}_{q}"]), s[f"{k}_{q}"]
                    r.update({f"{k}_{q}_predicted": round(a, 4), f"{k}_{q}": round(b, 4), f"{k}_{q}_error_%": round(100 * (a / b - 1), 1)})
            out.append(r)
            print(r["load"], f"calls {r['calls_predicted']}/{r['calls']}  hit {r['hit_predicted']:.2f}/{r['hit']:.2f} ", "  ".join(f"{k} {r[k + '_mean_predicted']:.3f}/{r[k + '_mean']:.3f} ({r[k + '_mean_error_%']:+.0f} %)" for k in ("ttft", "tpot", "total")))
    with open(ROOT / "data/derived/s1_validation3_result.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    safe = [r for r in out if r["hit_predicted"] >= 0.97]
    print(f"claim 2: {len(safe)} of {len(out)} loads with a predicted hit of at least 0.97; errors of the mean time of a call there:", [r["total_mean_error_%"] for r in safe])
    for k in ("ttft", "tpot", "total"):
        for q in ("mean", "p50", "p99"):
            e = sorted(abs(r[f"{k}_{q}_error_%"]) for r in out)
            print(f"{k} {q}: median error {e[len(e) // 2]:.1f} %, largest {e[-1]:.1f} %;  mean over all points, signed {sum(r[f'{k}_{q}_error_%'] for r in out) / len(out):+.1f} %")


if __name__ == "__main__":
    main()
