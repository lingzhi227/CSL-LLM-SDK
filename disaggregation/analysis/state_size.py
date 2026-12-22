#!/usr/bin/env python3
"""How big is the state that moves from a GPU to the wafer, how long does the SDK host path need for it, and is that faster than
letting the wafer read the prompt itself?  Writes data/derived/state_load.csv.

State sizes: derived from the model shapes and the formats the wafer engines store (docs/wafer-data.md section 2).
Load time:   bytes / the host-to-wafer rate measured with bulk 32-bit copies (173 MB/s with 1 channel, 202 MB/s with 8).  A real load
             adds per-transfer overhead and is not measured yet.
Own prefill: measured on the CS-3 (data/raw/*_prefill.json, dsv2lite_wafer-hw-005.json).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
H2D = {"173 MB/s": 173e6, "202 MB/s": 202e6}
FMT = dict(
    gptoss20b=dict(grow=12 * 2048, fixed=lambda p: 12 * 2048 * min(p, 127), note="f16; 12 window layers keep the last 127 positions"),
    qwen38_27b=dict(grow=16 * 2112, fixed=lambda p: 48 * 48 * 128 * 128 * 4 + 8_000_000, note="FP8 + E8M0; GDN state f32 and convolution history (about 8 MB)"),
    deepseek_v2_lite=dict(grow=27 * 1152, fixed=lambda p: 0, note="f16 latents"))


def own_prefill():
    out = {}
    g = json.load(open(RAW / "gptoss20b_wafer-hw-005_prefill.json"))["prompt_parts"]
    out["gptoss20b"] = {sum(x["tokens"] for x in v): sum(x["cycles"] for x in v) / 749e6 for v in g.values()}
    q = json.load(open(RAW / "qwen38_int-run-001_prefill.json"))["prefill_seconds_after_positions"]
    out["qwen38_27b"] = {int(k): v for k, v in q.items()}
    d = json.load(open(RAW / "dsv2lite_wafer-hw-005.json"))["prompts"]
    out["deepseek_v2_lite"] = {v["prompt_tokens"]: v["prompt_tokens"] / v["reading_tok_s"] for v in d.values() if v["prompt_tokens"] >= 1000}
    return out


def gptoss_pool_bytes(p):
    """What the engine's present entry (host/device.py Region.set_position) sends: every word of the cache PEs of all page rows."""
    segs, R = ((0, 12, 2), (12, 44, 2), (0, 44, 65)), 44                           # gen/wafer.py PRODUCTION
    depth = max(sum(n for a, b, n in segs if a <= k < b) for k in range(R))
    SF = (depth + 1) // 2 * 2
    per_pe = (3 * 2 * SF * 16 + 3 * 2 * 16) * 2
    return 4 * 8 * 45 * R * 4 * per_pe


def main():
    rows = []
    for m, pts in own_prefill().items():
        for p, t in sorted(pts.items()):
            f = FMT[m]
            grow, fixed = f["grow"] * p, f["fixed"](p)
            r = dict(model=m, positions=p, growing_MB=grow / 1e6, fixed_MB=fixed / 1e6, total_MB=(grow + fixed) / 1e6, wafer_prefill_s=t)
            for k, bw in H2D.items():
                r[f"load_s_at_{k}"] = (grow + fixed) / bw
            r["wafer_prefill_over_load"] = t / r["load_s_at_202 MB/s"]
            if m == "gptoss20b":
                r["load_s_whole_pool_202"] = gptoss_pool_bytes(p) / 202e6
            rows.append({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT / "data/derived/state_load.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    print(f"{'model':17s} {'positions':>9s} {'state MB':>9s} {'load 173':>9s} {'load 202':>9s} {'own prefill':>11s}  prefill / load")
    for r in rows:
        print(f"{r['model']:17s} {r['positions']:9d} {r['total_MB']:9.0f} {r['load_s_at_173 MB/s']:9.2f} {r['load_s_at_202 MB/s']:9.2f} {r['wafer_prefill_s']:11.2f}  {r['wafer_prefill_over_load']:5.2f}"
              + (f"   (present entry sends the whole pool: {r['load_s_whole_pool_202']:.1f} s)" if "load_s_whole_pool_202" in r else ""))


if __name__ == "__main__":
    main()
