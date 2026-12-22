#!/usr/bin/env python3
"""Break-even round trip of split (e), cut "scan", with MEASURED times on both sides.  One conversation, no speculation.

    R_wafer(c) = wafer scan(c) - GPU scan(c)                                           as fast as everything on the wafer
    R_gpu(c)   = (GPU-only token(c) - wafer token(c)) / N + wafer scan(c) - GPU scan(c)     as fast as everything on the GPU

Wafer: CS-3 records (data/derived/wafer_blocks.json).  GPU scan: analysis/gpu_scan.py, the best implementation per context; `handshake` = a CPU thread launches the scan and
waits for it, so R is only the way between the machines.  GPU-only token: vLLM 0.19 (data/gpu/g1-*.json), batch 1.
Shard: the same scan spread over four cards by positions; each card's time is the measured time at a quarter of the context, the exchange between the cards is NOT included
(composed, an optimistic estimate).  Writes data/derived/breakeven_measured.csv."""
import csv
import glob
import json
from pathlib import Path

from breakeven import SHAPE, W, wafer_points
from gpu_scan import best, load, scan_us

ROOT = Path(__file__).resolve().parents[1]
FILES = {"gptoss20b": "g1-oss", "deepseek_v2_lite": "g1-dsv2", "qwen38_27b": "g1-qwen"}


def vllm():
    """{model: {configuration: [(context, us per token)]}}, batch 1"""
    out = {}
    for m, k in FILES.items():
        for f in sorted(glob.glob(str(ROOT / f"data/gpu/{k}*.json"))):
            if "spec" in Path(f).name:                       # runs with the draft layer: another question
                continue
            d = json.load(open(f))
            card = "80" if d["memory_bytes"] > 60e9 else "40"
            pts = sorted((r["context"], r["ms_per_token"] * 1e3) for r in d["rows"] if r["batch"] == 1 and "ms_per_token" in r)
            if pts:
                out.setdefault(m, {})[f"{d['gpus']}x{card}"] = pts
    return out


def at(pts, c):
    if not pts or c > 1.01 * pts[-1][0]:
        return None                                     # no extrapolation, except over the last percent
    c = min(max(c, pts[0][0]), pts[-1][0])
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if a <= c <= b:
            return x + (y - x) * (c - a) / (b - a)
    return pts[-1][1]


def main():
    rows, base, out = load(), vllm(), []
    kern, hand = best(rows, "kernel_us"), best(rows, "handshake_us")
    r1 = lambda v: "" if v is None else round(v, 1)
    for card in ("40", "80"):
        for m in SHAPE:
            N = W[m]["full_attention_layers"]
            for c, token, block, scan in wafer_points(m):
                k, h, q = scan_us(kern, card, m, c, key="kernel_us"), scan_us(hand, card, m, c), scan_us(hand, card, m, c / 4)
                if k is None:
                    continue
                r = dict(card_GB=card, model=m, context=c, wafer_token_us=r1(token), wafer_scan_us=r1(scan), gpu_scan_kernel_us=r1(k), gpu_scan_handshake_us=r1(h),
                         R_wafer_us=r1(scan - h), gpu_scan_quarter_us=r1(q), R_wafer_four_cards_us=r1(scan - q))
                for conf, pts in sorted(base.get(m, {}).items()):
                    g = at(pts, c)
                    r[f"gpu_only_{conf}_us"] = r1(g)
                    r[f"R_gpu_{conf}_us"] = r1(None if g is None else (g - token) / N + scan - h)
                out.append(r)
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(ROOT / "data/derived/breakeven_measured.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    for r in out:
        print("  ".join(f"{k.replace('_us', '')} {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
