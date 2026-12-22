#!/usr/bin/env python3
"""Where should the growing KV cache of Qwen3.8-27B sit: wafer SRAM, GPU memory, or both?  One conversation, no speculation, COMPOSED from measured parts.

The wafer holds N * C positions-times-layers of KV (N = 16 full-attention layers, C = 44,191 positions measured at the context limit).  A conversation of T > C does not fit.
Every placement below keeps the rest of the model on the wafer and is one point of a family with two numbers:

    share   part of every page's slots that belongs to this conversation (1: one conversation on the wafer; 1/4: four).  Its own positions still lie on all pages, so they are scanned as fast as before.
    k   layers whose whole KV stays on the wafer (no GPU, no crossing)
    c   positions of each of the other N - k layers that stay on the wafer; the GPU scans the other T - c AT THE SAME TIME and the two partial results are merged

    T_token = B + k w(T) + (N - k) max( w(c), g(T - c) + R )             needs  k T + (N - k) c <= N C

    k = 0, c = 0    all KV on the GPU (split e of the first estimate)
    k = 0, c > 0    "by position":  every layer is shared
    k > 0           "whole layers first":  fewer crossings; c may be 0

B  wafer time of a token without the KV scans [measured].   R  one round trip of the two messages, the free parameter: from "the query has left the wafer" to "the answer is back", without the GPU.
g  the KV server on an A100 40 GB: query in host memory -> scan -> answer and weights in host memory, seen by the CPU [measured on 34 sizes, data/gpu/g2-sweep-40-002.json, best of 12 variants of our kernel];
   four cards: the key-value heads divided over the four A100 of a Perlmutter node; heads are independent, so nothing is exchanged, every card answers for its own heads [measured, gpu/users_run.cu, data/gpu/x1-dev-004_sweep.json].
   Until 4 December the positions were divided and the partial answers merged over NVLink (gpu/scan_nvlink.cu, g2-nvlink-4x40-002): 141 us at 44K positions where the heads need 91, and the start was as long as the wafer's scan of a layer.
The formula was checked against 224 really coupled runs, largest error 1.5 % (analysis/g4a_compare.py); there the front was a GPU, or a clock that replays the wafer.
w  the wafer's scan.  It follows the positions PER PAGE of the pool, not the context (measured: fixed part + about 541 cycles per position and page), so a layer that gets x times the pages
   scans x times the positions in the same time plus a longer way.  A pool larger than today's 336 pages gets more far sub-pools, and each costs SUBPOOL_US: on a CS-3 a far sub-pool of 380 pages behind a
   400-row corridor added about 6,000 cycles per scan, with 516 pages in all [measured, models/qwen38/docs/kv-pages.md section 8 of this repository, run kv-v3-hyb134-hw-001].  The pools were measured alone; a whole wafer
   program with such a division does not exist.

NOT counted: merging the two partial results, speculation, bandwidth of the link beyond what one puts into R (12.3 KB each way: 1 us at 100 Gb/s).
Two wafers [MODELLED]: the layers divided over two wafers, all KV in SRAM at today's depth, two crossings per token.
Writes data/derived/placement.csv."""
import csv
import json
import math
from pathlib import Path

from breakeven import SHAPE, US, W, wafer_points
from breakeven_measured import at, vllm

ROOT = Path(__file__).resolve().parents[1]
M, N = "qwen38_27b", W["qwen38_27b"]["full_attention_layers"]
PTS = wafer_points(M)
C, token, _, scan = PTS[-1]
B = token - N * scan
SCAN = [(p[0], p[3]) for p in PTS]
PAGES, FAR_PAGES, SUBPOOL_US = 336, 380, 6000 * US
SERVER = {}
for r in json.load(open(ROOT / "data/gpu/g2-sweep-40-002.json"))["rows"]:
    SERVER[r["positions"]] = min(r["median_us"], SERVER.get(r["positions"], 1e9))
SERVER = sorted(SERVER.items())
HEADS = sorted((r["positions"], r["alone_us"]) for r in json.load(open(ROOT / "data/gpu/x1-dev-004_sweep.json"))["rows"] if r["part"] == "request" and r["model"] == 0 and r["heads_over"] == 4)
GPUS = {"1x40": SERVER, "4x40": HEADS}
CONTEXTS = [8192, 16384, 24576, 32768, 44191, 49152, 57344, 65536, 81920, 98304, 114688, 130000]
RS = [1, 2, 5, 10, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000]
STEPS = 200


def w(c, units=1.0):
    """wafer scan of c positions in a pool of `units` times today's pages"""
    if c <= 0:
        return 0.0
    d = c / units
    if d > 1.001 * C:
        raise ValueError("does not fit")
    d = min(d, C)
    t = SCAN[0][1] if d <= SCAN[0][0] else next(x + (y - x) * (d - a) / (b - a) for (a, x), (b, y) in zip(SCAN, SCAN[1:]) if a <= d <= b)
    return t + (SUBPOOL_US * math.ceil((units - 1) * PAGES / FAR_PAGES) if units > 1 else 0)


def g(x, gpu):
    t = GPUS[gpu]
    if x <= 0:
        return 0.0
    if x <= t[0][0]:
        return t[0][1]
    return next(a + (b - a) * (x - p) / (q - p) for (p, a), (q, b) in zip(t, t[1:]) if p <= x <= q)


def shared(T, units, R, gpu, room=C, _memo={}):
    """best split by position of one layer that owns `units` pools: (us, positions on the wafer)"""
    key = (T, round(units, 6), gpu, round(room))
    if key not in _memo:
        top = min(T, units * room)
        cs = [top * i / STEPS for i in range(STEPS + 1)]
        _memo[key] = [(w(c, max(units, 1e-9)), g(T - c, gpu), c) for c in cs]
    return min((a if gp == 0 else max(a, gp + R), c) for a, gp, c in _memo[key])


def placements(T, R, gpu, share=1.0):
    """{name: (token us, k, c)}"""
    room = C * share
    out = {"all KV on the GPU": (B + N * (g(T, gpu) + R), 0, 0)}
    family = []
    for k in range(0, N + 1):
        left = N - k * T / room
        if T <= room:
            units = 1.0
        elif left < 0:
            break
        else:
            units = left / (N - k) if k < N else 1.0
        whole = k * w(T, max(1.0, T / room))
        t, c = shared(T, units, R, gpu, room) if k < N else (0.0, 0)
        family.append((B + whole + (N - k) * t, k, round(c)))
    out["by position"] = family[0]
    out["by layer, rest on the GPU"] = min((B + k * w(T, max(1.0, T / room)) + (N - k) * (g(T, gpu) + R), k, 0) for _, k, _ in family)
    out["best mix"] = min(family)
    return out


def two_wafers(T, R):
    return B + N * w(T, max(1.0, T / C)) + 2 * R


def main():
    base, rows = vllm()[M], []
    for gpu in GPUS:
        for T in CONTEXTS:
            for R in RS:
                p = placements(T, R, gpu)
                r = dict(gpu=gpu, context=T, R_us=R, wafer_alone_us=round(B + N * w(T), 1) if T <= C else "")
                for name, (t, k, c) in p.items():
                    r[name + " us"] = round(t, 1)
                r["best mix k"], r["best mix c"] = p["best mix"][1:]
                r.update({f"GPUs alone {conf} us": round(at(pts, T), 1) for conf, pts in sorted(base.items())})
                r["two wafers us (modelled)"] = round(two_wafers(T, R), 1)
                rows.append(r)
    with open(ROOT / "data/derived/placement.csv", "w", newline="") as f:
        o = csv.DictWriter(f, list(rows[0])); o.writeheader(); o.writerows(rows)
    print(f"B {B:.0f} us, C {C}, scan at C {scan:.0f} us")
    for gpu in GPUS:
        for T in (16384, 44191, 65536, 130000):
            for R in (10, 50, 100, 300, 1000, 2000):
                r = next(x for x in rows if (x["gpu"], x["context"], x["R_us"]) == (gpu, T, R))
                print(gpu, T, R, "wafer", r["wafer_alone_us"], "| allGPU %.2f  position %.2f  layer %.2f  mix %.2f (k=%d c=%d)  two wafers %.2f  GPUs 2x40 %.1f ms" % (
                    *(r[n + " us"] / 1e3 for n in ("all KV on the GPU", "by position", "by layer, rest on the GPU", "best mix")), r["best mix k"], r["best mix c"], r["two wafers us (modelled)"] / 1e3, r["GPUs alone 2x40 us"] / 1e3))


if __name__ == "__main__":
    main()
