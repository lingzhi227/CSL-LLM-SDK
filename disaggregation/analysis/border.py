#!/usr/bin/env python3
"""When is it better to keep a whole layer's KV on the wafer than to share every layer by position?

With the SRAM full in both cases the GPUs scan N (n - C) positions per token, whatever the number k of whole layers is.  With the GPU's scan g(x) = f + s x and the GPU the slower side of a shared layer:

    T(0) - T(k) = k ( R + f - w )          the border is  R* = w - f          (w: the wafer's scan of one whole layer, f: the part of the GPU's scan that does not depend on the positions)

The GPU's bandwidth s cancels.  This script compares R* with a full search over k and c in placement.py, which uses the measured, not quite straight curve g.  Run from analysis/.  Writes data/derived/border.csv
Second part: the same rule on the published per-layer times of other people (Meta, context parallelism, arXiv 2411.01783, Tables 7 and 8)."""
import csv

import placement as p

N, C = p.N, p.C


def family(T, R, gpu):
    """(us, k, c) for every k that fits"""
    out = []
    for k in range(0, int(N * C // T) + 1):
        units = (N - k * T / C) / (N - k)
        t, c = p.shared(T, units, R, gpu, C)
        out.append((p.B + k * p.w(T, T / C) + (N - k) * t, k, round(c)))
    return out


def straight(gpu, a, b):
    """f and s of the straight line through g(a), g(b)"""
    s = (p.g(b, gpu) - p.g(a, gpu)) / (b - a)
    return p.g(a, gpu) - s * a, s


def main():
    rows = []
    print("  gpu   context   w us   f us  s ns  R* = w - f   border by search   loss of 'share all' at 10, 100, 1000 us [ms]")
    for gpu in p.GPUS:
        for T in (57344, 65536, 81920, 98304, 114688, 130000):
            most = int(N * C // T)
            a, b = T - C, (N * (T - C)) / (N - most)                          # positions per shared layer for k = 0 and for the largest k
            f, s = straight(gpu, a, b)
            w = p.w(T, T / C)
            border = next((R / 2 for R in range(0, 2000) if min(family(T, R / 2, gpu))[1] > 0), None)
            loss = [family(T, R, gpu)[0][0] - min(family(T, R, gpu))[0] for R in (10, 100, 1000)]
            rows.append(dict(gpu=gpu, context=T, w_us=round(w, 1), f_us=round(f, 1), s_ns=round(s * 1e3, 2), formula_us=round(w - f, 1), search_us=border, loss10_ms=round(loss[0] / 1e3, 2), loss100_ms=round(loss[1] / 1e3, 2), loss1000_ms=round(loss[2] / 1e3, 2)))
            print(f"  {gpu}  {T:7d}  {w:5.0f}  {f:5.0f}  {s * 1e3:4.2f}  {w - f:8.0f}  {border:14}        " + "  ".join(f"{x / 1e3:.2f}" for x in loss))
    with open(p.ROOT / "data/derived/border.csv", "w", newline="") as o:
        out = csv.DictWriter(o, list(rows[0])); out.writeheader(); out.writerows(rows)
    whole, half, query, back, layers = 38.9, 22.0, 32.3, 81.1, 126
    print(f"\nMeta, Llama-3 405B, 128K tokens, two nodes instead of one: a shared layer {half + query + back:.0f} us, a whole one {whole} us: do not share; predicted loss {layers * (half + query + back - whole) / 1e3:.1f} ms per token, measured {60.23 - 46.26:.1f} ms")


if __name__ == "__main__":
    main()
