#!/usr/bin/env python3
"""A model that is too big for one wafer (GPT-OSS-120B: 36 layers, 128 experts each, 64 GB): what does ONE wafer, or a few, bring if the rest runs on GPUs?   First estimate, MODELLED, before any measurement with this model.

  layers    a wafer takes whole layers (weights, KV): the GPUs do the others.                                               token = (1 - s) T_g + s N t_w + 2 R
  drafts    the wafer holds a complete smaller model that fits (GPT-OSS-20B, our engine) or the big model with only its most used experts; it writes k tokens ahead, the GPUs check them in one pass
            E(k) = (1 - a^(k+1)) / (1 - a) tokens per round; round = k t_d + R + T_v   (waiting), or max(T_v + R, k t_d) if the wafer already writes the next block while the GPUs check (ahead)

Measured: t_d = 0.49 ms, the wafer writes GPT-OSS-20B without guesses; memory of a cell with the weights of 6 layers x 32 experts: 24.6 KB of 48; R of our SDK path 1.7 ms.
Assumed until measured: T_g, the time of GPT-OSS-120B for one user on four A100 (10 ms; GPT-OSS-20B on one A100 needs 5 to 9); T_v = T_g (1 + 0.02 k); a, the chance that a drafted token is the one the big model writes.
Published accepted lengths at k = 6 for this target (tokens per pass, own token included): EAGLE-3 3.3, a distilled 1.7B drafter 4.0 to 4.4 (arXiv 2611.18859, pp. 36, 43): a = 0.72 and 0.79 to 0.83."""
import sys

TG, TD, N = 10.0, 0.49, 36
E = lambda a, k: (1 - a ** (k + 1)) / (1 - a)
tv = lambda k: TG * (1 + 0.02 * k)


def best(a, R, ahead, t_d=TD, limit=64):
    f = lambda k: (max(tv(k) + R, k * t_d) if ahead else k * t_d + R + tv(k)) / E(a, k)
    k = min(range(1, limit + 1), key=f)
    return k, f(k)


def main():
    per = 16.4                                                              # KB per cell for one full layer of 128 experts: 24.6 KB / (6 x 32) x 128
    room = 32.0                                                             # KB of weights a cell can hold when neither embedding nor head is in it [estimate]
    low, high = 6 * int(room / per), int(6 * room / per)                    # six regions of 361 x 361 tile the wafer (2 x 3), about 100,000 PEs stay for KV; whole layers per region, or layers divided over two regions
    print(f"one full layer needs {per} KB per cell of a region; with {room:.0f} KB per cell and six regions a wafer holds {low} to {high} of {N} layers, with room for a short KV cache only")
    print(f"the most used 32 of 128 experts in all {N} layers: {N / 6 * 32 * 24.6 / (6 * 32):.1f} KB per cell in six regions: the memory of today's engine")
    print(f"\nGPUs alone {TG} ms per token [assumed].  Wafers that take whole layers (link 20 us):")
    for m in (1, 2, 3, 4):
        print(f"  {m} wafer{'s' if m > 1 else ''}: " + " to ".join(f"{TG / ((1 - s) * TG + s * N * 0.020 + 0.04 * m):.1f}" for s in (min(1.0, m * low / N), min(1.0, m * high / N))) + " times")
    print("\nOne wafer that drafts (best k), speed against the GPUs alone, by the chance a that a draft is right and the link:")
    print("     a    tokens at k=6 |  R = 0.02 ms: waiting      ahead     |  R = 1.7 ms (our SDK path)          |  R = 50 ms (two sites)")
    for a in (0.72, 0.80, 0.85, 0.90, 0.95):
        c = []
        for R in (0.02, 1.7, 50):
            for ahead in (False, True):
                k, t = best(a, R, ahead)
                c.append(f"{TG / t:4.1f}x (k={k:2d})")
        print(f"   {a:.2f}      {E(a, 6):4.2f}      |  {c[0]}  {c[1]}  |  {c[2]}  {c[3]}  |  {c[4]}  {c[5]}")
    k, t = best(0.72, 0.0, False, t_d=1.0)
    print(f"\nFor comparison, a small draft head on the GPUs themselves (a = 0.72, 1 ms per draft [assumed]): {TG / t:.1f} times (k={k})")


if __name__ == "__main__":
    main()
