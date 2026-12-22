#!/usr/bin/env python3
"""One pass of a GDN region on one clock: every PE's stamps (tests/test_chain.py --dump: DIR/stats-<region>.npz) aligned
as in the low-level study (wse3-lowlevel-study/looped.md, Q5), then the pass's steps in the order of its protocol,
each from the latest PE of the event it waits for to the latest PE of its own event.

    python3 models/qwen4/tools/timeline.py DIR [--region 1] [--hop 2.33] [--hopv 2.08] [--tau 34]

Clocks (CS-3): every PE's clock starts at 0 when the launch f_init reaches it; the launch runs along every row from
west to east at --hop cycles a column, every row has its own start L_y.
L_y of the region's rows comes from a router-only message with a fixed latency --tau from the sender's stamp to the
receiver's (34 cycles, measured in the study): the router PE's record of the experts' numbers down and up the stream
column, L_y = router.ids_out - stream.ids_in(y) + tau + hopv |y - YC|; the mid row is the router's row (L = 0). True
time = local + L_y + hop x (local x, y).
Accuracy of a step across PEs: about +-20 cycles. A step that ends at an event only some PEs stamp is from the latest
stamp it waits for to the latest of those.
"""
import argparse
from pathlib import Path

import numpy as np

S = dict(stream=["start", "up sums A in", "x A out", "KQ in", "y A in", "up sums B in", "x B out", "ids in", "y B in",
    "end"], mid=["P A in", "gate A out (if r was there)", "GX in", "q k out", "scalars out", "SS in", "o squares out",
    "o out", "experts' sums in", "activations out"], router=["squares A in", "r A out", "GDN sums in", "scalars out",
    "o squares in", "r_o out", "logits in", "ids out", "p out"],
    cells=["MA in", "GX in", "KQ in", "O in", "MB in", "EX in", "ids in", "EX activations in"])
# (step, the event it waits for, its event): events are (role, index); a step lasts from the latest PE of the first to
# the latest PE of the second
STEPS = [("mix A: streams to the row (squares, h', multicast)", ("stream", 0), ("cells", 0)),
         ("mix A: down products, column sums to the mid row", ("cells", 0), ("mid", 0)),
         ("    norm factors A at the router (squares in -> r out)", ("router", 0), ("router", 1)),
         ("mix A: gates, down the column, up products, row sums", ("mid", 0), ("stream", 1)),
         ("mix A: x at the stream PE", ("stream", 1), ("stream", 2)),
         ("GDN in: x along the row", ("stream", 2), ("cells", 1)),
         ("GDN in: products, column sums (98)", ("cells", 1), ("mid", 2)),
         ("conv., q k at the mid PE", ("mid", 2), ("mid", 3)),
         ("KQ: down the column, diagonal, row sums", ("mid", 3), ("stream", 3)),
         ("KQ along the row", ("stream", 3), ("cells", 2)),
         ("state sums, column sums (64)", ("cells", 2), ("mid", 5)),
         ("    scalars: mid row -> router (sums in)", ("mid", 4), ("router", 2)),
         ("    scalars at the router", ("router", 2), ("router", 3)),
         ("delta at the mid PE (needs SS and the router's scalars)", ("mid", 5), ("mid", 6)),
         ("    o squares to the router", ("mid", 6), ("router", 4)),
         ("    r_o at the router", ("router", 4), ("router", 5)),
         ("o out of the mid PE (after r_o)", ("router", 5), ("mid", 7)),
         ("O down the column, out products, row sums: y A", ("mid", 7), ("stream", 4)),
         ("mix B (all of it) to its up sums", ("stream", 4), ("stream", 5)),
         ("mix B: x at the stream PE", ("stream", 5), ("stream", 6)),
         ("experts: x B along the row", ("stream", 6), ("cells", 5)),
         ("router logits: products, sums, gather to the router", ("cells", 5), ("router", 6)),
         ("top 8 and p at the router", ("router", 6), ("router", 7)),
         ("ids: router -> stream column", ("router", 7), ("stream", 7)),
         ("ids along the row", ("stream", 7), ("cells", 6)),
         ("experts A: expansion, products, column sums (72)", ("cells", 6), ("mid", 8)),
         ("activations at the mid PE", ("mid", 8), ("mid", 9)),
         ("activations down the column", ("mid", 9), ("cells", 7)),
         ("experts B: products, row sums: y B", ("cells", 7), ("stream", 8)),
         ("end of the pass", ("stream", 8), ("stream", 9))]


def s32(v):
    v = np.asarray(v, np.int64) & 0xFFFFFFFF
    return np.where(v >= 2 ** 31, v - 2 ** 32, v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--region", type=int, default=1)
    p.add_argument("--hop", type=float, default=2.33)
    p.add_argument("--hopv", type=float, default=2.08)
    p.add_argument("--tau", type=float, default=34.0)
    a = p.parse_args()
    v = np.load(Path(a.dir) / f"stats-{a.region}.npz")
    XC, YC = int(v["XC"]), int(v["YC"])
    xs, ys = v["xs"], v["ys"]
    st, mid, ro, ce = (v[k].astype(np.int64) for k in ("stream", "mid", "router", "cells"))
    L = {int(y): float(s32(ro[7] - st[i, 7])) + a.tau + a.hopv * abs(int(y) - YC) for i, y in enumerate(ys)}
    t = {}
    t["stream"] = [s32(st[:, k]) + np.array([L[int(y)] for y in ys]) + a.hop * XC for k in range(10)]
    t["mid"] = [s32(mid[:, k]) + a.hop * xs for k in range(10)]
    t["router"] = [np.array([float(s32(ro[k])) + a.hop * XC]) for k in range(9)]
    Ly = np.array([L[int(y)] for y in ys])[:, None]
    t["cells"] = [s32(ce[:, :, k]) + Ly + a.hop * xs[None, :] for k in range(8)]
    t0 = float(np.min(t["stream"][0]))
    late = lambda e: float(np.max(t[e[0]][e[1]])) - t0
    print(f"region {a.region}: one pass, cycles after the first stream PE's start; a step = latest PE of its event - latest PE of the event it waits for")
    print(f"{'step':60} {'from':>8} {'to':>8} {'step':>7}   spread of its event over the PEs (min .. max)")
    for name, e0, e1 in STEPS:
        a0, a1 = late(e0), late(e1)
        x = t[e1[0]][e1[1]] - t0
        print(f"{name:60} {a0:8.0f} {a1:8.0f} {a1 - a0:7.0f}   {float(np.min(x)):.0f} .. {float(np.max(x)):.0f}  ({S[e1[0]][e1[1]]}, {e1[0]})")
    print(f"pass: {late(('stream', 9)):.0f} cycles to the last stream PE's end")


if __name__ == "__main__":
    main()
