#!/usr/bin/env python3
"""The pool of a sparse-attention layer (docs/qsa.md): geometry, colours, routes, program parameters and a test layout.
(Cycles and capacity: gen/qsa_cost.py)

    python3 models/qwen4/gen/qsa.py --N 32 --SF 16 --bud 24 --front feed --out build/qsa-t [--compile]
      (--front feed: the pool alone; band: with its band rows)

N: columns of the region (128); slots per page SF; blocks attended without a selection, and at most: --bud (512).
  --front feed: the band rows are replaced by feeders and sinks of packets (tests of the pool alone).
Coordinates here: x = 0 .. N (the stream column is N / 2), row 0 and 1 the band rows, from row 2 the pool. A pool
stands under its region (`flip`: over it, mirrored north-south). The links of farther pools may run through: 4
colours (`passing`) are kept free in every PE, the pool's own link colours are a parameter.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, PEResources, Region, Route, best_segment, csl_route, csl_struct, reduce_resources,      # noqa: E402
                                       row_multicast, row_reduce, verify, ColorRegistry)
from framework.gen.emit import Place, RouteMap                         # noqa: E402

# dims of a slice, query heads of a KV head, positions of a chunk, bins, index groups of a page
D, NH, CP, NB, GROUPS = 16, 8, 16, 64, 4
P1, P2, NPK, NS = 42, 80, 27, 25
LINK_DOWN, LINK_UP = 52, 16                                            # words of the links
# the link up carries 2^-5 times the attention's output: the region multiplies it with 2^11 sigmoid(gate) in f16 and
# must not overflow (commit 4d8745d)
UP_SCALE = 2.0 ** -5
VSCALE = 2.0 ** -5  # V is stored times 2^-5: f16 sums of weights times values stay below 65,504
KB, KTOP = 40, 100
POLY = (177.5, 62.0, 14.0859375)  # 256 2^f = (256 + c1 f) + f^2 (c2 + c3 f), |f| <= 1/2: fit() below, times 256, as f16
LM = 40                                                               # longest list of chosen slots of a page
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def _rope():
    """constants of framework/csl/lib/rope_math.csl: pi / 2 in four parts, the first three with 7 significant bits;
    Cephes sinf, cosf"""
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    rest = Decimal("1.570796326794896619231321691639751442098584699687552910487472296153908203143104")
    parts = []
    for _ in range(3):
        q = Decimal(2) ** (math.floor(math.log2(abs(float(rest)))) - 6)
        v = (rest / q).to_integral_value(rounding="ROUND_HALF_EVEN") * q
        parts.append(float(v))
        rest -= v
    v = [*parts, f32(float(rest)), f32(2 / math.pi), 12582912.0,
        *map(f32, (-1.6666654611e-1, 8.3321608736e-3, -1.9515295891e-4, 4.166664568298827e-2, -1.388731625493765e-3,
        2.443315711809948e-5)), 1.0]
    return dict(zip(("p1", "p2", "p3", "p4", "two_over_pi", "magic", "s1", "s2", "s3", "c1", "c2", "c3", "conc"), v))
ROPE = _rope()


class Fixed:
    """a colour registry that hands out given colours, for lines on disjoint PEs"""
    def __init__(self, **by): self.by = by
    def alloc(self, name, count=1, switchable=False, scope=None):
        c = self.by[name.rsplit(".", 1)[-1]]
        assert len(c) >= count, name
        return tuple(c[:count])


class QsaPlan:
    def __init__(self, N=128, SF=223, bud=512, front="band", model="SIM", links=None, passing=None):
        assert N % 32 == 0 and N >= 32, "the index slices have 16 dims, the stream column may not split a block of 16 columns"
        self.N, self.SF, self.bud, self.front, self.model = N, SF, bud, front, model
        # pages, middle column, slices of a KV head, slices of an index group
        self.W, self.XC, self.HR, self.GR = N + 1, N // 2, N // 8, N // 16
        # slots of an index group, slots a slice ranks, words of a page's bitmap
        self.SG = -(-SF // GROUPS)
        self.RS = -(-self.SG // self.GR)
        self.BW = -(-SF // 16)
        self.H = 2 * self.HR + 4
        # constant of the attention scores: 1 / sqrt(dims), as base-2 logarithms
        self.rq = f32(math.log2(math.e) / math.sqrt(2 * N))
        self.y_s = (2 + self.HR, 3 + self.HR)                           # S0, S1
        reg = self.reg = ColorRegistry()
        self.own_links = tuple(links) if links else None
        self.passing = tuple(passing) if passing else reg.alloc("passing links", 4)
        if passing: reg.reserve("passing links", passing)
        self.cv, self.ch, self.cm = (reg.alloc(n, 1)[0] for n in ("trunk.down", "row", "column"))
        self.v, self.w = (reg.alloc(n, 2) for n in ("inward", "outward"))
        # between the two softmax rows only, where nothing goes outward; with links of its own the pool has 14 colours
        # instead of 16
        self.x_ = self.w if links else reg.alloc("exchange", 2)
        self.ar = reg.alloc("reduce", 4)
        self.ru = reg.alloc("up", 3)                                    # a of KV head 0, of KV head 1, l
        # down from, up to the region's mid PEs: only the band rows hold them (the exchange colours are free there), and
        # the region above
        self.ld, self.lu = links or self.x_
        m = {"SIM": SIM, "CS3": CS3}[model]
        row = Region(0, 0, self.W, 1)
        fixed = Fixed(seg=self.ar[:2], lead=self.ar[2:])
        self.ard = {(h, s): row_reduce(row, fixed, D * NH, "auto", f"a{h}.{s}", root=self.root_col(h, s), model=m)
            for h in (0, 1) for s in range(self.HR)}
        self.lrd = row_reduce(row, fixed, NB, "auto", "l", root=self.XC, model=m)
        self.hmc = {s: row_multicast(row, Fixed(h=(self.ch,)), P1, "h", root=self.tap_col(s), model=m)
            for s in range(self.HR)}
        self.hmc["S"] = row_multicast(row, Fixed(h=(self.ch,)), NPK, "h", root=self.XC, model=m)
        # band A: sums of squares to the norm PE
        self.nrd = row_reduce(row, fixed, NS, "auto", "n", root=self.XC, model=m, root_owns=False)
        for c in (*self.ard.values(), self.lrd, self.nrd, *self.hmc.values()): verify(c)
        self.res = self._resources()
        self.routes = self._routes()
        self._verify()

    # ---- geometry ----
    def x_of(self, j): return j + (j >= self.XC)
    # KV slice of the half's row h (from outside): 16 dims, the columns 8 s .. 8 s + 7
    def slice_of(self, h): return 2 * (h % self.GR) + h // self.GR
    def h_of(self, s): return (s % 2) * self.GR + s // 2
    def y(self, half, h): return 2 + h if half == 0 else self.y_s[1] + self.HR - h
    def tap_col(self, s): return self.x_of(8 * s)
    def root_col(self, half, s): return self.x_of(8 * s + 1 + half)

    def place(self, t):
        """page, slot of the block of position t"""
        return (t >> 2) % self.W, (t >> 2) // self.W

    def divide(self):
        """constants of slot = (block DR) >> DS, right for every block below 2^16 and in 32 bits"""
        for ds in range(16, 32):
            dr = -(-(1 << ds) // self.W)
            if dr * 65535 < 1 << 32 and all((b * dr) >> ds == b // self.W for b in range(65536)): return dr, ds
        raise ValueError("no reciprocal")

    # ---- dims ----
    def kv_dims(self, j):
        """column j's two dims of a head of 256 (q, k, v)"""
        n = self.N // 4                                                 # rotated pairs (32)
        return (j, j + n) if j < n else (2 * n + 2 * (j - n), 2 * n + 2 * (j - n) + 1)

    def ix_dims(self, j):
        """column j's two dims of an index vector of 128 (even columns)"""
        if j % 2: return None
        i, m = j // 16, (j % 16) // 2
        n = self.N // 4
        return (8 * i + m, 8 * i + m + n) if i < self.N // 32 else (2 * n + 16 * (i - self.N // 32) + 2 * m, 2 * n
            + 16 * (i - self.N // 32) + 2 * m + 1)

    # ---- routes ----
    def _routes(self) -> RouteMap:
        m, HR, GR = RouteMap(), self.HR, self.GR
        # direction towards the softmax PEs, and away, per half
        inw = ("SOUTH", "NORTH")
        outw = ("NORTH", "SOUTH")
        for s in range(HR):                                             # trunk: the rows of slice s in both halves
            x, h = self.tap_col(s), self.h_of(s)
            t0, t1 = self.y(0, h), self.y(1, h)
            m.add(x, 0, self.cv, Route("RAMP", ("SOUTH",)), "trunk")
            for y in range(1, t1 + 1):
                m.add(x, y, self.cv, Route("NORTH", (("RAMP",) if y in (t0, t1) else ())
                    + (("SOUTH",) if y < t1 else ())), "trunk")
        for y in range(0, self.y_s[0] + 1):
            m.add(self.XC, y, self.cv, Route("RAMP", ("SOUTH",)) if y == 0
                else Route("NORTH", ("RAMP",) if y == self.y_s[0] else ("SOUTH",)), "trunk of the norm packet")
        for half in (0, 1):
            for h in range(HR):
                y, s = self.y(half, h), self.slice_of(h)
                for coll in (self.hmc[s], self.ard[half, s]):
                    for p in range(self.W):
                        for c, rt in coll.positions[p].routes.items(): m.add(p, y, c, rt, coll.name)
                xr = self.root_col(half, s)                             # returns
                m.add(xr, y, self.ru[half], Route("RAMP", ("NORTH",)), "up")
                for yy in range(y - 1, 1, -1): m.add(xr, yy, self.ru[half], Route("SOUTH", ("NORTH",)), "up")
                for x in range(self.W):
                    m.add(x, y, self.v[h % 2], Route("RAMP", (inw[half],)), "inward")
                    if h: m.add(x, y, self.v[(h - 1) % 2], Route(outw[half], ("RAMP",)), "inward")
                    if h % GR: m.add(x, y, self.w[h % 2], Route("RAMP", (outw[half],)), "outward")
                    if h % GR < GR - 1: m.add(x, y, self.w[(h + 1) % 2], Route(inw[half], ("RAMP",)), "outward")
                    m.add(x, y, self.cm, Route(inw[half], ("RAMP",) + ((outw[half],) if h else ())), "column")
        for p in range(self.W):
            for coll in (self.hmc["S"], self.lrd):
                for c, rt in coll.positions[p].routes.items():
                    m.add(p, self.y_s[0], c, Route(rt.rx, (*rt.tx, "SOUTH")) if coll is self.hmc["S"] else rt,
                        coll.name)
            m.add(p, self.y_s[1], self.ch, Route("NORTH", ("RAMP",)), "norm packet, decisions")
            for half in (0, 1):
                y = self.y_s[half]
                d = ("SOUTH", "NORTH")[half]
                m.add(p, y, self.v[(HR - 1) % 2], Route(outw[half], ("RAMP",)), "inward")
                m.add(p, y, self.cm, Route("RAMP", (outw[half],)), "column")
                m.add(p, y, self.x_[half], Route("RAMP", (d,)), "exchange")
                m.add(p, y, self.x_[1 - half], Route(d, ("RAMP",)), "exchange")
        for y in range(self.y_s[0], 1, -1):
            m.add(self.XC, y, self.ru[2], Route("RAMP" if y == self.y_s[0] else "SOUTH", ("NORTH",)), "up")
        if self.front == "band": self._band_routes(m)
        if self.front == "feed":
            for s in range(HR):
                for half in (0, 1): m.add(self.root_col(half, s), 1, self.ru[half], Route("SOUTH", ("RAMP",)), "up")
            m.add(self.XC, 1, self.ru[2], Route("SOUTH", ("RAMP",)), "up")
        return m

    def _band_routes(self, m):
        """rows 0 and 1. Their lanes use colours of the pool's rows: index words w, index packet ch, KV words v, norm
        sums ar"""
        N, X = self.N, self.x_of
        def line(a, b, c, name, taps=()):  # from a to b along row 0, also to the taps between
            d = 1 if b > a else -1
            to, fr = ("EAST", "WEST") if d > 0 else ("WEST", "EAST")
            m.add(a, 0, c, Route("RAMP", (to,)), name)
            for x in range(a + d, b, d): m.add(x, 0, c, Route(fr, (("RAMP",) if x in taps else ()) + (to,)), name)
            m.add(b, 0, c, Route(fr, ("RAMP",)), name)
        for i in range(N // 16):
            for k in range(1, 8): line(X(16 * i + 2 * k), X(16 * i + 2 * k - 2), self.w[k % 2], "index words")
            line(X(16 * i), X(16 * i + 8), self.ch, "index packet")
        for j in range(N):
            if j % 8: line(X(j), X(j - 1), self.v[j % 2], "KV words")
            m.add(X(j), 0, self.ld, Route("NORTH", ("RAMP",)), "link")
            m.add(X(j), 0, self.lu, Route("SOUTH", ("NORTH",)), "link")
            m.add(X(j), 1, self.lu, Route("RAMP", ("NORTH",)), "link")
        for p in range(self.W):
            for c, rt in self.nrd.positions[p].routes.items(): m.add(p, 0, c, rt, "norm sums")
        for s in range(self.HR):  # row 1: what comes up a trunk is multicast over the 8 columns of the slice
            for half in (0, 1):
                r, c = self.root_col(half, s), self.ru[half]
                m.add(r, 1, c, Route("SOUTH", ("RAMP", "WEST", "EAST")), "a")
                for j in range(8):
                    x = X(8 * s + j)
                    if x != r:
                        m.add(x, 1, c, Route("EAST" if x < r else "WEST", ("RAMP",)
                            + ((("WEST",) if x < r else ("EAST",)) if 0 < j < 7 else ())), "a")
        for x in range(self.W):
            m.add(x, 1, self.ru[2], Route("SOUTH", ("WEST", "EAST")) if x == self.XC
                else Route("EAST" if x < self.XC else "WEST", ("RAMP",)
                + ((("WEST",) if x < self.XC else ("EAST",)) if 0 < x < self.W - 1 else ())), "l")

    def _verify(self):
        m, W, HR = self.routes, self.W, self.HR
        for s in range(HR):
            h = self.h_of(s)
            assert self.slice_of(h) == s
            assert m.trace(self.tap_col(s), 0, self.cv) == sorted([(self.tap_col(s), self.y(0, h)),
                (self.tap_col(s), self.y(1, h))])
            for half in (0, 1):
                assert m.trace(self.tap_col(s), self.y(half, h), self.ch) == [(p, self.y(half, h)) for p in range(W)
                    if p != self.tap_col(s)]
        assert m.trace(self.XC, 0, self.cv) == [(self.XC, self.y_s[0])] and m.trace(self.XC, self.y_s[0],
            self.ch) == sorted([(p, self.y_s[0]) for p in range(W) if p != self.XC]
            + [(p, self.y_s[1]) for p in range(W)])
        for x in (0, self.XC, W - 1):
            for half in (0, 1):
                assert m.trace(x, self.y_s[half], self.cm) == sorted((x, self.y(half, h)) for h in range(HR))
                ys = [self.y(half, h) for h in range(HR)] + [self.y_s[half]]
                for h in range(HR): assert m.trace(x, ys[h], self.v[h % 2]) == [(x, ys[h + 1])]
                for h in range(HR):
                    if h % self.GR: assert m.trace(x, ys[h], self.w[h % 2]) == [(x, ys[h - 1])]
            assert m.trace(x, self.y_s[0], self.x_[0]) == [(x, self.y_s[1])] and m.trace(x, self.y_s[1],
                self.x_[1]) == [(x, self.y_s[0])]
        if self.front == "band":
            X = self.x_of
            for i in range(self.N // 16): assert m.trace(X(16 * i), 0, self.ch) == [(X(16 * i + 8), 0)]
            for j in range(self.N):
                if j % 8: assert m.trace(X(j), 0, self.v[j % 2]) == [(X(j - 1), 0)]
                if j % 2 == 0 and j % 16: assert m.trace(X(j), 0, self.w[(j % 16) // 2 % 2]) == [(X(j - 2), 0)]
            for s in range(HR):
                for half in (0, 1):
                    assert m.trace(self.root_col(half, s), self.y(half, self.h_of(s)),
                        self.ru[half]) == [(X(8 * s + c), 1) for c in range(8)]
            assert m.trace(self.XC, self.y_s[0], self.ru[2]) == [(x, 1) for x in range(W) if x != self.XC]
        assert not any(set(rs) & (set(self.passing) - {self.ld, self.lu})
            for rs in m.at.values()), "a PE uses a colour kept for passing links"
        self.check = dict(pes=len(m.at), max_colours=m.max_colors(), colours=len(self.reg.used()))

    def _resources(self):
        r = PEResources()
        out = {}
        a = reduce_resources(r, "a")
        out["slice"] = dict(iq_h=r.iq("h"), iq_v=r.iq("v"), iq_m=r.iq("m"), iq_u=r.iq("u"), oq_v=r.oq("v"),
            oq_u=r.oq("u"), oq_h=r.oq("x"), oq_x=r.oq("x"), ut_h=r.ut("h"), ut_v=r.ut("v"), ut_m=r.ut("m"),
            ut_x=r.ut("x"), ut_u=r.ut("u"), **{f"t_{k}": r.task(k) for k in ("h", "x", "v", "m", "w", "u")})
        out["slice_a"] = a
        r = PEResources()
        l = reduce_resources(r, "l")
        out["soft"] = dict(iq_h=r.iq("h"), iq_v=r.iq("v"), iq_x=r.iq("x"), oq_x=r.oq("x"), oq_m=r.oq("m"),
            oq_h=r.oq("h"), oq_up=r.oq("up"), ut_h=r.ut("h"), ut_ho=r.ut("h"), ut_v=r.ut("v"), ut_x=r.ut("x"),
            ut_xo=r.ut("xo"), ut_mo=r.ut("mo"), **{f"t_{k}": r.task(k)
            for k in ("h", "v", "x", "xo", "mo", "ho", "w", "up")})
        out["soft_l"] = l
        r = PEResources()
        n = reduce_resources(r, "n")
        out["band"] = dict(iq_l=r.iq("l"), iq_g=r.iq("g"), iq_k=r.iq("k"), iq_i=r.iq("i"), oq_g=r.oq("g"),
            oq_k=r.oq("k"), oq_d=r.oq("d"), oq_i=r.oq("i"), ut_l=r.ut("l"), ut_g=r.ut("g"), ut_k=r.ut("k"),
            ut_d=r.ut("d"), **{f"t_{k}": r.task(k) for k in ("l", "g", "m", "k", "d")})
        out["band_n"] = n
        r = PEResources()
        out["norm_n"] = reduce_resources(r, "n")
        out["norm"] = dict(oq_d=r.oq("d"), ut_d=r.ut("d"), t_d=r.task("d"))
        r = PEResources()
        out["back"] = dict(iq_l=r.iq("l"), iq_0=r.iq("0"), iq_1=r.iq("1"), oq_o=r.oq("o"), ut_l=r.ut("l"),
            ut_0=r.ut("0"), ut_1=r.ut("1"), ut_o=r.ut("o"), **{f"t_{k}": r.task(k) for k in ("l", "0", "1", "o")})
        return out

    # ---- CSL text ----
    def header(self) -> List[str]:
        dr, ds = self.divide()
        o = [f"const QP = .{{ .W = {self.W}, .DR = {dr}, .DS = {ds}, .RQ = {self.rq!r}, .DQ = {1 / (2 * self.N)!r}, .DI = {1 / self.N!r}, .SF = {self.SF}, .SG = {self.SG}, .RS = {self.RS}, .GR = {self.GR}, .BW = {self.BW}, .BUD = {self.bud}, .KB = {KB}, .KTOP = {KTOP} }};",
            "const QROPE = " + csl_struct({k: repr(v) for k, v in ROPE.items()}) + ";", "const QPOLY = .{ "
            + ", ".join(f".c{i + 1} = {c!r}" for i, c in enumerate(POLY)) + " };"]
        return o + [f"const q_{k} = {csl_struct(v)};" for k, v in self.res.items()]

    def _slice(self, half, h, x, csl):
        s = self.slice_of(h)
        tap, up = x == self.tap_col(s), x == self.root_col(half, s)
        role = dict(half=half, first=h == 0, gi=h % self.GR, tap=tap, up=up)
        c = dict(h_in=self.cv if tap else self.ch, h_out=self.ch, v_in=self.v[(h - 1) % 2], v_out=self.v[h % 2],
            w_in=self.w[(h + 1) % 2], w_out=self.w[h % 2], m=self.cm, up=self.ru[half])
        cfg = csl_struct(self.ard[half, s].positions[x].cfg)
        return f"@set_tile_code({{x}}, {{y}}, \"{csl}/slice.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .LOOP = LOOP, .HOST = HOST, .FILL = FILL, .P = QP, .r = {csl_struct(role)}, .c = {csl_struct(c)}, .q = q_slice, .a_rd = {cfg}, .a_rd_res = q_slice_a }});"

    def _soft(self, half, x, csl):
        ctr = half == 0 and x == self.XC
        c = dict(h_in=self.cv if ctr else self.ch, h_out=self.ch, v_in=self.v[(self.HR - 1) % 2],
            x_in=self.x_[1 - half], x_out=self.x_[half], m=self.cm, up=self.ru[2])
        cfg = csl_struct(dict(self.lrd.positions[x].cfg, var_n=True)) if half == 0 else "0"
        return (f"@set_tile_code({{x}}, {{y}}, \"{csl}/soft.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .LOOP = LOOP, .P = QP, .poly = QPOLY, .r = {csl_struct(dict(s=half, centre=ctr))}, "
            f".c = {csl_struct(c)}, .q = q_soft, .l_rd = {cfg}, .l_rd_res = q_soft_l }});")

    def _band(self, j, csl):
        e = j % 2 == 0
        n = self.N // 4
        d = self.ix_dims(j)
        role = dict(even=e, m=(j % 16) // 2, c=j % 8, rq=j < n, ri=e and d[0] < n, tag=j == self.XC - 1)
        c = dict(link=self.ld, ig_in=self.w[(role["m"] + 1) % 2], ig_out=self.w[role["m"] % 2], im=self.ch,
            kv_in=self.v[(j + 1) % 2], kv_out=self.v[j % 2], down=self.cv)
        return (f"@set_tile_code({{x}}, {{y}}, \"{csl}/band.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .LOOP = LOOP, .P = QP, .r = {csl_struct(role)}, .c = {csl_struct(c)}, .q = q_band, .rope = QROPE, "
            f".s_rd = {csl_struct(self.nrd.positions[self.x_of(j)].cfg)}, .s_rd_res = q_band_n }});")

    def links_through(self, links):
        """routes of other pools' links that run through this one: links = [(colour, "SOUTH" or "NORTH": where the words
        go on the wafer)], every column but the middle one, every row"""
        assert all(c in self.passing for c, _ in links) and len({c for c, _ in links}) == len(links)
        return [(c, Route({"SOUTH": "NORTH", "NORTH": "SOUTH"}[d], (d,))) for c, d in links]

    def programs(self, csl: str) -> Dict[Tuple[int, int], str]:
        """the tile-code statement of every PE, by coordinates of the pool (row 0 = band A)"""
        idle = f"@set_tile_code({{x}}, {{y}}, \"{csl}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}) }});"
        code = {(x, y): idle for x in range(self.W) for y in (0, 1)}
        for half in (0, 1):
            for x in range(self.W):
                code[x, self.y_s[half]] = self._soft(half, x, csl)
                for h in range(self.HR): code[x, self.y(half, h)] = self._slice(half, h, x, csl)
        if self.front == "feed":
            f = lambda prog, n, c: f"@set_tile_code({{x}}, {{y}}, \"{csl}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .n = {n}, .colour = {c}, .W = {self.W} }});"
            for x in range(self.W):
                code[x, 0] = f("feed", 0, 0)
                code[x, 1] = f("sink", 0, 0)
            for s in range(self.HR):
                code[self.tap_col(s), 0] = f("feed", P1 + 2 * P2, self.cv)
                for half in (0, 1): code[self.root_col(half, s), 1] = f("sink", D * NH, self.ru[half])
            code[self.XC, 0] = f("feed", NPK, self.cv)
            code[self.XC, 1] = f("sink", 2 * NH, self.ru[2])
        if self.front == "band":
            for j in range(self.N):
                code[self.x_of(j), 0] = self._band(j, csl)
                code[self.x_of(j),
                    1] = (f"@set_tile_code({{x}}, {{y}}, \"{csl}/back.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .LOOP = LOOP, .r = .{{ .c = {j % 8} }}, "
                    f".c = {csl_struct(dict(l=self.ru[2], a0=self.ru[0], a1=self.ru[1], up=self.lu))}, .q = q_back }});")
            code[self.XC,
                0] = (f"@set_tile_code({{x}}, {{y}}, \"{csl}/norm.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .LOOP = LOOP, .P = QP, .c = .{{ .down = {self.cv} }}, .q = q_norm, "
                f".s_rd = {csl_struct(self.nrd.positions[self.XC].cfg)}, .s_rd_res = q_norm_n }});")
        return code

    def route_text(self, flip=False, through=()) -> Dict[Tuple[int, int], Tuple[str, ...]]:
        """the colour statements of every PE; flip: the pool stands mirrored north-south (its region below it); through:
        links of other pools [(colour, "SOUTH" or "NORTH")]"""
        conf, pl, extra = {}, Place(flip=flip), self.links_through(through)
        for x in range(self.W):
            for y in range(self.H):
                rs = [(c, pl.route(rt)) for c, rt in sorted(self.routes.at.get((x, y), {}).items())] + (extra
                    if x != self.XC else [])
                if rs:
                    conf[x, y] = tuple(f"@set_color_config({{x}}, {{y}}, @get_color({c}), {csl_route(rt)});"
                        for c, rt in rs)
        return conf

    def tiles(self, csl: str, flip=False, through=()) -> Dict[Tuple[int, int], Tuple[str, ...]]:
        """program and routes of every PE, by coordinates of the pool (row 0 = band A)"""
        code, conf = self.programs(csl), self.route_text(flip, through)
        return {xy: (t, *conf.get(xy, ())) for xy, t in code.items()}

    def body(self, csl: str, at=(0, 0), flip=False, through=()) -> List[str]:
        """layout text of the pool with its corner at `at`"""
        t = self.tiles(csl, flip, through)
        return emit({(x, self.H - 1 - y): v for (x, y), v in t.items()} if flip else t, at)

    def to_json(self):
        return dict(N=self.N, SF=self.SF, bud=self.bud, front=self.front, model=self.model, links=(self.ld, self.lu),
            own_links=self.own_links, passing=self.passing, check=self.check, colours=self.reg.table())


# (files without own_links: the links were the exchange colours)
def plan_from_json(d):
    return QsaPlan(d["N"], d["SF"], d["bud"], d["front"], d["model"], d.get("own_links"), d["passing"])


# ---- PEs described one by one -> loops over equal ones ----
def progressions(v):
    left, out = sorted(set(v)), []
    while left:
        a, have, best = left[0], set(left), (1, 1)
        for b in left[1:17]:
            s, n = b - a, 1
            while a + s * n in have: n += 1
            if n > best[0] or (n == best[0] and s < best[1]): best = (n, s)
        n, s = best
        out.append((a, s, n))
        gone = {a + s * i for i in range(n)}
        left = [x for x in left if x not in gone]
    return out


def emit(cells, at=(0, 0), xy=None) -> List[str]:
    """loops over equal statements; cells: {(x, y): statements with {x}, {y}}; xy: functions that make the coordinates'
    expressions from the loop variables (default: + at)"""
    by = defaultdict(lambda: defaultdict(set))
    out = []
    for (x, y), t in cells.items(): by[t][y].add(x)
    fx, fy = xy or ((lambda v: f"{v} + {at[0]}" if at[0] else v), (lambda v: f"{v} + {at[1]}" if at[1] else v))
    for t, rows in by.items():
        same = defaultdict(list)
        for y, xs in rows.items(): same[frozenset(xs)].append(y)
        for xs, ys in same.items():
            for a, s, n in progressions(ys):
                out.append(f"  for (@range(u16, {a}, {a + s * (n - 1) + 1}, {s})) |y| {{")
                for b, u, k in progressions(xs):
                    out.append(f"    for (@range(u16, {b}, {b + u * (k - 1) + 1}, {u})) |x| {{ "
                        + " ".join(q.replace("{x}", fx("x")).replace("{y}", fy("y")) for q in t) + " }")
                out.append("  }")
    return out


def pools_body(pools, csl: str) -> List[str]:
    """the layout text of several pools, e.g. all of the wafer: pools = [(plan, (x0, y0) as in body(), flip, through)];
    the plans have one shape and may differ in their own link colours.
    Every program statement is written once for all pools that have it on a PE (one loop over arrays of their
    corners; a mirrored pool counts its rows upwards); routes are written once per own link colours, orientation and
    set of passing links"""
    H = pools[0][0].H
    out = []
    def loops(cells, ks):
        """cells {(x, y): statements} of the pools ks"""
        arr = lambda v: f"[{len(ks)}]{'bool' if isinstance(v[0], bool) else 'u16'}{{ " + ", ".join(str(e).lower()
            for e in v) + " }"
        fl = {pools[k][2] for k in ks}
        Y = [pools[k][1][1] + (H - 1 if pools[k][2] else 0) for k in ks]
        yx = {frozenset({False}): lambda v: f"PY + {v}", frozenset({True}): lambda v: f"PY - {v}"}.get(frozenset(fl),
            lambda v: f"(if (PF) PY - {v} else PY + {v})")
        out.append(f"  for (@range(u16, {len(ks)})) |q| {{")
        out.append(f"    const PXS = {arr([pools[k][1][0] for k in ks])}; const PYS = {arr(Y)}; const PX = PXS[q]; const PY = PYS[q];"
            + (f" const PFS = {arr([pools[k][2] for k in ks])}; const PF = PFS[q];" if len(fl) > 1 else ""))
        out.extend("  " + ln for ln in emit(cells, xy=(lambda v: f"PX + {v}", yx)))
        out.append("  }")
    # statement -> PE of the pool -> pools
    by = defaultdict(lambda: defaultdict(set))
    progs = {}
    for k, (p, *_r) in enumerate(pools):
        if (p.ld, p.lu) not in progs: progs[p.ld, p.lu] = p.programs(csl)
        for xy, t in progs[p.ld, p.lu].items(): by[t][xy].add(k)
    for t, cells in by.items():
        groups = defaultdict(set)
        for xy, ks in cells.items(): groups[tuple(sorted(ks))].add(xy)
        for ks, xys in groups.items(): loops({xy: (t,) for xy in xys}, ks)
    rg = defaultdict(list)
    for k, (p, at, flip, through) in enumerate(pools): rg[p.ld, p.lu, flip, tuple(through)].append(k)
    for (_ld, _lu, flip, through), ks in rg.items(): loops(pools[ks[0]][0].route_text(flip, list(through)), ks)
    return out


EXPORTS = (("kv", "[*]u16"), ("ex", "[*]u16"), ("ix", "[*]u16"), ("is", "[*]f16"), ("raw", "[*]f16"),
    ("part", "[*]f16"), ("rb", "[*]f32"), ("top", "[*]u16"), ("ctl", "[*]u32"), ("lim", "[*]f32"), ("stats", "[*]u32"),
    ("vin", "[*]u32"), ("vout", "[*]f32"), ("c32", "[*]f32"))


def test_layout(p: QsaPlan, csl: str, flip=False, fill=True, loop=False, two=None, host=True) -> Tuple[str, List[dict]]:
    """the pool with its testers, written by pools_body as the wafer's are: front feed: in its band rows; band: a row of
    link testers above it (below it if mirrored). The links of other pools run through it, without traffic.
    host=False: the slices as in production (the host reaches only ctl and lim), contents only from the steps
    themselves. two: a second plan; then a pool of each, the second one mirrored below the first (one statement per
    program for both), each with its testers.
    Returns the layout text and the pools' places for the test: [{base: wafer row of the pool's row 0 of the test
    (its testers' row, or band row A), flip, at: the corner as for pools_body}]"""
    top = int(p.front == "band")
    H = p.H + top
    thr = lambda q: [(c, ("SOUTH", "NORTH")[i % 2]) for i, c in enumerate(c for c in q.passing
        if c not in (q.ld, q.lu))]
    pls = [(p, (0, 0 if flip else top), flip, thr(p))] if two is None else [(p, (0, top), False, thr(p)),
        (two, (0, top + p.H), True, thr(two))]
    body = pools_body(pls, csl)
    # at: the pool's corner (pools_body)
    places = [dict(base=H - 1 if flip else 0, flip=flip, at=pls[0][1])] if two is None else [dict(base=0, flip=False,
        at=pls[0][1]), dict(base=2 * H - 1, flip=True, at=pls[1][1])]
    if top:
        for q, pf, yt in ([(p, flip, p.H if flip else 0)] if two is None else [(p, False, 0), (two, True, 2 * H - 1)]):
            pl = Place(flip=pf)
            t = lambda on, e: f"@set_tile_code({{x}}, {{y}}, \"{csl}/link.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .on = {str(on).lower()}, .even = {str(e).lower()}, .down = {q.ld}, .up = {q.lu} }});"
            rt = tuple(f"@set_color_config({{x}}, {{y}}, @get_color({c}), {csl_route(pl.route(r))});"
                for c, r in ((q.ld, Route("RAMP", ("SOUTH",))), (q.lu, Route("SOUTH", ("RAMP",)))))
            body += emit({(q.x_of(j), yt): (t(True, j % 2 == 0), *rt)
                for j in range(q.N)} | {(q.XC, yt): (t(False, False),)})
    HT = H * (1 if two is None else 2)
    o = [f"// GENERATED by models/qwen4/gen/qsa.py: {p.to_json()}",
        f"const LOOP: bool = {str(loop).lower()}; const HOST: bool = {str(host).lower()}; const FILL: bool = {str(fill).lower()};",
        *p.header(), f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {p.W}, .height = {HT} }});",
        "layout {", f"  @set_rectangle({p.W}, {HT});", *body]
    used = {"feed": {"vin", "vout"}, "band": {"c32", "vin", "vout"}}[p.front] | {"ctl", "lim",
        "stats"} | ({"kv", "ex", "ix", "is", "raw", "part", "rb", "top"} if host else set())
    return "\n".join(o + [f"  @export_name(\"{n}\", {t}, true);" for n, t in EXPORTS if n in used]
        + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]) + "\n", places


def fit():
    """coefficients of 2^f = (1 + c1 f) + f^2 (c2 + c3 f) on [-1/2, 1/2], smallest largest relative error with f16
    coefficients near the minimax ones"""
    import numpy as np
    f = np.linspace(-.5, .5, 2001)
    best = None
    A = np.stack([f, f ** 2, f ** 3], 1) / 2 ** f[:, None]
    w = np.ones(len(f))
    for _ in range(200):  # iteratively reweighted least squares towards the minimax
        c, *_ = np.linalg.lstsq(A * w[:, None], (2 ** f - 1) / 2 ** f * w, rcond=None)
        e = np.abs((1 + A @ c * 2 ** f) / 2 ** f - 1)
        w = w * (e / e.max() + .02) ** .5
        w /= w.max()
        if best is None or e.max() < best[0]: best = (e.max(), c)
    return best


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--N", type=int, default=32)
    a.add_argument("--SF", type=int, default=24)
    a.add_argument("--bud", type=int, default=264)
    a.add_argument("--front", default="feed", choices=["feed", "band"])
    a.add_argument("--model", default="SIM", choices=["SIM", "CS3"])
    a.add_argument("--out")
    a.add_argument("--compile", action="store_true")
    a.add_argument("--fit", action="store_true")
    a.add_argument("--flip", action="store_true", help="mirrored north-south: the region is below the pool")
    a.add_argument("--no-fill", action="store_true",
        help="the slices do not make the tests' contents themselves: the host loads them (production memory)")
    a.add_argument("--loop", action="store_true", help="the programs as in production, without times")
    a.add_argument("--production", action="store_true",
        help="the slices as on the wafer: --loop, --no-fill and no host access but ctl and lim (tests start at position 0)")
    a.add_argument("--links", help="the pool's own link colours, e.g. 4,5")
    a.add_argument("--passing", help="the 4 colours of passing links, e.g. 4,5,6,7")
    a.add_argument("--two", help="link colours of a second pool, mirrored below the first, e.g. 6,7")
    a = a.parse_args()
    if a.fit:
        print(fit())
        return
    ints = lambda v: tuple(int(x) for x in v.split(",")) if v else None
    p = QsaPlan(a.N, a.SF, a.bud, a.front, a.model, ints(a.links), ints(a.passing))
    two = QsaPlan(a.N, a.SF, a.bud, a.front, a.model, ints(a.two), ints(a.passing)) if a.two else None
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    if a.production: a.loop, a.no_fill = True, True
    text, places = test_layout(p, os.path.relpath(ROOT / "models/qwen4/csl/qsa", d), a.flip, not a.no_fill, a.loop, two,
        not a.production)
    (d / "layout.csl").write_text(text)
    (d / "plan.json").write_text(json.dumps(dict(p.to_json(), flip=a.flip, fill=not a.no_fill, loop=a.loop,
        host=not a.production, pools=places, links2=two and [two.ld, two.lu]), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, width=p.W, height=p.H, **p.check,
        layout_kb=(d / "layout.csl").stat().st_size // 1024)))
    if a.compile:
        rows = (p.H + int(p.front == "band")) * (2 if two else 1)       # with the testers' row of each pool (test_layout)
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={p.W + 7},{rows + 2}",
            "--fabric-offsets=4,1", "--memcpy", "--channels=1", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
