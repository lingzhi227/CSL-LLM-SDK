#!/usr/bin/env python3
"""Attention band and KV pool of one region (docs/design.md sections 6 and 7): geometry, colors, routes, PE parameters, and a test layout with feeders in place of the region.

    python3 models/muse/gen/pool.py --nh 4 --ns 2 --spare 1 --R 2 --PG 24 --out build/pool-t --compile           (small; production: no shape arguments, --R 2 or 3, --PG 377)

Coordinates of the block: x = the region's columns, continued to the east for the pool (x = 0 .. PW - 1), y = 0 the band row (below the cells), y = 1 + PR k + r row r of page row k.
KV group g has the pool columns g PG .. g PG + PG - 1. Its slices' band PEs lie where the region's columns are, for a later group partly west of its pool: their packets (and their results on the way back) then
travel along the band row to the first column of the pool.
What the PEs do at a position (fill order, ring, which layers are global, the page a PE belongs to) is run-time data from the host: csl/fill.csl, ref/pool_engine.py Fill, and `ranks` here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope, column_multicast,   # noqa: E402
                                       column_reduce, csl_route, csl_struct, multicast_resources, reduce_resources, row_multicast,
                                       row_reduce, verify)
from framework.gen.emit import HERE, Place, RouteMap                   # noqa: E402
from framework.gen import tiles                                              # noqa: E402
from models.muse.gen import rope_consts                                # noqa: E402
from models.muse.gen.shape import HD, PROD, Shape                      # noqa: E402

D = 16                                                        # dims of a slice
CM = 16                                                       # csl/chunks.csl
NLM = 11                                                      # most layers of a region
NSEG = 16                                                     # csl/fill.csl: most segments of the fill order
KVW = 12288                                                   # words of a cache PE's kv, for every region: 2 global layers of 174 slots or 3 of 116 (11,136), window layers up to 9 x 4 slots (1,152)
KEEP = 1152                                                   # of these the window layers', kept once more for f_init(2)
MC = 11                                                       # most chunks of a page: 174 slots
KB, PRE, OUT = 64, 2.0 ** -24, 2.0 ** -40                     # csl/scan.csl, csl/band.csl: exponent bias, factor of the widening, what remains of both
POLY = (0.6931217908859253, 0.240247443318367, 0.05591786280274391, 0.009570102207362652)      # 2^f = 1 + f (c1 + f (c2 + ..)), |f| <= 1/2 (GPT-OSS, fitted)
QK, EPS, LOG2E = 3.87, 1e-5, 1.4426950408889634               # ref/official/config.json: qk_scale_factor, rms_norm_eps


def factor_consts(hd: int) -> Dict[str, float]:
    """csl/weights.csl: the norm factors' constants for heads of hd dims. Heads of a test are smaller: QK is then larger, so that the largest score stays 63.2."""
    return dict(E2=EPS * hd / 2, CY=QK * (HD / hd) ** .5 * LOG2E, RK=hd ** .5)


def k_order(shape: Shape, c: int) -> List[int]:
    """dims of slice c's stored keys, in memory order: the order of the query columns' values"""
    return shape.q_dims(c, 0) + shape.q_dims(c, 1)


class Fixed:
    """A color registry stand-in that hands out given colors, so that lines on disjoint PEs can share them."""
    def __init__(self, **by_suffix): self.by = by_suffix

    def alloc(self, name, count=1, switchable=False, scope=None):
        c = self.by[name.rsplit(".", 1)[-1]]
        assert len(c) >= count, name
        return tuple(c[:count])


class PoolPlan:
    def __init__(self, shape: Shape, R: int, PG: int, model="SIM", links=None, PW: int = 0, looped=False, kvw=KVW, keep=KEEP, mc=MC, stamps=True):
        s = self.shape = shape
        assert s.nh % 2 == 0, f"{s.nh} query heads per group: the packet of the weights (16 bits per head and slot, then an f32) needs an even number"
        self.R, self.PG, self.model, self.looped, self.kvw, self.keep, self.mc, self.stamps = R, PG, model, looped, kvw, keep, mc, stamps
        self.ns, self.nh, self.groups = s.ns, s.nh, s.groups
        yes = lambda b: "true" if b else "false"
        self.mode = f".LOOP = {yes(looped)}, .STAMPS = {yes(stamps)}"
        self.PR = s.ns + 1                                              # PE rows of a page
        self.S_ROW = s.ns // 2                                          # the softmax PE's
        self.W = s.W + 1                                                # band row: the region's columns
        self.PW = PW or max(self.W, s.groups * PG)                      # columns of the block
        self.NA = D * s.nh
        self.PKT = 10 * (s.nh + 2)                                      # words of a slice's packet
        m = {"SIM": SIM, "CS3": CS3}[model]
        # ---- colors ----
        band = Scope("band", (Region(0, -600, self.PW, 601),))          # the band row and everything the links cross above it
        pool = Scope("pool", (Region(0, 1, self.PW, self.PR * R),))
        reg = self.reg = ColorRegistry()
        if links: reg.hold("link", links, band)                         # the region chose them
        self.cv = reg.alloc("trunk.down", 1)[0]
        self.ret = reg.alloc("acc.ret", 2)                              # by the slice's parity: a neighbour's result may cross a slice's columns
        self.lc = reg.alloc("l.ret", 1)[0]
        self.chain = reg.alloc("gather", 4, scope=band)                 # two chains of two colors
        self.down, self.up = links or reg.alloc("link", 2, scope=band)
        self.ch = reg.alloc("row.packet", 1, scope=pool)[0]
        self.sr = reg.alloc("scores", 2, scope=pool)
        self.pc = reg.alloc("weights", 1, scope=pool)[0]
        self.ar = reg.alloc("rows", 4, scope=pool)
        self.tc = reg.alloc("trunk.up", 2, scope=pool)
        # ---- columns: taps (the trunks with the packets) and roots (the trunks with the results)
        self.slices = [(g, c) for g in range(s.groups) for c in range(s.ns)]
        self.tap: Dict[Tuple[int, int], int] = {}
        self.root: Dict[Tuple[int, int], int] = {}
        for g, c in self.slices:
            lo, hi = self.pool_cols(g)
            self.tap[g, c] = min(max(self.band_x(g, c, s.qcols + 1), lo), hi - 1)
            r = min(max(self.band_x(g, c, s.qcols // 2), lo), hi - 1)
            self.root[g, c] = r if r != self.tap[g, c] else r + 1 if r + 1 < hi else r - 1
        self.l_root = {}
        for g in range(s.groups):
            lo, hi = self.pool_cols(g)
            self.l_root[g] = min(max((self.band_x(g, 0, 0) + self.band_x(g, s.ns - 1, s.qcols - 1)) // 2, lo), hi - 1)
        # ---- lines ----
        page = Region(0, 0, 1, self.PR)
        self.s_n = s.nh * CM                                            # longest page reduce
        self.srd = column_reduce(page, Fixed(seg=self.sr), self.s_n, None, "s", root=self.S_ROW, model=m, root_owns=False)
        self.p_n = s.nh // 2 + s.nh * CM // 2 + 1
        self.pmc = column_multicast(page, Fixed(p=(self.pc,)), self.p_n, "p", root=self.S_ROW, model=m)
        fixed = Fixed(seg=self.ar[:2], lead=self.ar[2:])
        row = lambda g: Region(self.pool_cols(g)[0], 0, PG, 1)
        self.ard = {gc: row_reduce(row(gc[0]), fixed, self.NA // 2, "auto", f"a{gc}", root=x - self.pool_cols(gc[0])[0], model=m) for gc, x in self.root.items()}
        self.lrd = {g: row_reduce(row(g), fixed, s.nh, "auto", f"l{g}", root=x - self.pool_cols(g)[0], model=m) for g, x in self.l_root.items()}
        self.hmc = {gc: row_multicast(row(gc[0]), Fixed(h=(self.ch,)), self.PKT, "h", root=x - self.pool_cols(gc[0])[0], model=m, loopback=True) for gc, x in self.tap.items()}
        self.rank = {g: self._ranks(g) for g in range(s.groups)}
        # A root takes its two arms one after the other, the low one first. The nearest pages fill first; the arm they are in has the numbers everybody waits for, so it must be the second one:
        # the other arm's zeros are there long before.
        for g in range(s.groups):
            mid = self.rank[g].index(0)
            for c in [self.ard[g, c] for c in range(s.ns)] + [self.lrd[g]]:
                f = c.positions[c.root].cfg
                if c.root > mid and f["acc"] and f["fwd"]: f["c_acc"], f["c_fwd"] = f["c_fwd"], f["c_acc"]
        for c in (self.srd, self.pmc, *self.ard.values(), *self.lrd.values(), *self.hmc.values()): verify(c)
        self.res = self._resources()
        self.routes = self._routes()
        self._verify()

    # ---- geometry ----
    def band_x(self, g, c, u) -> int: return self.shape.xj(self.shape.first(g, c) + u)
    def pool_cols(self, g) -> Tuple[int, int]: return g * self.PG, (g + 1) * self.PG
    @property
    def height(self): return 1 + self.PR * self.R                       # band row and pool rows
    def y_of(self, k, r): return 1 + self.PR * k + r
    def row_of(self, c) -> int: return c + (c >= self.S_ROW)            # row of slice c in a page
    def slice_at(self, r) -> int: return r - (r > self.S_ROW)

    def chain_out(self, u) -> int:
        """color on which band PE u of a slice sends its gather words (u: 0 .. qcols - 1 queries, then the k PE; the v PE sends into the trunk)"""
        return self.chain[self.nh & 1] if u == self.shape.qcols else self.chain[2 * (u & 1) + (u >> 1 & 1)]

    def _ranks(self, g) -> List[int]:
        """rank of page p = 0 .. PG - 1 of group g: 0 is the one whose farthest slice is nearest, there (from the tap) and back (to the root)"""
        lo, _ = self.pool_cols(g)
        far = [max(abs(lo + p - self.tap[g, c]) + abs(lo + p - self.root[g, c]) for c in range(self.ns)) for p in range(self.PG)]
        order = sorted(range(self.PG), key=lambda p: (far[p], p))
        self.far = getattr(self, "far", {})
        self.far[g] = [far[p] for p in order]
        out = [0] * self.PG
        for i, p in enumerate(order): out[p] = i
        return out

    def page_x(self, g, rank) -> int: return self.pool_cols(g)[0] + self.rank[g].index(rank)

    # ---- routes ----
    def _routes(self) -> RouteMap:
        m, R, s = RouteMap(), self.R, self.shape

        def along_band(color, x, to, first, taps=(), who=""):
            """the band row from x to `to`, entering x from `first`; a PE of `taps` takes a copy; the last one's route is the caller's if it goes on"""
            d = 1 if to > x else -1
            src = first
            while x != to:
                m.add(x, 0, color, Route(src, (("RAMP",) if x in taps else ()) + (("EAST",) if d > 0 else ("WEST",))), who)
                src = "WEST" if d > 0 else "EAST"
                x += d
            return src

        def spread(color, x, taps, who):
            """what comes from the pool at (x, 0) goes to all band PEs of `taps`"""
            a, b = min(taps), max(taps)
            if x > b or x < a:
                end = b if x > b else a
                src = along_band(color, x, end, "SOUTH", (), who)
                x0, d = end, -1 if x > b else 1
            else:
                w, e = (("WEST",) if x > a else ()), (("EAST",) if x < b else ())
                m.add(x, 0, color, Route("SOUTH", (("RAMP",) if x in taps else ()) + w + e), who)
                for y in range(a, x): m.add(y, 0, color, Route("EAST", (("RAMP",) if y in taps else ()) + (("WEST",) if y > a else ())), who)
                for y in range(x + 1, b + 1): m.add(y, 0, color, Route("WEST", (("RAMP",) if y in taps else ()) + (("EAST",) if y < b else ())), who)
                return
            y = x0
            while a <= y <= b:
                go = (("EAST",) if d > 0 else ("WEST",)) if a <= y + d <= b else ()
                m.add(y, 0, color, Route(src, (("RAMP",) if y in taps else ()) + go), who)
                src, y = ("WEST" if d > 0 else "EAST"), y + d
        for g, c in self.slices:
            r, x, xs = self.row_of(c), self.tap[g, c], self.band_x(g, c, s.qcols + 1)
            # gather chains: query PE u -> u + 2, over the PE between them; the last two -> k -> v; then the trunk down, tapped in every page row, where the row's multicast starts
            q = s.qcols
            assert self.band_x(g, c, q + 1) == self.band_x(g, c, 0) + q + 1, "a slice is split by the stream column"
            for u in range(q + 1):
                a, to = self.band_x(g, c, u), min(u + 2, q) if u < q else q + 1
                m.add(a, 0, self.chain_out(u), Route("RAMP", ("EAST",)), "gather")
                if to == u + 2: m.add(a + 1, 0, self.chain_out(u), Route("WEST", ("EAST",)), "gather")
                m.add(self.band_x(g, c, to), 0, self.chain_out(u), Route("WEST", ("RAMP",)), "gather")
            src = along_band(self.cv, xs, x, "RAMP", (), "trunk down")
            m.add(x, 0, self.cv, Route(src, ("SOUTH",)), "trunk down")
            end = self.y_of(R - 1, r)
            for y in range(1, end + 1):
                tap = (y - 1) % self.PR == r
                m.add(x, y, self.cv, Route("NORTH", (("RAMP",) if tap else ()) + (("SOUTH",) if y < end else ())), "trunk down")
        # trunks up: page row k's root column sends to page row k - 1's, page row 0's to the band
        for x, r, back in [(self.root[g, c], self.row_of(c), self.ret[c % 2]) for g, c in self.slices] + [(self.l_root[g], self.S_ROW, self.lc) for g in range(self.groups)]:
            for k in range(R):
                col = self.tc[k % 2] if k else back
                y, stop = self.y_of(k, r), (self.y_of(k - 1, r) if k else 0)
                m.add(x, y, col, Route("RAMP", ("NORTH",)), "trunk up")
                for yy in range(y - 1, stop, -1): m.add(x, yy, col, Route("SOUTH", ("NORTH",)), "trunk up")
                if k: m.add(x, stop, col, Route("SOUTH", ("RAMP",)), "trunk up")
        for g, c in self.slices: spread(self.ret[c % 2], self.root[g, c], {self.band_x(g, c, u) for u in range(s.qcols)}, "acc.ret")
        for g in range(self.groups): spread(self.lc, self.l_root[g], {self.band_x(g, c, u) for c in range(s.ns) for u in range(s.qcols)}, "l.ret")
        for k in range(R):
            for g in range(self.groups):
                lo, _ = self.pool_cols(g)
                for p in range(self.PG):
                    for r in range(self.PR):
                        c = self.slice_at(r)
                        rows = (self.lrd[g],) if r == self.S_ROW else (self.ard[g, c], self.hmc[g, c])
                        for coll, o in ((self.srd, r), (self.pmc, r), *((z, p) for z in rows)):
                            for col, rt in coll.positions[o].routes.items(): m.add(lo + p, self.y_of(k, r), col, rt, coll.name)
        return m

    def _verify(self):
        m, s, R = self.routes, self.shape, self.R
        for g, c in self.slices:
            r, (lo, hi) = self.row_of(c), self.pool_cols(g)
            x, xs, xr = self.tap[g, c], self.band_x(g, c, s.qcols + 1), self.root[g, c]
            assert m.trace(xs, 0, self.cv) == sorted((x, self.y_of(k, r)) for k in range(R)), f"trunk {g} {c}"
            q = s.qcols
            for u in range(q + 1): assert m.trace(self.band_x(g, c, u), 0, self.chain_out(u)) == [(self.band_x(g, c, min(u + 2, q) if u < q else q + 1), 0)], "gather"
            for k in range(R): assert m.trace(x, self.y_of(k, r), self.ch) == [(p, self.y_of(k, r)) for p in range(lo, hi)], f"row packet {g} {c}"
            for k in range(1, R): assert m.trace(xr, self.y_of(k, r), self.tc[k % 2]) == [(xr, self.y_of(k - 1, r))]
            assert m.trace(xr, self.y_of(0, r), self.ret[c % 2]) == sorted((self.band_x(g, c, u), 0) for u in range(s.qcols)), f"return {g} {c}"
        for g in range(self.groups):
            x = self.l_root[g]
            for k in range(1, R): assert m.trace(x, self.y_of(k, self.S_ROW), self.tc[k % 2]) == [(x, self.y_of(k - 1, self.S_ROW))]
            assert m.trace(x, self.y_of(0, self.S_ROW), self.lc) == sorted((self.band_x(g, c, u), 0) for c in range(s.ns) for u in range(s.qcols)), f"l {g}"
        pool = [set(v) for (x, y), v in m.at.items() if y > 0]
        self.free = sorted(set(range(20)) - set().union(*pool))         # colors no pool PE uses: the lanes of other regions may take them
        self.check = dict(pes=len(m.at), max_colors=m.max_colors(), colors=len(self.reg.used()), free_in_pool=self.free)
        assert len(self.free) >= 3

    def _resources(self):
        out = {}
        r = PEResources()
        out["cache"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s", acc=False), p_mc=multicast_resources(r, "p", send=False), a_rd=dict(reduce_resources(r, "a"), ut2=r.ut("a2")))
        # a tap and a root column are never the same PE: their two extra streams share an input queue, a microthread and a task
        x = dict(iq=r.iq("x"), oq=r.oq("x"), ut=r.ut("x"), done=r.task("x"))
        out["cache"].update(tap=x, ch=x)
        self.t_work = r.task("work")
        r = PEResources()
        out["softmax"] = dict(s_rd=dict(reduce_resources(r, "s", out=False), ut2=r.ut("s2")), p_mc=multicast_resources(r, "p", recv=False), l_rd=reduce_resources(r, "l"),
                              ch=dict(iq=r.iq("x"), oq=r.oq("x"), ut=r.ut("x"), done=r.task("x")))
        r = PEResources()
        out["band"] = dict(iq_down=r.iq("down"), iq_ch=r.iq("ch"), iq_ch2=r.iq("ch2"), iq_ret=r.iq("ret"), iq_l=r.iq("l"), oq_up=r.oq("up"), oq_ch=r.oq("ch"),
                           **{f"ut_{k}": r.ut(k) for k in ("down", "ch", "ret", "l", "up")}, **{f"t_{k}": r.task(k) for k in ("down", "up", "seg", "fwd", "acc", "l")})
        return out

    # ---- CSL text ----
    def header(self) -> List[str]:
        """Constants of the block. Nothing depends on which layers the region holds or on its fill order."""
        f = factor_consts(D * self.ns)
        o = ["const FILL = .{ .NSEG = %d };" % NSEG,
             "const WT = .{ " + ", ".join(f".{k} = @as(f32, {v!r})" for k, v in f.items()) + f", .KB = @as(i16, {KB}), .poly = .{{ " + ", ".join(f".c{i + 1} = {c!r}" for i, c in enumerate(POLY)) + " } };",
             "const ROPE = .{ " + ", ".join(f".{k} = @as(f32, {v})" for k, v in rope_consts.CONSTS.items()) + " };",
             "const OFF = .{ .on = false, .c_in = 0, .c_out = 0 };"]
        for role, rs in self.res.items():
            o += [f"const {role}_res = {csl_struct(rs)};"] if role == "band" else [f"const pool_{role}_{k} = {csl_struct(d)};" for k, d in rs.items()]
        return o

    def _tile(self, g: int, p: int, k: int, r: int, csl: str) -> str:
        """Program text of the pool PE of page p (column of the group), page row k, row r of the page; {x}, {y}: its coordinates."""
        role = "softmax" if r == self.S_ROW else "cache"
        x = self.pool_cols(g)[0] + p
        c = self.slice_at(r)
        mc = lambda send: csl_struct(dict(is_reduce=False, n=self.p_n, send=send, recv=not send, c=self.pc, var_n=True))
        a = [("s_rd", csl_struct(dict(self.srd.positions[r].cfg, var_n=True))), ("p_mc", mc(role == "softmax"))]
        if role == "softmax":
            a.append(("l_rd", csl_struct(self.lrd[g].positions[p].cfg)))
            at_root, back = x == self.l_root[g], self.lc
            extra = f".MC = {self.mc}, .wt_par = WT"
        else:
            a += [("q_mc", csl_struct(dict(c=self.ch))), ("tap", csl_struct(dict(on=True, c_in=self.cv, c_out=self.ch)) if x == self.tap[g, c] else "OFF"), ("a_rd", csl_struct(self.ard[g, c].positions[p].cfg))]
            at_root, back = x == self.root[g, c], self.ret[c % 2]
            extra = f".NS = {self.ns}, .KVW = {self.kvw}, .KEEP = {self.keep}, .NLM = {NLM}, .PRE = {PRE!r}, .t_work = {self.t_work}"
        a.append(("ch", csl_struct(dict(on=True, c_in=self.tc[(k + 1) % 2], c_out=self.tc[k % 2] if k else back)) if at_root else "OFF"))
        args = ", ".join(f".{n} = {v}, .{n}_res = pool_{role}_{n}" for n, v in a)
        return (f"@set_tile_code({{x}}, {{y}}, \"{csl}/{role}.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), {self.mode}, .NH = {self.nh}, .fl_par = FILL, {extra}, {args} }});")

    def _band(self, c: int, u: int, csl: str) -> str:
        """Program text of band PE u (0 .. 2 nh - 1 queries, then k, v) of slice c of any group."""
        q = self.shape.qcols
        kind = 0 if u < q else u - q + 1
        last = self.nh - 1
        ch_in = self.chain[2 * (u & 1) + (u // 2 + 1 & 1)] if kind == 0 else self.chain_out(2 * last + 1) if kind == 1 else self.chain_out(q)
        cs = dict(down=self.down, up=self.up, ch_in=ch_in, ch_in2=self.chain_out(2 * last), ch_out=self.cv if kind == 2 else self.chain_out(u), ret=self.ret[c % 2], l=self.lc)
        return (f"@set_tile_code({{x}}, {{y}}, \"{csl}/band.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), {self.mode}, .NH = {self.nh}, .NLM = {NLM}, .OUT = {OUT!r}, "
                f".rope_c = ROPE, .kind = {kind}, .c = {csl_struct(cs)}, .res = band_res }});")

    def cells(self, csl: str, band_width: int = 0) -> Dict[Tuple[int, int], tiles.Tile]:
        """Every PE of the band row (columns 0 .. band_width - 1, the region's by default; the rest of the row is somebody else's) and of the pool."""
        idle = f"@set_tile_code({{x}}, {{y}}, \"{csl}/fence.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}) }});"
        conf = lambda rt: "@set_color_config({x}, {y}, @get_color(%d), %s);" % (rt[0], csl_route(self._at.route(rt[1])))
        memo: Dict[Tuple, Tuple[str, ...]] = {}

        def routes(x, y):
            key = tuple(sorted(self.routes.at.get((x, y), {}).items()))
            if key not in memo: memo[key] = tuple(conf(rt) for rt in key)
            return memo[key]
        out = {(x, 0): tiles.Tile(idle, routes(x, 0)) for x in range(band_width or self.W)}
        assert all(x < (band_width or self.W) for x, y in self.routes.at if y == 0)
        for g, c in self.slices:
            for u in range(self.shape.qcols + 2):
                x = self.band_x(g, c, u)
                out[x, 0] = tiles.Tile(self._band(c, u, csl), routes(x, 0))
        for k in range(self.R):
            for r in range(self.PR):
                y = self.y_of(k, r)
                for x in range(self.PW): out[x, y] = tiles.Tile(idle, routes(x, y))
                for g in range(self.groups):
                    for p in range(self.PG):
                        x = self.pool_cols(g)[0] + p
                        out[x, y] = tiles.Tile(self._tile(g, p, k, r, csl), routes(x, y))
        return out

    def body(self, csl_dir: str, at=HERE, y_band: int = 0, band_width: int = 0) -> List[str]:
        """Layout lines of band row and pool of the region placed at `at` (mirrored north-south if at.flip); y_band: the band row in the region's coordinates. The links' routes are the region's (gen/region.py)."""
        self._at = at
        cells = self.cells(csl_dir, band_width)
        self.classes = tiles.expand(cells)
        return tiles.emit(cells, at.x, lambda e: at.y(f"{y_band} + {e}") if y_band else at.y(e))

    EXPORTS = (("kv", "[*]f16"), ("ctl", "[*]u32"), ("conf", "[*]u16"), ("c32", "[*]f32"), ("dbg", "[*]f32"), ("stats", "[*]u32"), ("seen", "[*]f16"))

    def to_json(self):
        return dict(shape=asdict(self.shape), R=self.R, PG=self.PG, model=self.model, links=[self.down, self.up], PW=self.PW, looped=self.looped, kvw=self.kvw, keep=self.keep, mc=self.mc, stamps=self.stamps,
                    check=self.check, colors=self.reg.table(), segments=dict(acc=self.ard[0, 0].info.get("segment"), l=self.lrd[0].info.get("segment")))


def plan_from_json(d: dict) -> PoolPlan:
    return PoolPlan(Shape(**d["shape"]), d["R"], d["PG"], d["model"], tuple(d["links"]), d["PW"], d["looped"], d["kvw"], d["keep"], d["mc"], d["stamps"])


def test_layout(p: PoolPlan, csl_dir: str, flip=False) -> str:
    """y = 0: feeders, y = 1: band row, y = 2 ..: pool; flip: the same from the bottom up."""
    H = 1 + p.height
    at = Place(0, 0, H, flip)
    body = p.body(csl_dir, at, 1, p.PW)
    o = [f"// GENERATED by models/muse/gen/pool.py: {p.to_json()}", *p.header(),
         f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {p.PW}, .height = {H} }});", "layout {", f"  @set_rectangle({p.PW}, {H});", *body]
    q, kv = [], []
    for g, c in p.slices:
        for u in range(p.shape.qcols + 2): (q if u < p.shape.qcols else kv).append(p.band_x(g, c, u))
    rt = lambda c, y, rx, tx: f"@set_color_config(x, {at.y(y)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
    for xs, isq in ((q, "true"), (kv, "false")):
        for a, s, n in tiles.progressions(xs):
            o += [f"  for (@range(u16, {a}, {a + s * (n - 1) + 1}, {s})) |x| {{",
                  f"    @set_tile_code(x, {at.y(0)}, \"{csl_dir}/feeder.csl\", .{{ .memcpy_params = memcpy.get_params(x), .NLM = {NLM}, .Q = {isq}, .c = .{{ .down = {p.down}, .up = {p.up} }} }});",
                  "    " + rt(p.down, 0, "RAMP", "SOUTH") + " " + rt(p.down, 1, "NORTH", "RAMP")]
            if isq == "true": o.append("    " + rt(p.up, 1, "RAMP", "NORTH") + " " + rt(p.up, 0, "SOUTH", "RAMP"))
            o.append("  }")
    for a, s, n in tiles.progressions([x for x in range(p.PW) if x not in q + kv]):
        o.append(f"  for (@range(u16, {a}, {a + s * (n - 1) + 1}, {s})) |x| {{ @set_tile_code(x, {at.y(0)}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }}")
    for name, ty in p.EXPORTS + (("vin", "[*]u32"), ("vout", "[*]u32"), ("nl", "[*]u32")): o.append(f"  @export_name(\"{name}\", {ty}, true);")
    return "\n".join(o + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--nh", type=int, default=PROD.nh); a.add_argument("--ns", type=int, default=PROD.ns); a.add_argument("--spare", type=int, default=PROD.spare); a.add_argument("--groups", type=int, default=PROD.groups)
    a.add_argument("--R", type=int, required=True, help="page rows"); a.add_argument("--PG", type=int, default=377, help="pages per page row and group"); a.add_argument("--PW", type=int, default=0, help="columns of the block")
    a.add_argument("--kvw", type=int, default=KVW); a.add_argument("--keep", type=int, default=KEEP); a.add_argument("--mc", type=int, default=MC)
    a.add_argument("--model", default="SIM", choices=["SIM", "CS3"]); a.add_argument("--looped", action="store_true"); a.add_argument("--flip", action="store_true"); a.add_argument("--no-stamps", action="store_true", help="as in the closed loop: no time stamps in the PEs")
    a.add_argument("--channels", type=int, default=1)
    a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true")
    a = a.parse_args()
    s = Shape(W=a.groups * a.ns * (2 * a.nh + 2 + a.spare), nh=a.nh, ns=a.ns, spare=a.spare, groups=a.groups)
    p = PoolPlan(s, a.R, a.PG, a.model, None, a.PW, a.looped, a.kvw, a.keep, a.mc, not a.no_stamps)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(test_layout(p, os.path.relpath(ROOT / "models/muse/csl", d), a.flip))
    (d / "plan.json").write_text(json.dumps(dict(p.to_json(), flip=a.flip), indent=1) + "\n")
    H = 1 + p.height
    print(json.dumps(dict(out=a.out, width=p.PW, height=H, **p.check, **p.classes, layout_kb=(d / "layout.csl").stat().st_size // 1024)))
    if a.compile:
        assert 2 * a.channels <= H, "the simulator's host link dies with nearly as many channels as rows"
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={p.PW + 7},{H + 2}", "--fabric-offsets=4,1", "--memcpy", f"--channels={a.channels}", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
