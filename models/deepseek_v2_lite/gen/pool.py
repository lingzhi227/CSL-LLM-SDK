#!/usr/bin/env python3
"""Attention band and KV pool of one region (docs/design.md section 6): geometry, colors, routes, PE parameters, and a test layout.

    python3 models/deepseek_v2_lite/gen/pool.py --W 32 --nl 2 --nr 1 --margin 2 --R 2 --NL 2 --segs 0:1:4:33:2,0:2:0:37:4 --out build/pool-t --compile

Coordinates here: pool column p = 0 .. PW - 1 (region column x + margin), row 0 = the band row, rows 1 + PR k + ρ the pool. The band row uses the region's columns only.
`--segs r0:r1:c0:c1:n,..`: the fill order (csl/fill.csl). The test layout puts a row of feeders (csl/feeder.csl) above the band row.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope, column_multicast,   # noqa: E402
                                       column_reduce, csl_route, csl_struct, multicast_resources, reduce_resources, row_multicast,
                                       row_reduce, verify)
from framework.gen.emit import HERE, RouteMap                          # noqa: E402
from framework.gen import tiles                                        # noqa: E402
from models.deepseek_v2_lite.gen import rope_consts                    # noqa: E402
from models.deepseek_v2_lite.gen.shape import D, GU, NH, PKT, PROD, QU, Shape   # noqa: E402

# A page's sums carry the factor 2^k', k' = k + bias of the head, between 0 and KTOP; k = the page's largest score (log2). KB is the bias before the host uploads one per layer and head
# (host/device.py, data/score_bias.json). A head needs its largest score over all pages between about 24 - bias (below, pages that still count lose their order) and KTOP - bias.
# Measured: -18 .. 54 in texts up to 8,000 tokens, 66 at 64,000, more at 130,000 (wafer-hw-003 overflowed there with one bias of 48 for all).
KB = 40
KTOP = 108                                                    # largest exponent of a page's factor: 1,508 pages of values up to 2^5 stay below 2^127
L_MAX = 2.0 ** 107                                            # a band PE counts sums of weights beyond this (stats[4]): every step in which a page reached KTOP
NA = NH * D
CM = 16                                                       # csl/chunks.csl
POLY = (0.6931217908859253, 0.240247443318367, 0.05591786280274391, 0.009570102207362652)      # 2^f = 1 + f (c1 + f (c2 + ..)), |f| <= 1/2 (gptoss20b, fitted)


class Fixed:
    """A color registry stand-in that hands out given colors, so that lines on disjoint PEs can share them."""
    def __init__(self, **by_suffix):
        self.by = by_suffix

    def alloc(self, name, count=1, switchable=False, scope=None):
        c = self.by[name.rsplit(".", 1)[-1]]
        assert len(c) >= count, name
        return tuple(c[:count])


class PoolPlan:
    def __init__(self, shape: Shape, R: int, NL: int, segs, model="SIM", links=None, W=352, margin=12):
        self.shape, self.R, self.NL, self.segs, self.model = shape, R, NL, [tuple(s) for s in segs], model
        self.W, self.margin = W, margin
        assert W % (2 * GU) == 0 and W // GU >= shape.groups, "not enough columns for the groups"
        self.XC, self.PW, self.PR = W // 2, W + 1 + 2 * margin, shape.PR
        assert all(0 <= a < b <= R and 0 <= c < d <= self.PW and n > 0 for a, b, c, d, n in self.segs)
        self.positions = sum((b - a) * (d - c) * n for a, b, c, d, n in self.segs)
        depth: Dict[Tuple[int, int], int] = {}
        for a, b, c, d, n in self.segs:
            for k in range(a, b):
                for p in range(c, d):
                    depth[k, p] = depth.get((k, p), 0) + n
        self.SF = max(depth.values())
        m = {"SIM": SIM, "CS3": CS3}[model]
        H = PKT
        # ---- colors ----
        band = Scope("band", (Region(0, -600, self.PW, 601),))          # the band row and everything the links cross above it
        pool = Scope("pool", (Region(0, 1, self.PW, self.PR * R),))
        reg = ColorRegistry()
        if links:                                                      # the region chose them: they cross its cells
            reg.hold("link", links, band)
        self.reg = reg
        self.cv = reg.alloc("trunk.down", 1)[0]
        self.ret = reg.alloc("acc.ret", 1)[0]
        self.lc = reg.alloc("l.ret", 1)[0]
        self.chain = reg.alloc("gather", 2, scope=band)
        self.down, self.up = links or reg.alloc("link", 2, scope=band)
        self.ch = reg.alloc("row.packet", 1, scope=pool)[0]
        self.sr = reg.alloc("scores", 2, scope=pool)
        self.pc = reg.alloc("weights", 1, scope=pool)[0]
        self.ar = reg.alloc("rows", 4, scope=pool)
        self.tc = reg.alloc("trunk.up", 2, scope=pool)
        # ---- lines ----
        s = shape
        page = Region(0, 0, 1, s.PR)
        self.s_n = NH * CM + NH + 1                                     # longest page reduce
        self.srd = column_reduce(page, Fixed(seg=self.sr), self.s_n, None, "s", root=s.S_ROW, model=m, root_owns=False)
        self.lat_rows = max(s.S_ROW, s.row(s.nl - 1)) + 1               # the weights go to rows 0 .. lat_rows - 1 (the rotary slices lie behind them)
        assert all(s.row(g) >= self.lat_rows for g in range(s.nl, s.slices)), "rotary slices must lie behind the latent ones"
        self.p_n = NH // 2 + NH * CM // 2 + 1
        self.pmc = column_multicast(Region(0, 0, 1, self.lat_rows), Fixed(p=(self.pc,)), self.p_n, "p", root=s.S_ROW, model=m)
        row = Region(0, 0, self.PW, 1)
        fixed = Fixed(seg=self.ar[:2], lead=self.ar[2:])
        self.ard = {g: row_reduce(row, fixed, NA, "auto", f"a{g}", root=self.root_col(g), model=m) for g in range(s.nl)}
        self.ard[s.ctl] = row_reduce(row, fixed, NH, "auto", "l", root=self.root_col(s.ctl), model=m)
        # A root takes its two arms one after the other, the low one first. The pages near the centre fill first, so the arm on the centre's side has the numbers everybody waits
        # for; the other arm's zeros are there long before. The empty arm must come first, or its length is added to the critical path (about 250 cycles).
        for c in self.ard.values():
            f = c.positions[c.root].cfg
            if c.root > self.PW // 2 and f["acc"] and f["fwd"]:
                f["c_acc"], f["c_fwd"] = f["c_fwd"], f["c_acc"]
        self.hmc = {g: row_multicast(row, Fixed(h=(self.ch,)), PKT if g < s.ctl else 1, "h", root=self.tap_col(g), model=m, loopback=True) for g in range(s.groups)}
        for c in (self.srd, self.pmc, *self.ard.values(), *self.hmc.values()):
            verify(c)
        self.res = self._resources()
        self.routes = self._routes()
        self._verify()

    # ---- geometry ----
    def col(self, g, u) -> int:
        """Pool column of mid / band PE u of group g."""
        j = GU * g + u
        return j + (j >= self.XC) + self.margin

    def tap_col(self, g): return self.col(g, 0)
    def root_col(self, g): return self.col(g, 3)

    @property
    def height(self): return 1 + self.PR * self.R                       # band row and pool rows

    def y_of(self, k, r): return 1 + self.PR * k + r

    def band_kind(self, g, u) -> int:
        k = self.shape.kind(g)
        if k == "lat": return 0 if u < QU else 2
        if k == "rot": return 1 if u < QU else 3
        return 4 if k == "ctl" and u == 0 else 5

    # ---- routes ----
    def _routes(self) -> RouteMap:
        m, R, s = RouteMap(), self.R, self.shape
        for g in range(s.groups):
            r = s.row(g)
            # trunk down, tapped in every page row; the row's multicast starts at the tap
            x = self.tap_col(g)
            m.add(x, 0, self.cv, Route("RAMP", ("SOUTH",)), "trunk down")
            end = self.y_of(R - 1, r)
            for y in range(1, end + 1):
                tap = (y - 1) % s.PR == r
                m.add(x, y, self.cv, Route("NORTH", (("RAMP",) if tap else ()) + (("SOUTH",) if y < end else ())), "trunk down")
            # trunk up: page row k's root column sends to page row k - 1's, page row 0's to the band
            if g in self.ard:
                x, back = self.root_col(g), self.lc if g == s.ctl else self.ret
                for k in range(R):
                    c = self.tc[k % 2] if k else back
                    y, stop = self.y_of(k, r), (self.y_of(k - 1, r) if k else 0)
                    m.add(x, y, c, Route("RAMP", ("NORTH",)), "trunk up")
                    for yy in range(y - 1, stop, -1):
                        m.add(x, yy, c, Route("SOUTH", ("NORTH",)), "trunk up")
                    if k:
                        m.add(x, stop, c, Route("SOUTH", ("RAMP",)), "trunk up")
            for k in range(R):
                y = self.y_of(k, r)
                for coll in (self.hmc[g], *([self.ard[g]] if g in self.ard else [])):
                    for p in range(self.PW):
                        for c, rt in coll.positions[p].routes.items():
                            m.add(p, y, c, rt, coll.name)
        for k in range(R):
            for p in range(self.PW):
                for coll in (self.srd, self.pmc):
                    for o, pos in enumerate(coll.positions):
                        for c, rt in pos.routes.items():
                            m.add(p, self.y_of(k, o), c, rt, coll.name)
        # band row: a to the 7 query PEs of its group, the gather chains (u = 7 -> 0), l to all latent query PEs
        for g in range(s.slices):
            x0, x7 = self.col(g, 0), self.col(g, 7)
            assert x7 == x0 + 7, "a group is split by the stream column"
            if g < s.nl:
                xr = self.root_col(g)
                for u in range(QU):
                    w, e = (("WEST",) if u else ()), (("EAST",) if u < QU - 1 else ())
                    x = x0 + u
                    m.add(x, 0, self.ret, Route("SOUTH", ("RAMP",) + w + e) if x == xr else Route("EAST", ("RAMP",) + w) if x < xr else Route("WEST", ("RAMP",) + e), "a.ret")
            for u in range(7, 0, -1):
                m.add(x0 + u, 0, self.chain[u % 2], Route("RAMP", ("WEST",)), "gather")
                m.add(x0 + u - 1, 0, self.chain[u % 2], Route("EAST", ("RAMP",)), "gather")
        xr = self.root_col(s.ctl)
        taps = {self.col(g, u) for g in range(s.nl) for u in range(QU)}
        lo, hi = min(taps), max(taps)
        for x in range(min(lo, xr), max(hi, xr) + 1):
            t = ("RAMP",) if x in taps else ()
            w, e = (("WEST",) if x > lo else ()), (("EAST",) if x < hi else ())
            m.add(x, 0, self.lc, Route("SOUTH", t + w + e) if x == xr else Route("EAST", t + w) if x < xr else Route("WEST", t + e), "l.ret")
        return m

    def _verify(self):
        m, s, R = self.routes, self.shape, self.R
        for g in range(s.groups):
            r = s.row(g)
            assert m.trace(self.tap_col(g), 0, self.cv) == sorted((self.tap_col(g), self.y_of(k, r)) for k in range(R)), f"trunk {g}"
            for k in range(R):
                got = m.trace(self.tap_col(g), self.y_of(k, r), self.ch)
                assert got == [(p, self.y_of(k, r)) for p in range(self.PW)], f"row packet {g}"
            if g in self.ard:
                x = self.root_col(g)
                for k in range(1, R):
                    assert m.trace(x, self.y_of(k, r), self.tc[k % 2]) == [(x, self.y_of(k - 1, r))]
                want = sorted((self.col(q, u), 0) for q in (range(s.nl) if g == s.ctl else [g]) for u in range(QU))
                assert m.trace(x, self.y_of(0, r), self.lc if g == s.ctl else self.ret) == want, f"return {g}"
        self.check = dict(pes=len(m.at), max_colors=m.max_colors(), colors=len(self.reg.used()))

    def _resources(self):
        out = {}
        r = PEResources()
        out["cache"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s", acc=False),
                            p_mc=multicast_resources(r, "p", send=False), a_rd=reduce_resources(r, "a"))
        # a tap and a root column are never the same PE: their two extra streams share an input queue, a microthread and a task
        x = dict(iq=r.iq("x"), oq=r.oq("x"), ut=r.ut("x"), done=r.task("x"))
        out["cache"].update(tap=x, ch=x)
        self.t_work = r.task("work")
        r = PEResources()
        out["softmax"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s", out=False), p_mc=multicast_resources(r, "p", recv=False),
                              l_rd=reduce_resources(r, "l"))
        x = dict(iq=r.iq("x"), oq=r.oq("x"), ut=r.ut("x"), done=r.task("x"))
        out["softmax"].update(tap=x, ch=x)
        r = PEResources()
        out["band"] = dict(iq_down=r.iq("down"), iq_ch=r.iq("ch"), iq_ret=r.iq("ret"), iq_l=r.iq("l"), oq_up=r.oq("up"),
                           oq_ch=r.oq("ch"), **{f"ut_{k}": r.ut(k) for k in ("down", "ch", "ret", "l", "up")},
                           **{f"t_{k}": r.task(k) for k in ("down", "up", "seg", "fwd", "acc", "l")})
        return out

    # ---- CSL text ----
    def header(self) -> List[str]:
        o = [f"const SF: u16 = {self.SF};"]                                  # (the number of layers differs between regions: a literal in every tile)
        n = len(self.segs)
        arr = lambda i: f"[{n}]u16{{ " + ", ".join(str(s[i]) for s in self.segs) + " }"
        o.append(f"const FILL = .{{ .NSEG = {n}, .seg_r0 = {arr(0)}, .seg_r1 = {arr(1)}, .seg_c0 = {arr(2)}, .seg_c1 = {arr(3)}, .seg_n = {arr(4)} }};")
        o.append("const POLY = .{ " + ", ".join(f".c{i + 1} = {c!r}" for i, c in enumerate(POLY)) + " };")
        o.append("const ROPE = .{ " + ", ".join(f".{k} = @as(f32, {v})" for k, v in rope_consts.CONSTS.items()) + " };")
        for role, rs in self.res.items():
            o += [f"const {role}_res = {csl_struct(rs)};"] if role == "band" else [f"const pool_{role}_{k} = {csl_struct(d)};" for k, d in rs.items()]
        return o

    def _tile(self, p: int, k: int, r: int, csl: str) -> str:
        """Program text of the pool PE in column p, page row k, row r of the page; {x}, {y}: its coordinates."""
        s = self.shape
        g = s.slice_at(r)
        role = "softmax" if r == s.S_ROW else "cache"
        lat = g < s.nl
        a = [("q_mc", csl_struct(dict(is_reduce=False, n=PKT if role == "cache" else 1, send=False, recv=True, c=self.ch)))]
        a.append(("tap", csl_struct(dict(on=p == self.tap_col(g), c_in=self.cv, c_out=self.ch)) if p == self.tap_col(g) else "OFF"))
        a.append(("s_rd", csl_struct(dict(self.srd.positions[r].cfg, var_n=True))))
        mc = lambda send: csl_struct(dict(is_reduce=False, n=self.p_n, send=send, recv=not send, c=self.pc, var_n=True))
        if role == "softmax":
            a.append(("p_mc", mc(True)))
            a.append(("l_rd", csl_struct(self.ard[g].positions[p].cfg)))
        else:
            a.append(("p_mc", mc(False) if lat else "0"))
            a.append(("a_rd", csl_struct(self.ard[g].positions[p].cfg) if lat else "0"))
        if g in self.ard and p == self.root_col(g):
            back = self.lc if g == s.ctl else self.ret
            a.append(("ch", csl_struct(dict(on=True, c_in=self.tc[(k + 1) % 2], c_out=self.tc[k % 2] if k else back))))
        else:
            a.append(("ch", "OFF"))
        args = ", ".join(f".{n} = {v}, .{n}_res = pool_{role}_{n}" for n, v in a)
        extra = (f".poly = POLY, .KB = {KB}, .KTOP = {KTOP}, .CN = {1.0 / (D * s.nl) if s.nl != PROD.nl else 1.0 / 512!r}, .EPS = 1.0e-6" if role == "softmax" else
                 f".LAT = {'true' if lat else 'false'}, .t_work = {self.t_work}")
        return (f"@set_tile_code({{x}}, {{y}}, \"{csl}/{role}.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .LOOP = LOOP, .NL = {self.NL}, .SF = SF, .fl_par = FILL, "
                f"{extra}, {args} }});")

    def _band(self, g: int, u: int, csl: str) -> str:
        kind = self.band_kind(g, u)
        up = (QU - 1 - u) * 16 + 9 if kind <= 1 else 0                  # words of the PEs farther up the chain: the queries' 16 each, the last one's 7 + 2
        out = self.cv if u == 0 else self.chain[u % 2]
        c = dict(down=self.down, up=self.up, ch_in=self.chain[(u + 1) % 2], ch_out=out, ret=self.ret, l=self.lc)
        role = dict(kind=kind, u=u if kind < 5 else 0, up=up)
        return (f"@set_tile_code({{x}}, {{y}}, \"{csl}/band.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}), .LOOP = LOOP, .NL = {self.NL}, .L_MAX = {L_MAX!r}, .rope_c = ROPE, "
                f".role = {csl_struct(role)}, .c = {csl_struct(c)}, .res = band_res }});")

    def cells(self, csl: str, idle: str) -> Dict[Tuple[int, int], tiles.Tile]:
        """Every PE of the band row and the pool, pool coordinates."""
        s = self.shape
        conf = lambda rt: "@set_color_config({x}, {y}, @get_color(%d), %s);" % (rt[0], csl_route(self._at.route(rt[1])))
        memo: Dict[Tuple, Tuple[str, ...]] = {}

        def routes(p, y):
            key = tuple(sorted(self.routes.at.get((p, y), {}).items()))
            if key not in memo:
                memo[key] = tuple(conf(rt) for rt in key)
            return memo[key]
        out = {}
        for p in range(self.PW):
            out[p, 0] = tiles.Tile(idle, routes(p, 0))
        for g in range(self.W // GU):
            for u in range(GU):
                out[self.col(g, u), 0] = tiles.Tile(self._band(g, u, csl), routes(self.col(g, u), 0))
        for k in range(self.R):
            for r in range(s.PR):
                for p in range(self.PW):
                    out[p, self.y_of(k, r)] = tiles.Tile(self._tile(p, k, r, csl), routes(p, self.y_of(k, r)))
        return out

    def body(self, csl_dir: str, at=HERE, y_band: int = 0, yc=None) -> List[str]:
        """Band row and pool of the region placed at `at` (region coordinates: x = p - margin, the band row is y_band), and the links' routes from the mid row
        yc down through the cells."""
        self._at = at
        idle = f"@set_tile_code({{x}}, {{y}}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({{x}}) }});"
        cells = self.cells(csl_dir, idle)
        self.classes = tiles.expand(cells)
        o = tiles.emit(cells, lambda e: at.x(f"{e} - {self.margin}") if self.margin else at.x(e), lambda e: at.y(f"{y_band} + {e}") if y_band else at.y(e))
        if yc is None:
            return o
        hop = lambda c, rx, tx, y: f"@set_color_config({at.x('x')}, {at.y(y)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
        for a, b in ((0, self.XC), (self.XC + 1, self.W + 1)):
            o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{",
                  "    " + hop(self.down, "RAMP", "SOUTH", yc), "    " + hop(self.up, "SOUTH", "RAMP", yc),
                  f"    for (@range(u16, {yc + 1}, {y_band}, 1)) |y| {{", "      " + hop(self.down, "NORTH", "SOUTH", "y"), "      " + hop(self.up, "SOUTH", "NORTH", "y"), "    }",
                  "    " + hop(self.down, "NORTH", "RAMP", y_band), "    " + hop(self.up, "RAMP", "NORTH", y_band), "  }"]
        return o

    def to_json(self):
        return dict(nl=self.shape.nl, nr=self.shape.nr, R=self.R, NL=self.NL, segs=self.segs, model=self.model, links=[self.down, self.up], W=self.W, margin=self.margin,
                    SF=self.SF, positions=self.positions, check=self.check, colors=self.reg.table(), segments={g: c.info.get("segment") for g, c in self.ard.items()})


def plan_from_json(d: dict) -> PoolPlan:
    return PoolPlan(Shape(d["nl"], d["nr"]), d["R"], d["NL"], d["segs"], d["model"], tuple(d["links"]), d["W"], d["margin"])


def test_layout(p: PoolPlan, csl_dir: str) -> str:
    """y = 0: feeders, y = 1: band row, y = 2 ..: pool."""
    H = 1 + p.height
    body = p.body(csl_dir, HERE, 0)
    # shift by hand: the block starts one row below the feeders, columns are pool columns
    from framework.gen.emit import Place
    at = Place(p.margin, 1, p.height, False)
    body = p.body(csl_dir, at, 0)
    o = [f"// GENERATED by models/deepseek_v2_lite/gen/pool.py: {p.to_json()}", "const LOOP: bool = false;", "const OFF = .{ .on = false, .c_in = 0, .c_out = 0 };", *p.header(),
         f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {p.PW}, .height = {H} }});", "layout {",
         f"  @set_rectangle({p.PW}, {H});", *body]
    used = sorted(p.col(g, u) for g in range(p.W // GU) for u in range(GU))
    runs = tiles.progressions(used)
    for a, s, n in runs:
        o += [f"  for (@range(u16, {a}, {a + s * (n - 1) + 1}, {s})) |x| {{",
              f"    @set_tile_code(x, 0, \"{csl_dir}/feeder.csl\", .{{ .memcpy_params = memcpy.get_params(x), .NL = {p.NL}, .c = .{{ .down = {p.down}, .up = {p.up} }} }});",
              f"    @set_color_config(x, 0, @get_color({p.down}), {csl_route(Route('RAMP', ('SOUTH',)))});",
              f"    @set_color_config(x, 1, @get_color({p.down}), {csl_route(Route('NORTH', ('RAMP',)))});",
              f"    @set_color_config(x, 1, @get_color({p.up}), {csl_route(Route('RAMP', ('NORTH',)))});",
              f"    @set_color_config(x, 0, @get_color({p.up}), {csl_route(Route('SOUTH', ('RAMP',)))});", "  }"]
    for a, s, n in tiles.progressions([x for x in range(p.PW) if x not in used]):
        o.append(f"  for (@range(u16, {a}, {a + s * (n - 1) + 1}, {s})) |x| {{ @set_tile_code(x, 0, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }}")
    for name, ty in (("kv", "[*]f16"), ("ctl", "[*]u32"), ("c32", "[*]f32"), ("dbg", "[*]f32"), ("stats", "[*]u32"), ("vin", "[*]u32"), ("vout", "[*]u32"), ("nkb", "[*]f32"), ("seen", "[*]f32")):
        o.append(f"  @export_name(\"{name}\", {ty}, true);")
    return "\n".join(o + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]) + "\n"


def parse_segs(s: str):
    return [tuple(int(v) for v in q.split(":")) for q in s.split(",")]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--W", type=int, default=32)
    a.add_argument("--nl", type=int, default=2)
    a.add_argument("--nr", type=int, default=1)
    a.add_argument("--margin", type=int, default=2)
    a.add_argument("--R", type=int, required=True)
    a.add_argument("--NL", type=int, default=2)
    a.add_argument("--segs", required=True)
    a.add_argument("--model", default="SIM", choices=["SIM", "CS3"])
    a.add_argument("--channels", type=int, default=1)
    a.add_argument("--out", required=True)
    a.add_argument("--compile", action="store_true")
    a = a.parse_args()
    p = PoolPlan(Shape(a.nl, a.nr), a.R, a.NL, parse_segs(a.segs), a.model, None, a.W, a.margin)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(test_layout(p, os.path.relpath(ROOT / "models/deepseek_v2_lite/csl", d)))
    (d / "plan.json").write_text(json.dumps(p.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, SF=p.SF, positions=p.positions, width=p.PW, height=1 + p.height, **p.check, **p.classes, layout_kb=(d / "layout.csl").stat().st_size // 1024)))
    if a.compile:
        cmd = ["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={p.PW + 7},{1 + p.height + 2}", "--fabric-offsets=4,1",
               "--memcpy", f"--channels={a.channels}", "-o", f"{a.out}/out"]
        sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
