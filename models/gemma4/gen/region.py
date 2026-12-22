#!/usr/bin/env python3
"""Region generator (docs/design.md sections 2 to 6): cells, stream column, mid row, router PE; with attention blocks also the band row and the KV pool below them.

    python3 models/gemma4/gen/region.py --W 32 --H 16 --blocks mm --out build/moe-32x16 [--compile]

W, H: cell columns and rows; production 176 x 176 (16 hidden values per row, 4 channels of every expert per column). --blocks: one letter per block, 'w' window attention,
'f' full attention, 'm' feed-forward (dense MLP and experts).

Rectangle (W + 1) x (H + 1): stream column x = XC, mid row y = YC, router PE at (XC, YC). Cells 2 i and 2 i + 1 of a row are neighbours.
Colors are scoped: column lines (A reduce, B multicast) live on x != XC, row lines (A multicast, B reduce) on y != YC, so the lines of the stream column reuse column colors and
those of the mid row reuse row colors.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Scope,  # noqa: E402
                                       best_segment, column_multicast, column_reduce, csl_struct, csl_value, multicast_resources,
                                       reduce_resources, row_multicast, row_reduce)
from framework.gen.collectives import Route, csl_route            # noqa: E402
from framework.gen.emit import HERE, Placed, check_routes, runs    # noqa: E402
from framework.gen.simulator import cslc_args                     # noqa: E402
from models.gemma4.gen.pool import FUSED, GF, GW, P_PROD, S_PROD, USED, WIN, Band, FPool, WPool      # noqa: E402

X, CH = 16, 4                         # hidden values per row, channels per column and expert
NG = 16                               # router columns on each side of the stream column: 4 experts each
A_N, B_N = 96, 32                     # f32 per reduce, at most: A sums (feed-forward 3 x 32, window layer 64, full layer 96), B totals
A_TREE = 48                           # length for which the column's tree is cut into segments
A_WORDS, B_WORDS = 16, 48             # words per packet: row, column
NORM_N = 5


@dataclass
class RegionPlan:
    W: int
    H: int
    blocks: str
    model: str = "SIM"                # cost model that picks the tree segments
    looped: bool = False              # part of the closed loop: passes follow the hand-offs, not launches
    experts: int = 128                # held by the cells (tests: fewer, ids are taken modulo it)
    win: tuple = (P_PROD, S_PROD, WIN)          # window pool: pages, slots per page, window (tests: smaller)
    full: tuple = ()                  # full-attention pool: pages, slots per page (with an 'f' block)

    def __post_init__(self):
        assert self.W % 4 == 0 and self.H % 2 == 0 and self.W >= 2 * NG and set(self.blocks) <= set("mwf") and len(self.blocks) <= 16
        self.XC, self.YC = self.W // 2, self.H // 2
        self.RW, self.RH = self.W + 1, self.H + 1
        self.cell_x = [x for x in range(self.RW) if x != self.XC]      # cell column j -> x
        self.cell_y = [y for y in range(self.RH) if y != self.YC]
        m = {"SIM": SIM, "CS3": CS3}[self.model]
        R = Region(0, 0, self.RW, self.RH)
        XC, YC, RW, RH = self.XC, self.YC, self.RW, self.RH
        cols = Scope("cellcols", (Region(0, 0, XC, RH), Region(XC + 1, 0, RW - XC - 1, RH)))
        rows = Scope("cellrows", (Region(0, 0, RW, YC), Region(0, YC + 1, RW, RH - YC - 1)))
        strm = Scope("stream", (Region(XC, 0, 1, RH),))
        mid = Scope("mid", (Region(0, YC, RW, 1),))
        reg = self.reg = ColorRegistry()
        a_mc = row_multicast(R, reg, A_WORDS, "A.mcast", root=XC, model=m, scope=rows)
        arm = max(YC, RH - 1 - YC) + 1
        a_rd = column_reduce(R, reg, A_N, best_segment(arm, A_TREE, m), "A.reduce", root=YC, model=m, root_owns=False, scope=cols)
        b_mc = column_multicast(R, reg, B_WORDS, "B.mcast", root=YC, model=m, scope=cols)
        b_rd = row_reduce(R, reg, B_N, "auto", "B.reduce", root=XC, model=m, root_owns=False, scope=rows)
        n_rd = column_reduce(R, reg, NORM_N, "auto", "norm.reduce", root=YC, model=m, root_owns=False, scope=strm)
        r_mc = column_multicast(R, reg, 2, "record.col", root=YC, model=m, scope=strm)
        q_mc = row_multicast(R, reg, 8, "record.row", root=XC, model=m, scope=mid)
        self.tg = reg.alloc("tag", 1, scope=strm)[0]                   # from the stream PE above the router PE
        self.ex = reg.alloc("swap", 2, scope=mid)                      # [PE 2 i to the east, PE 2 i + 1 to the west]
        self.ga = reg.alloc("router.gather", 2, switchable=True, scope=mid)          # the router's logits from the west, from the east
        cx, cy = tuple(self.cell_x), tuple(self.cell_y)
        self.lines: Dict[str, Placed] = {p.name: p for p in (
            Placed("amc", a_mc, cy), Placed("ard", a_rd, cx), Placed("bmc", b_mc, cx), Placed("brd", b_rd, cy),
            Placed("nrd", n_rd, (XC,)), Placed("rmc", r_mc, (XC,)), Placed("qmc", q_mc, (YC,)))}
        self.wpool = self.fpool = self.band = None
        self.kinds = "".join(b for b in self.blocks if b in "wf")
        assert self.kinds.count("f") <= 1 and bool(self.full) == ("f" in self.kinds), "a region has at most one full-attention layer"
        self.TH = RH
        if self.kinds:                        # the links cross the cells south of the mid row
            below = Scope("below", tuple(Region(a, YC, b - a, RH + 1 - YC) for a, b in runs(cx)))
            self.links = reg.alloc("pool.link", 2, scope=below)
            heads = lambda gw: tuple(self.cell_x[gw * g] for g in range(self.W // gw))          # x of the KV heads' first columns
            for gw in (GW, GF) if self.full else (GW,):
                assert all(self.cell_x[gw * g + gw - 1] == x + gw - 1 for g, x in enumerate(heads(gw))), "a KV head is split by the stream column"
            if "w" in self.kinds:
                self.wpool = WPool(self.kinds.count("w"), *self.win, model=self.model, reg=reg, gx=heads(GW), y0=RH, RW=RW)
            rows_w = self.win[0] if self.wpool else 0
            if self.full:
                self.fpool = FPool(*self.full, model=self.model, reg=reg, gx=heads(GF), y0=RH, RW=RW, skip=rows_w)
            self.band = Band(self.kinds, self.cell_x, RH, self.links, self.wpool, self.fpool)
            self.TH = RH + 1 + rows_w + (self.full[0] if self.full else 0)
        self.pool = self.wpool                                                                  # (tests that know the window pool only)
        self.cut = None                   # (condition on the layout's x and y: the PEs are another part's, though they lie in the full pool's rectangle)
        self.check = check_routes(list(self.lines.values()))
        self._check_mid()
        self._check_below()
        self.res = self._resources()

    # ---- masks ----
    @property
    def NB(self): return len(self.blocks)
    @property
    def LM(self): return self.blocks.count("m")
    @property
    def moe_mask(self): return sum(1 << b for b, k in enumerate(self.blocks) if k == "m")

    def side(self, j):
        """(side, distance) of a router column from the stream column, side 0 = west; None for the others."""
        d = self.XC - j if j < self.XC else j - self.XC + 1
        return (int(j >= self.XC), d) if d <= NG else None

    def router_experts(self, j):
        """The 4 experts whose logits column j makes: the order in which the router PE receives them (csl/router.csl)."""
        s, d = self.side(j)
        return 64 * s + 4 * (d - 1)

    def _check_mid(self):
        """The swap's and the gather's colors against the other lines on the mid row."""
        used: Dict[int, set] = {x: set() for x in range(self.RW)}
        for p in self.lines.values():
            for (x, y), c, _ in p.routes():
                if y == self.YC: used[x].add(c)
        for j, x in enumerate(self.cell_x):
            extra = set(self.ex)
            if self.side(j): extra.add(self.ga[self.side(j)[0]])
            assert len(extra) == (3 if self.side(j) else 2) and not extra & used[x], (x, extra, used[x])
        assert not set(self.ga) & used[self.XC] and self.tg not in used[self.XC]

    def _check_below(self):
        """Every color once per PE below the region: the pools' lines, the returns and the links together."""
        used: Dict[tuple, set] = {}

        def take(xy, c):
            assert c not in used.setdefault(xy, set()), (xy, c)
            used[xy].add(c)
        for pool in (self.wpool, self.fpool):
            if not pool: continue
            for p in pool.lines.values():
                for xy, c, _ in p.routes(): take(xy, c)
            for x in self.cell_x:
                if pool.band_role(x)[0]:
                    for y in range(self.RH, pool.yf + 1 if pool is self.fpool else self.RH + 2): take((x, y), pool.ret)
        if self.band:
            for x in self.cell_x:
                for c in self.links: take((x, self.RH), c)
        self.below_colors = max((len(v) for v in used.values()), default=0)

    def _resources(self) -> Dict[str, Dict[str, dict]]:
        out = {}
        r = PEResources()
        out["cell"] = dict(a_mc=multicast_resources(r, "amc", send=False), a_rd=reduce_resources(r, "ard"),
                           b_mc=multicast_resources(r, "bmc", send=False), b_rd=reduce_resources(r, "brd"))
        self.t_more = r.task("more")
        r = PEResources()
        s = multicast_resources(r, "amc", recv=False)
        s["start"] = r.task("start")
        out["stream"] = dict(a_mc=s, b_rd=reduce_resources(r, "brd", out=False), n_rd=reduce_resources(r, "nrd"), r_mc=multicast_resources(r, "rmc", send=False))
        self.ho_res = dict(iq=r.iq("ho"), oq=r.oq("ho"), ut_in=r.ut("ho.in"), ut_out=r.ut("ho.out"), t_in=r.task("ho.in"), t_out=r.task("ho.out"))
        self.tgs_res = dict(oq=r.oq("tg"))
        r = PEResources()
        out["mid"] = dict(a_rd=reduce_resources(r, "ard", out=False), b_mc=multicast_resources(r, "bmc", recv=False), q_mc=multicast_resources(r, "qmc", send=False))
        self.ex_res = dict(iq=r.iq("ex"), oq=r.oq("ex"), ut_in=r.ut("ex.in"), ut_out=r.ut("ex.out"), t_in=r.task("ex.in"), t_out=r.task("ex.out"))
        self.ga_res = dict(oq=r.oq("ga"), ut=r.ut("ga"), t_own=r.task("ga.own"))
        # the link is used in attention blocks only, the swap in feed-forward blocks only: they share a microthread
        self.lk_res = dict(oq=r.oq("lk"), iq=r.iq("lk"), ut_up=self.ex_res["ut_in"], t_up=r.task("lk.up"), t_first=r.task("lk.first"), t_sums=r.task("lk.sums"))
        r = PEResources()
        out["router"] = dict(n_rd=reduce_resources(r, "nrd", out=False), r_mc=multicast_resources(r, "rmc", recv=False), q_mc=multicast_resources(r, "qmc", recv=False))
        self.gr_res = dict(iq_w=r.iq("ga.w"), iq_e=r.iq("ga.e"), ut_w=r.ut("ga.w"), ut_e=r.ut("ga.e"), t_w=r.task("ga.w"), t_e=r.task("ga.e"))
        self.tg_res = dict(iq=r.iq("tg"), ut=r.ut("tg"), t=r.task("tg"))
        self.t_step = r.task("step")
        return out

    def to_json(self) -> dict:
        return dict(W=self.W, H=self.H, blocks=self.blocks, model=self.model, looped=self.looped, experts=self.experts, win=self.win, full=self.full, XC=self.XC, YC=self.YC, colors=self.reg.table(), check=self.check,
                    resources=self.res, segments={k: p.coll.info.get("segment") for k, p in self.lines.items()})

    # ---- layout text ----
    EXPORTS = (("w", "[*]u16"), ("h", "[*]f32"), ("c32", "[*]f32"), ("tab", "[*]u32"), ("ctl", "[*]u32"), ("z", "[*]f32"), ("dbg", "[*]f32"), ("stats", "[*]u32"))

    def layout(self, csl_dir: str) -> str:
        """A program of this region alone."""
        return "\n".join([f"// GENERATED by models/gemma4/gen/region.py: W {self.W} H {self.H} blocks {self.blocks}. Do not edit.",
                          f"// {self.check}; colors {self.reg.table()}", "", *self.header(), *self.frame(self.RW, self.TH), *self.body(csl_dir), *self.tail()]) + "\n"

    @staticmethod
    def frame(w: int, h: int) -> List[str]:
        return ["", f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {w}, .height = {h} }});", "", "layout {", f"  @set_rectangle({w}, {h});"]

    @classmethod
    def tail(cls, names=None) -> List[str]:
        return [f"  @export_name(\"{n}\", {t}, true);" for n, t in names or cls.EXPORTS] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]

    def header(self) -> List[str]:
        """Constants that do not depend on which layers the region holds (shared by the regions of a wafer). Arrays over x."""
        o = [p.cfg_arrays() for p in self.lines.values()]
        o += [f"const {role}_{k}_res = {csl_struct(d)};" for role, rs in self.res.items() for k, d in rs.items()]
        o += [f"const ex_res = {csl_struct(self.ex_res)};", f"const ga_res = {csl_struct(self.ga_res)};", f"const gr_res = {csl_struct(self.gr_res)};"]
        col = [None] * self.RW
        for j, x in enumerate(self.cell_x): col[x] = j
        arr = lambda n, ty, f: f"const {n} = [{self.RW}]{ty}{{ " + ", ".join(csl_value(f(x)) for x in range(self.RW)) + " };"
        sd = lambda x: self.side(col[x]) if col[x] is not None else None
        o += [arr("RT", "bool", lambda x: sd(x) is not None),
              arr("EX_IN", "u16", lambda x: 0 if col[x] is None else self.ex[1 - col[x] % 2]), arr("EX_OUT", "u16", lambda x: 0 if col[x] is None else self.ex[col[x] % 2]),
              arr("GA_LAST", "bool", lambda x: bool(sd(x)) and sd(x)[1] == NG), arr("GA_C", "u16", lambda x: self.ga[sd(x)[0]] if sd(x) else 0)]
        return o + ["const LOOP: bool = " + csl_value(self.looped) + ";"] + [l for q in (self.wpool, self.fpool, self.band) if q for l in q.header()]

    def body(self, csl_dir: str, at=HERE) -> List[str]:
        """Tile code and routes of the region placed at `at` (a program of this region alone)."""
        return self.tiles(csl_dir, at, "stream") + self.tiles(csl_dir, at, "rest")

    def tiles(self, csl_dir: str, at, part: str, ho=None, head=False) -> List[str]:
        """part "stream": the stream PEs' programs. ho: their hand-offs, dict(recv, c_in, send, c_out), a color may be an expression in the local y; head: h goes to the vocabulary head.
        part "rest": all other programs, and all routes (a PE's program comes before its routes)."""
        L = self.lines
        ho = ho or dict(recv=False, c_in=0, send=False, c_out=0)
        fm = sum(1 << b for b, k in enumerate(self.blocks) if k == "f")
        kind = f".NB = {self.NB}, .MOE = {self.moe_mask}, .LM = {self.LM}, .LOOP = {csl_value(self.looped)}, "

        def tile(prog, role, args, extra, x="x", y="y"):
            a = ", ".join(f".{k} = {v}, .{k}_res = {role}_{k}_res" for k, v in args.items())
            return (f"      @set_tile_code({at.x(x)}, {at.y(y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}), {kind}{a}{extra} }});")
        o = []
        cell = tile("cell", "cell", dict(a_mc="amc_recv", a_rd=L["ard"].cfg("y"), b_mc="bmc_recv", b_rd=L["brd"].cfg("x")), f", .FULL = {fm}, .RT = RT[x], .EX = {self.experts}, .t_more_id = {self.t_more}")
        stream = tile("stream", "stream", dict(a_mc="amc_send", b_rd=L["brd"].root_cfg(), n_rd=L["nrd"].cfg("y"), r_mc="rmc_recv"),
                      f", .HEAD = {csl_value(head)}, .ho = {csl_struct(ho)}, .ho_res = {csl_struct(self.ho_res)}, .TAG = y == {self.YC - 1}, .tg = .{{ .c = {self.tg} }}, .tg_res = {csl_struct(self.tgs_res)}", x=self.XC)
        for ya, yb in runs(self.cell_y):
            o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{")
            if part == "stream": o += [stream, "  }"]; continue
            for xa, xb in runs(self.cell_x):
                o += [f"    for (@range(u16, {xa}, {xb}, 1)) |x| {{", cell, "    }"]
            o.append("  }")
        if part == "stream": return o
        ga = ".ga = .{ .on = RT[x], .last = GA_LAST[x], .c = GA_C[x] }, .ga_res = ga_res"
        lk = f".lk = .{{ .on = true, .down = {self.links[0]}, .up = {self.links[1]} }}, .lk_res = {csl_struct(self.lk_res)}" if self.band else ".lk = .{ .on = false }, .lk_res = 0"
        for xa, xb in runs(self.cell_x):
            o += [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{",
                  tile("mid", "mid", dict(a_rd=L["ard"].root_cfg(), b_mc="bmc_send", q_mc="qmc_recv"),
                       f", .FULL = {fm}, .ex = .{{ .c_in = EX_IN[x], .c_out = EX_OUT[x] }}, .ex_res = ex_res, {ga}, {lk}", y=self.YC), "  }"]
        gr = csl_struct(dict(c_w=self.ga[0], c_e=self.ga[1]))
        o.append(tile("router", "router", dict(n_rd=L["nrd"].root_cfg(), r_mc="rmc_send", q_mc="qmc_send"),
                      f", .D = {X * self.H}, .EPS = 1.0e-6, .NG = {NG}, .ga = {gr}, .ga_res = gr_res, .t_step_id = {self.t_step}, .tg = .{{ .c = {self.tg} }}, .tg_res = {csl_struct(self.tg_res)}",
                      x=self.XC, y=self.YC))
        o += [p.route_loops(at=at) for p in L.values()]
        return o + self._mid_routes(at) + (self._pool_body(csl_dir, at) if self.band else [])

    def _pool_body(self, csl_dir: str, at) -> List[str]:
        """Band row and pools, PEs without a role there, and the links through the cells."""
        yb = self.RH
        o = self.band.body(csl_dir, at)
        idle = lambda y: f"@set_tile_code({at.x('x')}, {at.y(y)}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({at.x('x')}) }});"
        o.append(f"  for (@range(u16, {self.XC}, {self.XC + 1}, 1)) |x| {{ {idle(yb)} }}")
        for pool, ya, n, width in ((self.wpool, yb + 1, self.win[0], USED), (self.fpool, self.fpool.yf if self.fpool else 0, self.full[0] if self.full else 0, FUSED)):
            if not pool: continue
            o += pool.body(csl_dir, at)
            used = {x + u for x in pool.gx for u in range(width)}
            free = f"if (!({self.cut(at.x('x'), at.y('y'))})) {{ {idle('y')} }}" if pool is self.fpool and self.cut else idle("y")
            for a, b in runs([x for x in range(self.RW) if x not in used]):
                o.append(f"  for (@range(u16, {ya}, {ya + n}, 1)) |y| {{ for (@range(u16, {a}, {b}, 1)) |x| {{ {free} }} }}")
        down, up = self.links
        hop = lambda c, rx, tx, y: f"@set_color_config({at.x('x')}, {at.y(y)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
        for a, b in runs(self.cell_x):
            o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{", "    " + hop(down, "RAMP", "SOUTH", self.YC) + " " + hop(up, "SOUTH", "RAMP", self.YC),
                  f"    for (@range(u16, {self.YC + 1}, {yb}, 1)) |y| {{ " + hop(down, "NORTH", "SOUTH", "y") + " " + hop(up, "SOUTH", "NORTH", "y") + " }",
                  "    " + hop(down, "NORTH", "RAMP", yb) + " " + hop(up, "RAMP", "NORTH", yb), "  }"]
        return o

    def taps(self):
        """The trains of keys and values that leave the last page rows for the drafter's array (csl/tap.csl): per pool (its last row, x of the senders, west to east)"""
        return [(q.lines[k].coll.region.y0 + q.P - 1, [x + u for x in q.gx for u in range(n)]) for q, k, n in ((self.wpool, "wa", USED), (self.fpool, "fa", FUSED))]

    def _mid_routes(self, at) -> List[str]:
        """The swap of neighbours and the gather chain."""
        put = lambda x, c, rx, tx: f"@set_color_config({at.x(x)}, {at.y(self.YC)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
        o = ["  // swap of neighbouring mid PEs"]
        for a, b in runs(self.cell_x):
            o += [f"  for (@range(u16, {a}, {b}, 2)) |x| {{ " + " ".join((put("x", self.ex[0], "RAMP", "EAST"), put("x + 1", self.ex[0], "WEST", "RAMP"),
                                                                          put("x + 1", self.ex[1], "RAMP", "WEST"), put("x", self.ex[1], "EAST", "RAMP"))) + " }"]
        one = lambda y, rx, tx: f"@set_color_config({at.x(self.XC)}, {at.y(y)}, @get_color({self.tg}), {csl_route(at.route(Route(rx, (tx,))))});"
        o += ["  // the tag", "  " + one(self.YC - 1, "RAMP", "SOUTH") + " " + one(self.YC, "NORTH", "RAMP")]
        o.append("  // the router's logits, to the stream column: the PEs' own first, then, after their control wavelet, the outer PEs' (csl/mid.csl)")
        for s, (step, rx, tx) in enumerate(((-1, "WEST", "EAST"), (1, "EAST", "WEST"))):
            c = self.ga[s]
            o.append("  " + put(self.XC, c, rx, "RAMP"))
            for d in range(1, NG + 1):
                more = f", .switches = .{{ .pos1 = .{{ .rx = {rx} }}, .pop_mode = .{{ .always_pop = true }} }}" if d < NG else ""
                o.append(f"  @set_color_config({at.x(self.XC + step * d)}, {at.y(self.YC)}, @get_color({c}), .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{{tx}}} }}{more} }});")
        return o


def plan_from_json(d: dict) -> RegionPlan:
    return RegionPlan(d["W"], d["H"], d["blocks"], d["model"], d["looped"], d["experts"], tuple(d["win"]), tuple(d["full"]))


def compile_args(plan: RegionPlan, fabric: str = "", channels: int = 1) -> List[str]:
    return cslc_args(plan.RW, plan.TH, channels, fabric)          # refuses host channels that the simulator cannot take


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--W", type=int, required=True)
    p.add_argument("--H", type=int, required=True)
    p.add_argument("--blocks", default="m")
    p.add_argument("--ex", type=int, default=128, help="experts held (tests: a smaller power of two)")
    p.add_argument("--win", default=f"{P_PROD}:{S_PROD}:{WIN}", help="window pool, pages:slots:window")
    p.add_argument("--full", default="", help="full-attention pool, pages:slots")
    p.add_argument("--model", default="SIM", choices=["SIM", "CS3"]); p.add_argument("--looped", action="store_true", help="as in the closed loop (size checks)")
    p.add_argument("--out", required=True, help="build directory, relative to the repository root")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--fabric", default="", help="fabric dims (default: just large enough)")
    p.add_argument("--channels", type=int, default=1)
    a = p.parse_args()
    plan = RegionPlan(a.W, a.H, a.blocks, a.model, looped=a.looped, experts=a.ex, win=tuple(int(v) for v in a.win.split(':')), full=tuple(int(v) for v in a.full.split(':')) if a.full else ())
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(plan.layout(os.path.relpath(ROOT / "models/gemma4/csl", d)))
    (d / "plan.json").write_text(json.dumps(plan.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **plan.check, colors=len(plan.reg.used()), cell_weight_words=plan.LM * 64 * (3 + plan.experts) + plan.kinds.count('w') * 512 + plan.kinds.count('f') * 864)))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *compile_args(plan, a.fabric, a.channels), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
