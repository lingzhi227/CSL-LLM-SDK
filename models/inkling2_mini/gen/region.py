#!/usr/bin/env python3
"""Region generator (docs/design.md sections 2 to 7): cells, stream line, mid line, root PE; with attention blocks also what lies below them.

    python3 -m models.inkling2_mini.gen.region --W 36 --H 16 --blocks am --gates --out build/r1 [--compile]

W, H: cell columns and rows; production 288 x 144 (16 hidden values per row, 4 channels of every expert per column). --blocks: one letter per block, 'a' attention, 'm' experts. --ring R:S:WIN: with band and ring (gen/pool.py);
without it, stubs answer the mid PEs' attention steps.

Local coordinates: the rectangle (W + 1) x (H + 1): stream line x = XC, mid line y = YC, root PE (XC, YC), band y = H + 1. How a region lies on the wafer (turned, mirrored) is gen/wafer.py's business.
Colors are scoped: column lines (A reduce, B multicast) live on x != XC, row lines (A multicast, B reduce) on y != YC, so the lines of the stream line reuse column colors and those of the mid line row colors.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope,  # noqa: E402
                                       best_segment, column_multicast, column_reduce, csl_route, csl_struct, csl_value, multicast_resources,
                                       reduce_resources, row_multicast, row_reduce)
from framework.gen.emit import check_routes, runs                  # noqa: E402
from models.inkling2_mini.gen.place import HERE, Line as Placed                     # noqa: E402
from models.inkling2_mini.gen.pool import Pool                     # noqa: E402

X, CH = 16, 4                         # hidden values per row, channels per column and expert
NG = 16                               # router columns on each side of the stream line: 4 experts each
A_N, A_TREE = 64, 40                  # f32 of a column reduce, at most; length for which its tree is cut into segments
B_N, B_TREE = 96, 32                  # of a row reduce
A_WORDS, B_WORDS = 49, 16             # words per packet: row, column
PART = 30                             # sums of the stream PEs, at most
DIR = "models/inkling2_mini"
PASSES = 3                            # of the looped layers
FG = 64.0                             # scale of the gates' F and G as stored, real layers: the stream PEs' KF is its inverse
NO_LINKS = dict(recv=False, c_in=0, send=False, c_out=0, alt=False, c_alt=0)


@dataclass
class RegionPlan:
    W: int
    H: int
    blocks: str
    gates: bool = False               # a region of looped layers: later passes have message gates
    model: str = "SIM"                # cost model that picks the tree segments
    looped: bool = False              # part of the closed loop: visits follow the hand-offs, not launches
    experts: int = 128                # held by the cells (tests: fewer, ids are taken modulo it)
    fmt: int = 4                      # 4 NVFP4, 8 MXFP8
    kf: float = 1.0                   # scale of the gates' numbers (csl/stream.csl KF)
    ring: tuple = ()                  # lines of the ring, slots per page, window; empty: stubs
    full: tuple = ()                  # per attention block: whether it attends to everything
    old: tuple = ()                   # old pool of the full-attention block: lines, slots per page and pass, slots of a chunk, bits (gen/pool.py); empty: none

    def __post_init__(self):
        assert self.W % 4 == 0 and self.H % 2 == 0 and self.W >= 2 * NG and set(self.blocks) <= set("am") and len(self.blocks) <= 16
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
        seg = lambda n, k: best_segment(max(n, RW - 1 if k == "x" else RH - 1) if False else n, B_TREE if k == "x" else A_TREE, m)
        a_mc = row_multicast(R, reg, A_WORDS, "A.mcast", root=XC, model=m, scope=rows)
        a_rd = column_reduce(R, reg, A_N, seg(max(YC, RH - 1 - YC) + 1, "y"), "A.reduce", root=YC, model=m, root_owns=False, scope=cols)
        b_mc = column_multicast(R, reg, B_WORDS, "B.mcast", root=YC, model=m, scope=cols)
        b_rd = row_reduce(R, reg, B_N, seg(max(XC, RW - 1 - XC) + 1, "x"), "B.reduce", root=XC, model=m, root_owns=False, scope=rows)
        n_rd = column_reduce(R, reg, PART, best_segment(max(YC, RH - 1 - YC) + 1, 18, m), "sums.reduce", root=YC, model=m, root_owns=False, scope=strm)
        r_mc = column_multicast(R, reg, 26, "record.col", root=YC, model=m, scope=strm)
        q_mc = row_multicast(R, reg, 18, "record.row", root=XC, model=m, scope=mid)
        self.ga = reg.alloc("router.gather", 2, switchable=True, scope=mid)          # the router's scores from the west, from the east
        cx, cy = tuple(self.cell_x), tuple(self.cell_y)
        self.lines: Dict[str, Placed] = {p.name: p for p in (
            Placed("amc", a_mc, cy), Placed("ard", a_rd, cx), Placed("bmc", b_mc, cx), Placed("brd", b_rd, cy),
            Placed("nrd", n_rd, (XC,)), Placed("rmc", r_mc, (XC,)), Placed("qmc", q_mc, (YC,)))}
        self.links = None
        self.TH = RH
        if "a" in self.blocks:                # the links cross the cells south of the mid line
            below = Scope("below", tuple(Region(a, YC, b - a, RH + 1 - YC) for a, b in runs(cx)))
            self.links = reg.alloc("band.link", 2, scope=below)
            self.TH = RH + 1
        self.pool = None
        if self.ring and self.LA:
            self.pool = Pool(self.cell_x, RH, reg, self.links, self.full or (False,) * self.LA, PASSES if self.gates else 1, *self.ring, looped=self.looped, old=self.old, model=self.model)
            self.TH = RH + 1 + self.ring[0] + self.pool.L
        self.check = check_routes(list(self.lines.values()))
        self._check_mid()
        self.res = self._resources()

    # ---- what the blocks are ----
    @property
    def NB(self): return len(self.blocks)
    @property
    def LM(self): return self.blocks.count("m")
    @property
    def LA(self): return self.NB - self.LM
    @property
    def moe_mask(self): return sum(1 << b for b, k in enumerate(self.blocks) if k == "m")
    @property
    def D(self): return X * self.H

    def rank_count(self): return self.W // 4 if self.W < 256 else 64                     # numbers z of a gate (tests: fewer than 64)

    def role(self, j):
        """(gate, rank) of column j: gate 0 q, 1 k, 2 v, 3 experts; (4, 0) none"""
        r = self.rank_count()
        return (j // r, j % r) if j < 4 * r else (4, 0)

    def side(self, j):
        """(side, distance) of a router column from the stream line, side 0 = west; None for the others."""
        d = self.XC - j if j < self.XC else j - self.XC + 1
        return (int(j >= self.XC), d) if d <= NG else None

    def router_experts(self, j):
        """The 4 experts whose scores column j makes: the order in which the root PE receives them."""
        s, d = self.side(j)
        return 64 * s + 4 * (d - 1)

    def _check_mid(self):
        used: Dict[int, set] = {x: set() for x in range(self.RW)}
        for p in self.lines.values():
            for (x, y), c, _ in p.routes():
                if y == self.YC: used[x].add(c)
        for j, x in enumerate(self.cell_x):
            if self.side(j): assert self.ga[self.side(j)[0]] not in used[x]
            if self.links: assert not set(self.links) & used[x]
        assert not set(self.ga) & used[self.XC]

    def _resources(self) -> Dict[str, Dict[str, dict]]:
        out = {}
        r = PEResources()
        out["cell"] = dict(a_mc=multicast_resources(r, "amc", send=False), a_rd=reduce_resources(r, "ard"), b_mc=multicast_resources(r, "bmc", send=False), b_rd=reduce_resources(r, "brd"))
        self.t_more = r.task("more")
        r = PEResources()
        s = multicast_resources(r, "amc", recv=False)
        s["start"], s["ahead"] = r.task("start"), r.task("ahead")
        out["stream"] = dict(a_mc=s, b_rd=reduce_resources(r, "brd", out=False), n_rd=reduce_resources(r, "nrd"), r_mc=multicast_resources(r, "rmc", send=False))
        self.ho_res = dict(iq=r.iq("ho"), oq=r.oq("ho"), oq_alt=r.oq("ho.alt"), ut_in=r.ut("ho.in"), ut_out=r.ut("ho.out"), t_in=r.task("ho.in"), t_out=r.task("ho.out"))
        r = PEResources()
        out["mid"] = dict(a_rd=reduce_resources(r, "ard", out=False), b_mc=multicast_resources(r, "bmc", recv=False), q_mc=multicast_resources(r, "qmc", send=False))
        self.ga_res = dict(oq=r.oq("ga"), ut=r.ut("ga"), t_own=r.task("ga.own"))
        self.lk_res = dict(oq=r.oq("lk"), iq=r.iq("lk"), ut_up=r.ut("lk.up"), t_up=r.task("lk.up"), t_first=r.task("lk.first"), t_sums=r.task("lk.sums"))
        r = PEResources()
        out["root"] = dict(n_rd=reduce_resources(r, "nrd", out=False), r_mc=multicast_resources(r, "rmc", recv=False), q_mc=multicast_resources(r, "qmc", recv=False))
        self.gr_res = dict(iq_w=r.iq("ga.w"), iq_e=r.iq("ga.e"), ut_w=r.ut("ga.w"), ut_e=r.ut("ga.e"), t_w=r.task("ga.w"), t_e=r.task("ga.e"))
        self.t_step = r.task("step")
        # a visit's bundle arrives before its first sums and leaves after its last record: it shares the microthreads of the scores' receives
        self.hr_res = dict(iq=r.iq("ho"), oq=r.oq("ho"), oq_alt=r.oq("ho.alt"), ut_in=self.gr_res["ut_w"], ut_out=r.ut("ho.out"), t_in=r.task("ho.in"), t_out=r.task("ho.out"), start=r.task("start"))
        r = PEResources()
        self.st_res = dict(iq=r.iq("lk"), oq=r.oq("lk"), ut_in=r.ut("in"), ut_out=r.ut("out"), t_in=r.task("in"), t_out=r.task("out"))
        return out

    def to_json(self) -> dict:
        return dict(W=self.W, H=self.H, blocks=self.blocks, gates=self.gates, model=self.model, looped=self.looped, experts=self.experts, fmt=self.fmt, kf=self.kf, ring=self.ring, full=self.full, old=self.old, XC=self.XC, YC=self.YC, colors=self.reg.table(),
                    check=self.check, resources=self.res, segments={k: p.coll.info.get("segment") for k, p in self.lines.items()})

    # ---- layout text ----
    EXPORTS = (("w", "[*]u16"), ("bundle", "[*]u32"), ("c32", "[*]f32"), ("ctl", "[*]u32"), ("z", "[*]f32"), ("dbg", "[*]f32"), ("stats", "[*]u32"))

    def layout(self, csl_dir: str) -> str:
        """A program of this region alone, with stubs instead of the band."""
        return "\n".join([f"// GENERATED by {DIR}/gen/region.py: W {self.W} H {self.H} blocks {self.blocks}. Do not edit.", f"// {self.check}; colors {self.reg.table()}", "",
                          *self.header(), *self.frame(self.RW, self.TH), *self.body(csl_dir), *self.tail()]) + "\n"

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
        o += [f"const ga_res = {csl_struct(self.ga_res)};", f"const gr_res = {csl_struct(self.gr_res)};"]
        col = [None] * self.RW
        for j, x in enumerate(self.cell_x): col[x] = j
        arr = lambda n, ty, f: f"const {n} = [{self.RW}]{ty}{{ " + ", ".join(csl_value(f(x)) for x in range(self.RW)) + " };"
        sd = lambda x: self.side(col[x]) if col[x] is not None else None
        o += [arr("RT", "bool", lambda x: sd(x) is not None), arr("GA_LAST", "bool", lambda x: bool(sd(x)) and sd(x)[1] == NG), arr("GA_C", "u16", lambda x: self.ga[sd(x)[0]] if sd(x) else 0)]
        return o + ["const LOOP: bool = " + csl_value(self.looped) + ";"] + (self.pool.header() if self.pool else [])

    def body(self, csl_dir: str, at=HERE, ho=None) -> List[str]:
        """Tile code and routes of the region placed at `at`. ho: the colors of its hand-offs (csl/handoff.csl)."""
        return self.edge(csl_dir, at, ho) + self.cells(csl_dir, at) + self.band(csl_dir, at) + self.routes(at)

    def _tile(self, csl_dir, at, prog, role, args, extra, x="x", y="y"):
        kind = f".NB = {self.NB}, .MOE = {self.moe_mask}, .LM = {self.LM}, .GATES = {csl_value(self.gates)}, .LOOP = {csl_value(self.looped)}, "
        a = ", ".join(f".{k} = {v}, .{k}_res = {role}_{k}_res" for k, v in args.items())
        return f"      @set_tile_code({at.xy(x, y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.wx(x, y)}), {kind}{a}{extra} }});"

    def edge(self, csl_dir: str, at=HERE, ho=None) -> List[str]:
        """Stream line and root PE: what depends on the neighbours."""
        L, ho, tile = self.lines, NO_LINKS | (ho or {}), lambda *a, **k: self._tile(csl_dir, at, *a, **k)
        o = []
        for ya, yb in runs(self.cell_y):
            o += [f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{",
                  tile("stream", "stream", dict(a_mc="amc_send", b_rd=L["brd"].root_cfg(), n_rd=L["nrd"].cfg("y"), r_mc="rmc_recv"), f", .KF = {self.kf!r}, .ho = {csl_struct(ho)}, .ho_res = {csl_struct(self.ho_res)}", x=self.XC), "  }"]
        gr = csl_struct(dict(c_w=self.ga[0], c_e=self.ga[1]))
        o.append(tile("root", "root", dict(n_rd=L["nrd"].root_cfg(), r_mc="rmc_send", q_mc="qmc_send"),
                      f", .D = {self.D}, .EPS = 1.0e-6, .LS = {1.4426950408889634 / math.sqrt(self.D)!r}, .NG = {NG}, .ga = {gr}, .ga_res = gr_res, .t_step_id = {self.t_step}, .ho = {csl_struct(ho)}, .ho_res = {csl_struct(self.hr_res)}",
                      x=self.XC, y=self.YC))
        return o

    def cells(self, csl_dir: str, at=HERE) -> List[str]:
        """Cells and mid line: the same for all regions of a kind (`at` may be a place in a loop)."""
        L, tile = self.lines, lambda *a, **k: self._tile(csl_dir, at, *a, **k)
        o = []
        cell = tile("cell", "cell", dict(a_mc="amc_recv", a_rd=L["ard"].cfg("y"), b_mc="bmc_recv", b_rd=L["brd"].cfg("x")), f", .RT = RT[x], .EX = {self.experts}, .FMT = {self.fmt}, .t_more_id = {self.t_more}")
        for ya, yb in runs(self.cell_y):
            o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{")
            for xa, xb in runs(self.cell_x): o += [f"    for (@range(u16, {xa}, {xb}, 1)) |x| {{", cell, "    }"]
            o.append("  }")
        ga = ".ga = .{ .on = RT[x], .last = GA_LAST[x], .c = GA_C[x] }, .ga_res = ga_res"
        lk = f".lk = .{{ .on = true, .down = {self.links[0]}, .up = {self.links[1]} }}, .lk_res = {csl_struct(self.lk_res)}" if self.links else ".lk = .{ .on = false }, .lk_res = 0"
        for xa, xb in runs(self.cell_x):
            o += [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{", tile("mid", "mid", dict(a_rd=L["ard"].root_cfg(), b_mc="bmc_send", q_mc="qmc_recv"), f", {ga}, {lk}", y=self.YC), "  }"]
        return o

    def routes(self, at=HERE) -> List[str]: return self.cell_routes(at) + (self.pool.routes(at) if self.pool else [])
    def cell_routes(self, at=HERE) -> List[str]: return [p.route_loops(at=at) for p in self.lines.values()] + self._mid_routes(at) + (self._link_routes(at) if self.links else [])

    def band(self, csl_dir: str, at=HERE) -> List[str]:
        """What lies below the cells: band and ring, or stubs. Equal for all regions with the same layers' kinds."""
        if not self.links: return []
        if self.pool: return self.pool.tiles(csl_dir, at)
        yb, (down, up) = self.RH, self.links
        o = [f"  @set_tile_code({at.xy(self.XC, yb)}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({at.wx(self.XC, yb)}) }});"]
        for a, b in runs(self.cell_x):
            o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ @set_tile_code({at.xy('x', yb)}, \"{csl_dir}/stub.csl\", .{{ .memcpy_params = memcpy.get_params({at.wx('x', yb)}), .down = {down}, .up = {up}, .res = {csl_struct(self.st_res)} }}); }}")
        return o

    def _link_routes(self, at) -> List[str]:
        """The links from the mid PEs through the cells to the band (the band's own ends: gen/pool.py)"""
        yb, (down, up), o = self.RH, self.links, []
        hop = lambda c, rx, tx, y: f"@set_color_config({at.xy('x', y)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
        for a, b in runs(self.cell_x):
            o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{", "    " + hop(down, "RAMP", "SOUTH", self.YC) + " " + hop(up, "SOUTH", "RAMP", self.YC),
                  f"    for (@range(u16, {self.YC + 1}, {yb}, 1)) |y| {{ " + hop(down, "NORTH", "SOUTH", "y") + " " + hop(up, "SOUTH", "NORTH", "y") + " }"]
            if not self.pool: o.append("    " + hop(down, "NORTH", "RAMP", yb) + " " + hop(up, "RAMP", "NORTH", yb))
            o.append("  }")
        return o

    def _mid_routes(self, at) -> List[str]:
        o = ["  // the router's scores, to the stream line: the PEs' own first, then, after their control wavelet, the outer PEs' (csl/mid.csl)"]
        put = lambda x, c, rx, tx: f"@set_color_config({at.xy(x, self.YC)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
        for s, (step, rx, tx) in enumerate(((-1, "WEST", "EAST"), (1, "EAST", "WEST"))):
            c = self.ga[s]
            o.append("  " + put(self.XC, c, rx, "RAMP"))
            for d in range(1, NG + 1):
                more = f", .switches = .{{ .pos1 = .{{ .rx = {at.dir(rx)} }}, .pop_mode = .{{ .always_pop = true }} }}" if d < NG else ""
                o.append(f"  @set_color_config({at.xy(self.XC + step * d, self.YC)}, @get_color({c}), .{{ .routes = .{{ .rx = .{{RAMP}}, .tx = .{{{at.dir(tx)}}} }}{more} }});")
        return o


def plan_from_json(d: dict) -> RegionPlan:
    return RegionPlan(d["W"], d["H"], d["blocks"], d["gates"], d["model"], d["looped"], d["experts"], d["fmt"], d["kf"], tuple(d["ring"]), tuple(d["full"]), tuple(d.get("old", ())))


def compile_args(w: int, h: int, fabric: str = "", channels: int = 1) -> List[str]:
    # the simulator's host link dies after a few transfers when there are nearly as many channels as rows: a fault that looks like a kernel stall
    assert 2 * channels <= h, f"{channels} host channels need at least {2 * channels} rows"
    return ["--arch=wse3", f"--fabric-dims={fabric or f'{w + 7},{h + 2}'}", "--fabric-offsets=4,1", "--memcpy", f"--channels={channels}"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--W", type=int, required=True); p.add_argument("--H", type=int, required=True)
    p.add_argument("--blocks", default="m"); p.add_argument("--gates", action="store_true")
    p.add_argument("--ex", type=int, default=128, help="experts held (tests: a smaller power of two)")
    p.add_argument("--ring", default=""); p.add_argument("--full", default="", help="per attention block 0 or 1"); p.add_argument("--old", default="", help="lines:slots:chunk:bits of the old pool"); p.add_argument("--fmt", type=int, default=4); p.add_argument("--kf", type=float, default=1.0)
    p.add_argument("--model", default="SIM", choices=["SIM", "CS3"]); p.add_argument("--looped", action="store_true", help="as in the closed loop (size checks)")
    p.add_argument("--out", required=True, help="build directory, relative to the repository root")
    p.add_argument("--compile", action="store_true"); p.add_argument("--fabric", default=""); p.add_argument("--channels", type=int, default=0, help="0: as many as the simulator bears")
    a = p.parse_args()
    plan = RegionPlan(a.W, a.H, a.blocks, a.gates, a.model, a.looped, a.ex, a.fmt, a.kf, tuple(int(v) for v in a.ring.split(":")) if a.ring else (), tuple(c == "1" for c in a.full), tuple(int(v) for v in a.old.split(":")) if a.old else ())
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(plan.layout(os.path.relpath(ROOT / DIR / "csl", d)))
    (d / "plan.json").write_text(json.dumps(plan.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **plan.check, colors=len(plan.reg.used()))))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *compile_args(plan.RW, plan.TH, a.fabric, a.channels or min(8, plan.TH // 2)), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
