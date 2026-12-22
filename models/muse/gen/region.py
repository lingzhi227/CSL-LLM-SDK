#!/usr/bin/env python3
"""Region generator (docs/design.md sections 3 to 6): cells, stream column, mid row, norm PE. The band row and the KV pool below them come from gen/pool.py.

    python3 models/muse/gen/region.py --H 8 --nh 2 --ns 2 --spare 1 --nl 1 --nw 4000 --out build/r-28x8 [--compile]         (a small region; production: no shape arguments)

Rectangle (W + 1) x (H + 1): stream column x = XC, mid row y = YC, norm PE at (XC, YC). Blocks alternate, attention first: 2 nl per pass.
Colors are scoped: column lines (A reduce, B multicast) live on x != XC, row lines (A multicast, B reduce) on y != YC, so the lines of the stream column reuse column colors and
those of the mid row reuse row colors.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope,  # noqa: E402
                                       best_segment, column_multicast, column_reduce, csl_route, csl_struct, csl_value, multicast_resources,
                                       reduce_resources, row_multicast, row_reduce)
from framework.gen.emit import HERE, Placed, check_routes, runs    # noqa: E402
from models.muse.gen.shape import PROD, X, Shape                   # noqa: E402

A_N, B_N = 64, 32                     # f32 per reduce, at most: A sums (MLP 64, attention 16), B totals
WORDS = 16                            # words per packet, row and column
NORM_N = 1
ROLES = {None: 0, "q": 1, "k": 2, "v": 2}


@dataclass
class RegionPlan:
    nl: int                           # layers
    nw: int                           # words of a cell's weights (the largest cell)
    shape: Shape = field(default_factory=lambda: PROD)
    model: str = "SIM"                # cost model that picks the tree segments
    looped: bool = False              # part of the closed loop: passes follow the hand-offs, not launches
    link: bool = False                # the mid PEs are linked to a band row (else the attention output is zero)
    head: int = 0                     # tokens per column of the vocabulary head (last region)
    result: bool = False              # the results leave the region (else the host reads them)
    sum16: bool = False               # f16 sums inside the cells' tiles
    lane: int = -1                    # color of the lanes to the drafter (gen/wafer.py), -1: none

    def __post_init__(self):
        s = self.shape
        self.W, self.H, self.XC, self.YC = s.W, s.H, s.XC, s.YC
        self.RW, self.RH = self.W + 1, self.H + 1
        self.NB = 2 * self.nl
        self.cell_x = [s.xj(j) for j in range(self.W)]                 # cell column j -> x
        self.cell_y = [s.yi(i) for i in range(self.H)]
        m = {"SIM": SIM, "CS3": CS3}[self.model]
        R = Region(0, 0, self.RW, self.RH)
        XC, YC, RW, RH = self.XC, self.YC, self.RW, self.RH
        cols = Scope("cellcols", (Region(0, 0, XC, RH), Region(XC + 1, 0, RW - XC - 1, RH)))
        rows = Scope("cellrows", (Region(0, 0, RW, YC), Region(0, YC + 1, RW, RH - YC - 1)))
        strm = Scope("stream", (Region(XC, 0, 1, RH),))
        mid = Scope("mid", (Region(0, YC, RW, 1),))
        reg = self.reg = ColorRegistry()
        arm = max(YC, RH - 1 - YC) + 1
        a_mc = row_multicast(R, reg, WORDS, "A.mcast", root=XC, model=m, scope=rows)
        a_rd = column_reduce(R, reg, A_N, best_segment(arm, A_N, m), "A.reduce", root=YC, model=m, root_owns=False, scope=cols)
        b_mc = column_multicast(R, reg, WORDS, "B.mcast", root=YC, model=m, scope=cols)
        b_rd = row_reduce(R, reg, B_N, "auto", "B.reduce", root=XC, model=m, root_owns=False, scope=rows)
        n_rd = column_reduce(R, reg, NORM_N, "auto", "norm.reduce", root=YC, model=m, root_owns=False, scope=strm)
        r_mc = column_multicast(R, reg, 1, "record.col", root=YC, model=m, scope=strm)
        q_mc = row_multicast(R, reg, 2, "record.row", root=XC, model=m, scope=mid)
        self.tg = reg.alloc("tag", 1, scope=strm)[0]                   # from the stream PE above the norm PE
        self.rs = 0                                                    # color of the results that leave (gen/wafer.py sets it)
        self.links = ()
        if self.link:                                                  # through the cells south of the mid row, to the band row
            below = Scope("below", tuple(Region(a, YC, b - a, RH + 1 - YC) for a, b in runs(self.cell_x)))
            self.links = reg.alloc("pool.link", 2, scope=below)
        cx, cy = tuple(self.cell_x), tuple(self.cell_y)
        self.lines: Dict[str, Placed] = {p.name: p for p in (
            Placed("amc", a_mc, cy), Placed("ard", a_rd, cx), Placed("bmc", b_mc, cx), Placed("brd", b_rd, cy),
            Placed("nrd", n_rd, (XC,)), Placed("rmc", r_mc, (XC,)), Placed("qmc", q_mc, (YC,)))}
        if self.head:
            self.lines["xrd"] = Placed("xrd", row_reduce(R, reg, 1, "auto", "max.reduce", root=XC, model=m, scope=mid), (YC,))
        self.check = check_routes(list(self.lines.values()))
        assert self.tg not in {c for p in self.lines.values() for (x, y), c, _ in p.routes() if x == XC and y in (YC - 1, YC)}
        self.res = self._resources()

    def role(self, j): return self.shape.role(j)

    def _resources(self) -> Dict[str, Dict[str, dict]]:
        out = {}
        r = PEResources()
        out["cell"] = dict(a_mc=multicast_resources(r, "amc", send=False), a_rd=reduce_resources(r, "ard"),
                           b_mc=multicast_resources(r, "bmc", send=False), b_rd=reduce_resources(r, "brd"))
        self.t_dec = r.task("dec")
        for k in ("a_rd", "b_rd"): out["cell"][k]["ut2"] = r.ut(k + ".2")                   # for a leader's second operation (csl/lib/reduce_stream.csl)
        r = PEResources()
        s = multicast_resources(r, "amc", recv=False)
        s["start"] = r.task("start")
        out["stream"] = dict(a_mc=s, b_rd=reduce_resources(r, "brd", out=False), n_rd=reduce_resources(r, "nrd"), r_mc=multicast_resources(r, "rmc", send=False))
        out["stream"]["b_rd"]["ut2"] = s["ut"]                                                # csl/lib/reduce_stream.csl; started when the packets are gone
        self.ho_res = dict(iq=r.iq("ho"), oq=r.oq("ho"), ut_in=r.ut("ho.in"), ut_out=r.ut("ho.out"), t_in=r.task("ho.in"), t_out=r.task("ho.out"))
        out["stream"]["n_rd"]["ut2"] = self.ho_res["ut_in"]                                   # (the previous region's h is received between passes only: these two never overlap)
        self.tgs_res = dict(oq=r.oq("tg"))
        self.lane_res = dict(oq=r.oq("lane"))
        r = PEResources()
        out["mid"] = dict(a_rd=reduce_resources(r, "ard", out=False), b_mc=multicast_resources(r, "bmc", recv=False), q_mc=multicast_resources(r, "qmc", send=False))
        self.lk_res = dict(oq=r.oq("lk"), iq=r.iq("lk"), ut_down=r.ut("lk.down"), ut_up=r.ut("lk.up"), t_up=r.task("lk.up"))
        self.x_res = reduce_resources(r, "xrd") if self.head else {}
        out["mid"]["a_rd"]["ut2"] = out["mid"]["b_mc"]["ut"]                                  # (the packet leaves after the sums have come)
        r = PEResources()
        out["norm"] = dict(n_rd=reduce_resources(r, "nrd", out=False), r_mc=multicast_resources(r, "rmc", recv=False), q_mc=multicast_resources(r, "qmc", recv=False))
        out["norm"]["n_rd"]["ut2"] = out["norm"]["r_mc"]["ut"]                                # (the sum at a block's start is awaited only when r_post of the last one has left)
        self.tg_res = dict(iq=r.iq("tg"), ut=r.ut("tg"), t=r.task("tg"))
        self.x_root_res = reduce_resources(r, "xrd", out=False) if self.head else {}
        self.rs_res = dict(oq=r.oq("rs"), ut=r.ut("rs")) if self.head else {}
        return out

    def to_json(self) -> dict:
        return dict(nl=self.nl, nw=self.nw, shape=asdict(self.shape), model=self.model, looped=self.looped, link=self.link, head=self.head, result=self.result, sum16=self.sum16, XC=self.XC, YC=self.YC, colors=self.reg.table(), check=self.check,
                    resources=self.res, segments={k: p.coll.info.get("segment") for k, p in self.lines.items()})

    # ---- layout text ----
    EXPORTS = (("w", "[*]u16"), ("fmt", "[*]u16"), ("role", "[*]u16"), ("h", "[*]f32"), ("c32", "[*]f32"), ("tab", "[*]u32"), ("k32", "[*]f32"), ("dbg", "[*]f32"), ("stats", "[*]u32"))
    HEAD_EXPORTS = (("ctl", "[*]u32"), ("result", "[*]u32"))

    def layout(self, csl_dir: str) -> str:
        """A program of this region alone."""
        return "\n".join([f"// GENERATED by models/muse/gen/region.py: W {self.W} H {self.H}, {self.nl} layers. Do not edit.",
                          f"// {self.check}; colors {self.reg.table()}", "", *self.header(), *self.frame(self.RW, self.RH), *self.tiles(csl_dir), *self.tail(self.EXPORTS + (self.HEAD_EXPORTS if self.head else ()))]) + "\n"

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
        role = [0] * self.RW
        for j, x in enumerate(self.cell_x): role[x] = ROLES[self.role(j) and self.role(j)[0]]
        return o + [f"const ROLE = [{self.RW}]u16{{ " + ", ".join(str(v) for v in role) + " };", "const LOOP: bool = " + csl_value(self.looped) + ";"]

    def tiles(self, csl_dir: str, at=HERE, ho=None) -> List[str]:
        """Programs and routes of the region placed at `at`. ho: the stream PEs' hand-offs, dict(recv, c_in, send, c_out); a color may be an expression in the local y."""
        L = self.lines
        ho = ho or dict(recv=False, c_in=0, send=False, c_out=0)

        def tile(prog, role, args, extra, x="x", y="y"):
            a = ", ".join(f".{k} = {v}, .{k}_res = {role}_{k}_res" for k, v in args.items())
            return (f"      @set_tile_code({at.x(x)}, {at.y(y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}), .LOOP = {csl_value(self.looped)}, {a}{extra} }});")
        cell = tile("cell", "cell", dict(a_mc="amc_recv", a_rd=L["ard"].cfg("y"), b_mc="bmc_recv", b_rd=L["brd"].cfg("x")), f", .NL = {self.nl}, .NW = {self.nw}, .t_dec_id = {self.t_dec}, .HEAD = {self.head}, .SUM16 = {csl_value(self.sum16)}")
        stream = tile("stream", "stream", dict(a_mc="amc_send", b_rd=L["brd"].root_cfg(), n_rd=L["nrd"].cfg("y"), r_mc="rmc_recv"),
                      f", .NB = {self.NB}, .HEAD = {csl_value(bool(self.head))}, .ho = {csl_struct(ho)}, .ho_res = {csl_struct(self.ho_res)}, .TAG = y == {self.YC - 1}, .tg = .{{ .c = {self.tg} }}, .tg_res = {csl_struct(self.tgs_res)}, "
                      f".lane = .{{ .on = {csl_value(self.lane >= 0)}, .c = {max(self.lane, 0)} }}, .lane_res = {csl_struct(self.lane_res)}", x=self.XC)
        o = []
        for ya, yb in runs(self.cell_y):
            o += [f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{", stream]
            for xa, xb in runs(self.cell_x): o += [f"    for (@range(u16, {xa}, {xb}, 1)) |x| {{", cell, "    }"]
            o.append("  }")
        lk = f".lk = .{{ .down = {self.links[0]}, .up = {self.links[1]} }}" if self.link else ".lk = .{ .down = 0, .up = 0 }"
        xm = f", .HEAD = {self.head}, " + (f".x_rd = {L['xrd'].cfg('x')}, .x_rd_res = {csl_struct(self.x_res)}" if self.head else ".x_rd = 0, .x_rd_res = 0")
        xn = f", .HEAD = {csl_value(bool(self.head))}, " + (f".x_rd = {L['xrd'].root_cfg()}, .x_rd_res = {csl_struct(self.x_root_res)}, .rs = .{{ .on = {csl_value(self.result)}, .c = {self.rs} }}, .rs_res = {csl_struct(self.rs_res)}"
                                                            if self.head else ".x_rd = 0, .x_rd_res = 0, .rs = .{ .on = false, .c = 0 }, .rs_res = 0")
        for xa, xb in runs(self.cell_x):
            o += [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{",
                  tile("mid", "mid", dict(a_rd=L["ard"].root_cfg(), b_mc="bmc_send", q_mc="qmc_recv"),
                       f", .NL = {self.nl}, .ROLE = ROLE[x], .LINK = {csl_value(self.link)}, {lk}, .lk_res = {csl_struct(self.lk_res)}{xm}", y=self.YC), "  }"]
        o.append(tile("norm", "norm", dict(n_rd=L["nrd"].root_cfg(), r_mc="rmc_send", q_mc="qmc_send"),
                      f", .NB = {self.NB}, .D = {X * self.H}, .tg = .{{ .c = {self.tg} }}, .tg_res = {csl_struct(self.tg_res)}{xn}", x=self.XC, y=self.YC))
        o += [p.route_loops(at=at) for p in L.values()]
        one = lambda y, rx, tx: f"@set_color_config({at.x(self.XC)}, {at.y(y)}, @get_color({self.tg}), {csl_route(at.route(Route(rx, (tx,))))});"
        return o + ["  // the tag", "  " + one(self.YC - 1, "RAMP", "SOUTH") + " " + one(self.YC, "NORTH", "RAMP")]

    def link_routes(self, at=HERE) -> List[str]:
        """The links of the mid PEs through the cells to the band row (y = RH)."""
        down, up = self.links
        hop = lambda c, rx, tx, y: f"@set_color_config({at.x('x')}, {at.y(y)}, @get_color({c}), {csl_route(at.route(Route(rx, (tx,))))});"
        o = []
        for a, b in runs(self.cell_x):
            o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{", "    " + hop(down, "RAMP", "SOUTH", self.YC) + " " + hop(up, "SOUTH", "RAMP", self.YC),
                  f"    for (@range(u16, {self.YC + 1}, {self.RH}, 1)) |y| {{ " + hop(down, "NORTH", "SOUTH", "y") + " " + hop(up, "SOUTH", "NORTH", "y") + " }",
                  "    " + hop(down, "NORTH", "RAMP", self.RH) + " " + hop(up, "RAMP", "NORTH", self.RH), "  }"]
        return o


def plan_from_json(d: dict) -> RegionPlan:
    from models.muse.gen import qtile                                          # (numpy: not for the generators)
    qtile.SUM16 = d.get("sum16", False)                                        # the packed steps and the twin follow the program
    return RegionPlan(d["nl"], d["nw"], Shape(**d["shape"]), d["model"], d["looped"], d["link"], d.get("head", 0), d.get("result", False), d.get("sum16", False))


def compile_args(plan, fabric: str = "", channels: int = 1) -> List[str]:
    # the simulator's host link dies after a few transfers when there are nearly as many channels as rows: a fault that looks like a kernel stall
    th = getattr(plan, "TH", plan.RH); tw = getattr(plan, "TW", plan.RW)
    assert 2 * channels <= th, f"{channels} host channels need at least {2 * channels} rows"
    return ["--arch=wse3", f"--fabric-dims={fabric or f'{tw + 7},{th + 2}'}", "--fabric-offsets=4,1", "--memcpy", f"--channels={channels}"]


def add_shape_args(p):
    p.add_argument("--H", type=int, default=PROD.H); p.add_argument("--nh", type=int, default=PROD.nh); p.add_argument("--ns", type=int, default=PROD.ns); p.add_argument("--spare", type=int, default=PROD.spare)


def shape_of(a) -> Shape: return Shape(H=a.H, W=2 * a.ns * (2 * a.nh + 2 + a.spare), nh=a.nh, ns=a.ns, spare=a.spare)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_shape_args(p)
    p.add_argument("--nl", type=int, required=True, help="layers"); p.add_argument("--nw", type=int, required=True, help="words of a cell's weights")
    p.add_argument("--head", type=int, default=0, help="tokens per column of the vocabulary head")
    p.add_argument("--model", default="SIM", choices=["SIM", "CS3"]); p.add_argument("--looped", action="store_true", help="as in the closed loop (size checks)")
    p.add_argument("--out", required=True, help="build directory, relative to the repository root")
    p.add_argument("--compile", action="store_true"); p.add_argument("--fabric", default=""); p.add_argument("--channels", type=int, default=1)
    p.add_argument("--sum16", action="store_true", help="f16 sums inside the cells' tiles")
    a = p.parse_args()
    plan = RegionPlan(a.nl, a.nw, shape_of(a), a.model, a.looped, head=a.head, sum16=a.sum16)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(plan.layout(os.path.relpath(ROOT / "models/muse/csl", d)))
    (d / "plan.json").write_text(json.dumps(plan.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, W=plan.W, H=plan.H, **plan.check, colors=len(plan.reg.used()))))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *compile_args(plan, a.fabric, a.channels), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
