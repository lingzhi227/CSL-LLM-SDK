#!/usr/bin/env python3
"""Region generator (docs/design.md sections 2-6): cells, stream column, mid row, router PE, and below them the band row and KV pool.

    python3 models/gptoss20b/gen/region.py --W 16 --H 16 --blocks mm --out build/moe-16x16 [--compile]
    python3 models/gptoss20b/gen/region.py --W 360 --H 360 --blocks wmfmwmfmwmfm --R 32 --segs 0:12:2,12:32:2,0:32:88 --model CS3 ..

W, H: cell columns and rows (mid PEs and stream PEs), 8 values each; production 360 x 360. A block of 32 values spans
4 cells, so W and H are multiples of 4. --blocks: one letter per block: 'm' MoE, 'w' window attention, 'f' full attention,
'e' embedding (first block), 'h' vocabulary head (last block), both with --vc tokens per column. A region with 'e' runs the closed
token loop (csl/router.csl).
With attention blocks the mid row is cut into KV groups of 45 columns (as many as fit; further columns are spare).

Rectangle: (W + 1) x (H + 1), then the band row y = H + 1 and 5 R pool rows. Stream column x = XC (W / 2, or W with --edge: the
test geometry with one KV group), mid row y = YC = H / 2, router PE at (XC, YC).
Colors are scoped: column lines (A reduce, B multicast) live on x != XC, row lines (A multicast, B reduce) on y != YC, so
the norm reduce and the record on the stream column reuse the column colors, and the record on the mid row a row color.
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
from framework.gen.collectives import Route, csl_route      # noqa: E402
from framework.gen.emit import HERE, Placed, check_routes, runs   # noqa: E402
from models.gptoss20b.gen.pool import GW, PR, PoolPlan      # noqa: E402

PMAX, LMAX = 4096, 2048              # prompt buffer and token log of the loop driver, in tokens
X = 8                                 # values per stream / mid PE
EXPERTS, TOP_K = 32, 4
A_N, B_N = TOP_K * 2 * X, X           # f32 per reduce: gate and up of 4 experts; hidden outputs
A_WORDS, B_WORDS = X // 2 + 1, TOP_K * X // 2
NORM_N = 1 + EXPERTS
CELL_MOE_WORDS, CELL_ATTN_WORDS = EXPERTS * (36 + 19), 256


@dataclass
class RegionPlan:
    W: int
    H: int
    blocks: str                       # 'm' / 'w' / 'f' per block
    model: str = "SIM"                # cost model that picks the tree segments
    edge: bool = False                # stream column at the east edge instead of the middle
    R: int = 0                        # page rows of the pool (attention blocks only)
    segs: tuple = ()                  # fill order of full layers (gen/pool.py)
    vc: int = 0                       # tokens per column ('e', 'h')
    looped: bool = False              # part of a closed loop without holding the embedding (gen/wafer.py)

    def __post_init__(self):
        assert self.W % 4 == 0 and self.H % 4 == 0 and set(self.blocks) <= set("mwfeh") and len(self.blocks) <= 16
        self.XC, self.YC = self.W if self.edge else self.W // 2, self.H // 2
        self.kinds = "".join(b for b in self.blocks if b in "wf")
        self.emb, self.head = self.blocks[0] == "e", self.blocks[-1] == "h"
        assert self.blocks.count("e") == self.emb and self.blocks.count("h") == self.head and bool(self.vc) == (self.emb or self.head)
        self.loop = self.emb or self.looped          # the passes follow the tokens, not the launches
        assert bool(self.kinds) == bool(self.R)
        self.RW, self.RH = self.W + 1, self.H + 1
        self.cell_x = [x for x in range(self.RW) if x != self.XC]      # cell column j -> x
        self.cell_y = [y for y in range(self.RH) if y != self.YC]
        m = {"SIM": SIM, "CS3": CS3}[self.model]
        R = Region(0, 0, self.RW, self.RH)
        XC, YC, RW, RH = self.XC, self.YC, self.RW, self.RH
        cols = Scope("cellcols", (Region(0, 0, XC, RH), Region(XC + 1, 0, RW - XC - 1, RH)))
        rows = Scope("cellrows", (Region(0, 0, RW, YC), Region(0, YC + 1, RW, RH - YC - 1)))
        # The stream column's lines leave out no row (the router PE is their root) and cross the cell rows' lines only at
        # stream PEs, where row colors are in use: they may share colors with the column lines only. Same for the mid row.
        strm = Scope("stream", (Region(XC, 0, 1, RH),))
        mid = Scope("mid", (Region(0, YC, RW, 1),))
        reg = ColorRegistry()
        self.reg = reg
        a_mc = row_multicast(R, reg, A_WORDS, "A.mcast", root=XC, model=m, scope=rows)
        seg = best_segment(max(YC, RH - 1 - YC) + 1, A_N, m)      # chosen for the 64 sums of a MoE block, also if the head's are longer
        a_rd = column_reduce(R, reg, max(A_N, self.vc if self.head else 0), seg, "A.reduce", root=YC, model=m, root_owns=False,
                             scope=cols)
        b_mc = column_multicast(R, reg, B_WORDS, "B.mcast", root=YC, model=m, scope=cols)
        b_rd = row_reduce(R, reg, B_N, "auto", "B.reduce", root=XC, model=m, root_owns=False, scope=rows)
        n_rd = column_reduce(R, reg, NORM_N, "auto", "norm.reduce", root=YC, model=m, root_owns=False, scope=strm)
        r_mc = column_multicast(R, reg, TOP_K, "record.col", root=YC, model=m, scope=strm)
        q_mc = row_multicast(R, reg, TOP_K, "record.row", root=XC, model=m, scope=mid)
        cx, cy = tuple(self.cell_x), tuple(self.cell_y)
        self.lines: Dict[str, Placed] = {p.name: p for p in (
            Placed("amc", a_mc, cy), Placed("ard", a_rd, cx), Placed("bmc", b_mc, cx), Placed("brd", b_rd, cy, False),
            Placed("nrd", n_rd, (XC,)), Placed("rmc", r_mc, (XC,)), Placed("qmc", q_mc, (YC,)))}
        self.pool = None
        if self.kinds:                # the links cross the cells south of the mid row
            below = Scope("below", tuple(Region(a, YC, b - a, RH + 1 - YC) for a, b in runs(cx)))
            links = reg.alloc("pool.link", 2, scope=below)
            self.pool = PoolPlan(self.R, self.kinds, self.segs, self.model, links)
            self.GC = self.W // GW                                         # KV groups
            self.group_x = [self.cell_x[GW * g] for g in range(self.GC)]   # x of their first columns
            assert all(self.cell_x[GW * g + GW - 1] == x + GW - 1 for g, x in enumerate(self.group_x)), "a group is split"
        if self.head:
            x_rd = row_reduce(R, reg, 1, "auto", "max.reduce", root=XC, model=m, scope=mid)
            self.lines["xrd"] = Placed("xrd", x_rd, (YC,), False)
        self.check = check_routes(list(self.lines.values()))
        self.TH = RH + (1 + PR * self.R if self.kinds else 0)              # rectangle height
        self.res = self._resources()

    # ---- masks ----
    @property
    def NB(self): return len(self.blocks)
    @property
    def LM(self): return self.blocks.count("m")
    @property
    def moe_mask(self): return sum(1 << b for b, k in enumerate(self.blocks) if k == "m")

    def _resources(self) -> Dict[str, Dict[str, dict]]:
        out = {}
        r = PEResources()
        out["cell"] = dict(a_mc=multicast_resources(r, "amc", send=False), a_rd=reduce_resources(r, "ard"),
                           b_mc=multicast_resources(r, "bmc", send=False), b_rd=reduce_resources(r, "brd"))
        r = PEResources()
        s = multicast_resources(r, "amc", recv=False)
        s["start"] = r.task("start")
        out["stream"] = dict(a_mc=s, b_rd=reduce_resources(r, "brd", out=False), n_rd=reduce_resources(r, "nrd"),
                             r_mc=multicast_resources(r, "rmc", send=False))
        self.ho_res = dict(iq=r.iq("ho"), oq=r.oq("ho"), ut_in=r.ut("ho.in"), ut_out=r.ut("ho.out"), t_in=r.task("ho.in"),
                           t_out=r.task("ho.out"))
        r = PEResources()
        out["mid"] = dict(a_rd=reduce_resources(r, "ard", out=False), b_mc=multicast_resources(r, "bmc", recv=False),
                          q_mc=multicast_resources(r, "qmc", send=False))
        if self.kinds:
            self.lk_res = dict(oq=r.oq("lk"), iq=r.iq("lk"), ut_down=r.ut("lk.down"), ut_up=r.ut("lk.up"), t_up=r.task("lk.up"))
        self.x_res = reduce_resources(r, "xrd") if self.head else {}
        r = PEResources()
        out["router"] = dict(n_rd=dict(reduce_resources(r, "nrd", out=False), start=r.task("start")), r_mc=multicast_resources(r, "rmc", recv=False),
                             q_mc=multicast_resources(r, "qmc", recv=False))
        self.x_root_res = reduce_resources(r, "xrd", out=False) if self.head else {}
        self.tok_res = dict(iq=r.iq("tok"), oq=r.oq("tok"), ut=r.ut("tok"), t=r.task("tok"))
        if self.looped or self.emb:                  # tg: positions to go back, region to region; dr: the lookup column's questions and answers
            self.tg_res = dict(iq=r.iq("tg"), oq=r.oq("tg"), ut=r.ut("tg"), t=r.task("tg"))
            if self.emb:
                self.dr_res = dict(iq=r.iq("dr"), oq=r.oq("dr"), ut=r.ut("dr"), t=r.task("dr"))
        r = PEResources()
        self.lookup_res = dict(iq=r.iq("msg"), iq_up=r.iq("far"), oq=r.oq("out"), ut=r.ut("msg"), ut_up=r.ut("far"), t=r.task("msg"), t_up=r.task("far"))
        return out

    def to_json(self) -> dict:
        return dict(W=self.W, H=self.H, blocks=self.blocks, model=self.model, edge=self.edge, R=self.R, segs=self.segs, vc=self.vc, looped=self.looped, XC=self.XC,
                    pool=self.pool.to_json() if self.pool else None, YC=self.YC, colors=self.reg.table(),
                    check=self.check, resources=self.res,
                    segments={k: p.coll.info.get("segment") for k, p in self.lines.items()})

    # ---- layout text ----
    EXPORTS = (("look", "[*]u32"), ("ctl", "[*]u32"), ("prompt", "[*]u32"), ("cnt", "[*]u32"), ("log", "[*]u32"), ("w", "[*]u16"), ("h", "[*]f32"),
               ("c32", "[*]f32"), ("tab", "[*]u32"), ("dbg", "[*]f32"), ("stats", "[*]u32"))

    def layout(self, csl_dir: str) -> str:
        """A program of this region alone."""
        return "\n".join([f"// GENERATED by models/gptoss20b/gen/region.py: W {self.W} H {self.H} blocks {self.blocks}. Do not edit.",
                          f"// {self.check}; colors {self.reg.table()}", "", *self.header(), *self.frame(self.RW, self.TH),
                          *self.body(csl_dir), *self.tail()]) + "\n"

    @staticmethod
    def frame(w: int, h: int) -> List[str]:
        return ["", f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {w}, .height = {h} }});", "", "layout {",
                f"  @set_rectangle({w}, {h});"]

    @classmethod
    def tail(cls) -> List[str]:
        return [f"  @export_name(\"{n}\", {t}, true);" for n, t in cls.EXPORTS] + \
               ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]

    def seam_array(self, colors) -> str:
        """const SEAM over y: the color of each row's path over the seam (gen/wafer.py)."""
        arr = [colors[y % len(colors)] for y in range(self.RH)]
        return f"const SEAM = [{self.RH}]u16{{ " + ", ".join(map(str, arr)) + " };"

    def header(self) -> List[str]:
        """Constants that do not depend on which layers the region holds (shared by the regions of a wafer)."""
        o = [p.cfg_arrays() for p in self.lines.values()]
        o += [f"const {role}_{k}_res = {csl_struct(d)};" for role, rs in self.res.items() for k, d in rs.items()]
        return o + (["const LOOP: bool = " + csl_value(self.loop) + ";"] + self.pool.header() if self.pool else [])

    def body(self, csl_dir: str, at=HERE, name="GX", ho=None, tok=None, seam=None, tg=None, look=None) -> List[str]:
        """Tile code and routes of the region placed at `at`. ho: hand-off of the stream PEs, dict(recv, c_in, send, c_out);
        tok: color of the token link of the router PE; seam: the field of ho that takes the row's color from the header's SEAM array;
        tg: the router PE's hand-off, like ho; look: the lookup column (gen/wafer.Lookup) below the band row, or None."""
        L = self.lines
        ho = ho or dict(recv=False, c_in=0, send=False, c_out=0)
        kind = (f".NB = {self.NB}, .MOE = {self.moe_mask}, .LM = {self.LM}, .EMB = {csl_value(self.emb)}, .HEAD = {csl_value(self.head)}, "
                f".LOOP = {csl_value(self.loop)}, ")
        lk = csl_struct(dict(down=self.pool.down, up=self.pool.up)) if self.pool else "0"
        lk_res = csl_struct(self.lk_res) if self.pool else "0"

        def tile(prog, role, args, extra, x="x", y="y"):
            a = ", ".join(f".{k} = {v}, .{k}_res = {role}_{k}_res" for k, v in args.items())
            return (f"      @set_tile_code({at.x(x)}, {at.y(y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}), "
                    f"{kind}{a}, {extra} }});")
        o = []
        cell = tile("cell", "cell", dict(a_mc="amc_recv", a_rd=L["ard"].cfg("y"), b_mc="bmc_recv", b_rd=L["brd"].cfg("x")), f".VC = {self.vc}")
        hs = csl_struct(ho)
        if seam:                                              # SEAM: an array over y, the color of each row's path
            hs = ".{ " + ", ".join(f".{k} = " + ("SEAM[y]" if k == seam else csl_value(v)) for k, v in ho.items()) + " }"
        stream = tile("stream", "stream", dict(a_mc="amc_send", b_rd=L["brd"].root_cfg(), n_rd=L["nrd"].cfg("y"), r_mc="rmc_recv"),
                      f".ho = {hs}, .ho_res = {csl_struct(self.ho_res)}", x=self.XC)
        for ya, yb in runs(self.cell_y):
            o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{")
            for xa, xb in runs(self.cell_x):
                o += [f"    for (@range(u16, {xa}, {xb}, 1)) |x| {{", cell, "    }"]
            o += [stream, "  }"]
        xrd = (f".x_rd = {L['xrd'].cfg('x')}, .x_rd_res = {csl_struct(self.x_res)}" if self.head else ".x_rd = 0, .x_rd_res = 0")
        for xa, xb in runs(self.cell_x):
            o += [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{",
                  tile("mid", "mid", dict(a_rd=L["ard"].root_cfg(), b_mc="bmc_send", q_mc="qmc_recv"),
                       f".lk = {lk}, .lk_res = {lk_res}, .VC = {self.vc}, {xrd}", y=self.YC), "  }"]
        xrd = (f".x_rd = {L['xrd'].root_cfg()}, .x_rd_res = {csl_struct(self.x_root_res)}" if self.head else ".x_rd = 0, .x_rd_res = 0")
        t = csl_struct(dict(self.tok_res, c=tok)) if tok is not None else "0"
        tgs = csl_struct(dict(self.tg_res, **tg)) if tg else csl_struct(dict(recv=False, send=False))
        drs = csl_struct(dict(self.dr_res, on=True, down=look.down, up=look.up[0])) if look else csl_struct(dict(on=False))
        o.append(tile("router", "router", dict(n_rd=L["nrd"].root_cfg(), r_mc="rmc_send", q_mc="qmc_send"),
                      f".D = {X * self.H}, .EPS = 1.0e-5, .PMAX = {PMAX}, .LMAX = {LMAX}, .tok = {t}, .tg = {tgs}, .dr = {drs}, {xrd}",
                      x=self.XC, y=self.YC))
        o += [p.route_loops(at=at) for p in L.values()]
        return o + (self._pool_body(csl_dir, at, name, look) if self.pool else [])

    def _pool_body(self, csl_dir: str, at, name, look=None) -> List[str]:
        """Band row and pool of every group, spare band PEs, idle PEs elsewhere, and the links through the cells."""
        p, yb = self.pool, self.RH
        o = p.body(csl_dir, self.group_x, yb, at, name)
        mem = f"memcpy.get_params({at.x('x')})"
        used = {x + u for x in self.group_x for u in range(GW)}
        spare = [x for x in self.cell_x if x not in used]
        for a, b in runs(spare):
            o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{", "    " + p._band_tile(GW - 1, csl_dir, f"{at.x('x')}, {at.y(yb)}", mem), "  }"]
        idle = lambda y: f"@set_tile_code({at.x('x')}, {at.y(y)}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = {mem} }});"
        n = look.n if look else 0                             # the lookup column is the first n PEs of the stream column below the region
        o += [f"  for (@range(u16, {yb + n}, {self.TH}, 1)) |y| {{ for (@range(u16, {self.XC}, {self.XC + 1}, 1)) |x| {{ {idle('y')} }} }}"]
        for a, b in runs([x for x in range(self.RW) if x not in used and x != self.XC]):
            o += [f"  for (@range(u16, {yb + 1}, {self.TH}, 1)) |y| {{ for (@range(u16, {a}, {b}, 1)) |x| {{ {idle('y')} }} }}"]
        if look:
            x, q = at.x(self.XC), "look_res"
            o.append(f"  const look_res = {csl_struct(self.lookup_res)};")
            o.append(f"  for (@range(u16, {n})) |k| {{ @set_tile_code({x}, {at.y(f'{yb} + k')}, \"{csl_dir}/lookup.csl\", .{{ .memcpy_params = "
                     f"memcpy.get_params({x}), .LO = @as(u32, k) * {look.size}, .N = {look.size}, .last = k == {n - 1}, "
                     f".c = .{{ .down = {look.down}, .in = LU[(k + 1) % 2], .out = LU[k % 2] }}, "
                     f".res = {q} }}); }}")
        hop = lambda c, rx, tx, y: (f"@set_color_config({at.x('x')}, {at.y(y)}, @get_color({c}), "
                                    f"{csl_route(at.route(Route(rx, (tx,))))});")
        for a, b in runs(self.cell_x):
            o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{",
                  "    " + hop(p.down, "RAMP", "SOUTH", self.YC), "    " + hop(p.up, "SOUTH", "RAMP", self.YC),
                  f"    for (@range(u16, {self.YC + 1}, {yb}, 1)) |y| {{",
                  "      " + hop(p.down, "NORTH", "SOUTH", "y"), "      " + hop(p.up, "SOUTH", "NORTH", "y"), "    }",
                  "    " + hop(p.down, "NORTH", "RAMP", yb), "    " + hop(p.up, "RAMP", "NORTH", yb), "  }"]
        return o


def plan_from_json(d: dict) -> RegionPlan:
    return RegionPlan(d["W"], d["H"], d["blocks"], d["model"], d["edge"], d["R"], tuple(map(tuple, d["segs"])), d["vc"], d["looped"])


def compile_args(plan: RegionPlan, fabric: str = "", channels: int = 1) -> List[str]:
    f = fabric or f"{plan.RW + 7},{plan.TH + 2}"
    return ["--arch=wse3", f"--fabric-dims={f}", "--fabric-offsets=4,1", "--memcpy", f"--channels={channels}"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--W", type=int, required=True)
    p.add_argument("--H", type=int, required=True)
    p.add_argument("--blocks", default="m")
    p.add_argument("--edge", action="store_true", help="stream column at the east edge (test geometry)")
    p.add_argument("--R", type=int, default=0, help="page rows of the KV pool")
    p.add_argument("--segs", default="", help="fill order of full layers, r0:r1:slots,..")
    p.add_argument("--vc", type=int, default=0, help="tokens per column ('e', 'h'); production 559")
    p.add_argument("--model", default="SIM", choices=["SIM", "CS3"])
    p.add_argument("--out", required=True, help="build directory, relative to the repository root")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--fabric", default="", help="fabric dims (default: just large enough)")
    p.add_argument("--channels", type=int, default=1)
    a = p.parse_args()
    segs = tuple(tuple(int(v) for v in q.split(":")) for q in a.segs.split(",")) if a.segs else ()
    plan = RegionPlan(a.W, a.H, a.blocks, a.model, a.edge, a.R, segs, a.vc)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(ROOT / "models/gptoss20b/csl", d)
    (d / "layout.csl").write_text(plan.layout(rel))
    (d / "plan.json").write_text(json.dumps(plan.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **plan.check, colors=len(plan.reg.used()), cell_weight_words=plan.LM * CELL_MOE_WORDS +
                          (plan.NB - plan.LM) * CELL_ATTN_WORDS)))
    if a.compile:
        cmd = ["cslc", f"{a.out}/layout.csl", *compile_args(plan, a.fabric, a.channels), "-o", f"{a.out}/out"]
        sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
