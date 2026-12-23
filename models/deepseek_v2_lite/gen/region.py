#!/usr/bin/env python3
"""Region generator (docs/design.md sections 2 - 7): cells, stream column, mid row, router PE; below them the band row and the KV pool (gen/pool.py).

    python3 models/deepseek_v2_lite/gen/region.py --W 32 --H 8 --blocks mm --dense --out build/mm-32x8 [--compile]
    python3 models/deepseek_v2_lite/gen/region.py --W 352 --H 410 --blocks amamamamamamam --margin 12 --R 4 --segs .. --model CS3 --out ..

W: cell columns = mid PEs (4 channels each), a multiple of 8 (a group of the pool), half on each side of the stream column; H: cell rows = stream PEs
(5 hidden values each). --blocks: one letter per block: 'm' mixture of experts, 'a' attention, 'e' embedding (first block), 'h' vocabulary head
(last block), the last two with --vc tokens per column. --dense: the first 'm' is the dense MLP of layer 0 (default: regions with 'e').
A region with 'e' runs the closed token loop (csl/router.csl).

Rectangle: (W + 1 + 2 margin) x (H + 1), then pool.height rows. Cells from x = margin on, stream column x = XC = margin + W / 2, mid row y = YC = H / 2,
router PE at (XC, YC). Columns of the margin hold idle PEs beside the cells; below the cells the pool uses the full width.
Colors are scoped: column lines (A reduce, B multicast) live on x != XC, row lines (A multicast, B reduce) on y != YC, so the norm reduce and the
record on the stream column reuse the column colors, and the record on the mid row a row color.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Scope,  # noqa: E402
                                       best_segment, column_multicast, column_reduce, csl_struct, csl_value, multicast_resources,
                                       reduce_resources, row_multicast, row_reduce)
from framework.gen.collectives import Route, csl_route                  # noqa: E402
from framework.gen.emit import HERE, Placed, check_routes, runs          # noqa: E402
from models.deepseek_v2_lite.config import DSV2LITE as CFG               # noqa: E402
from models.deepseek_v2_lite.gen.shape import A_OUT, A_SLICE, B_IN, B_SLICE, GU, PROD, Shape   # noqa: E402

PMAX, LMAX = 4096, 2048               # prompt buffer and token log of the loop driver, in tokens
X, C = 5, 4                           # hidden values per stream PE, channels per mid PE and slice
A_N, B_N = CFG.active * 2 * C, X      # f32 per reduce: gate and up of 8 slices; hidden outputs
SLICE_WORDS = A_SLICE + B_SLICE       # u16 words of a slice in a cell (csl/cell.csl)
X_WORDS, IDS_WORDS = (X + 1) // 2, 2
B_WORDS = CFG.active * C // 2         # 32 activations f16; also the 32 values of an attention block
NORM_N = 1 + CFG.experts
REC_WORDS = 1 + IDS_WORDS + CFG.top_k  # the mid row's record: r, ids, weights
assert B_WORDS == B_IN // 2


@dataclass
class RegionPlan:
    W: int
    H: int
    blocks: str                       # 'm' / 'a' / 'e' / 'h' per block
    model: str = "SIM"                # cost model that picks the tree segments
    shape: Shape = PROD               # slices of the attention pool
    R: int = 0                        # page rows of the pool (attention blocks only)
    segs: tuple = ()                  # fill order of the pool (gen/pool.py)
    vc: int = 0                       # tokens per column ('e', 'h')
    looped: bool = False              # part of a closed loop without holding the embedding (gen/wafer.py)
    margin: int = 0                   # idle columns on each side of the cells
    dense: Optional[bool] = None      # the first 'm' is the dense MLP
    prof: bool = True                 # time stamps and test values (dbg) of the cell, stream, mid and router PEs (about 20 cycles per stamp)

    def __post_init__(self):
        assert self.W % GU == 0 and self.W % 2 == 0 and self.H % 2 == 0 and set(self.blocks) <= set("maeh") and len(self.blocks) <= 16
        self.emb, self.head = self.blocks[0] == "e", self.blocks[-1] == "h"
        assert self.blocks.count("e") == self.emb and self.blocks.count("h") == self.head and bool(self.vc) == (self.emb or self.head)
        self.loop = self.emb or self.looped          # the passes follow the tokens, not the launches
        if self.dense is None:
            self.dense = self.emb
        self.dense = self.dense and self.LM > 0
        self.NL = self.blocks.count("a")
        assert bool(self.NL) == bool(self.R)
        self.hidden = min(X * self.H, CFG.hidden)    # the mean of the norm's squares runs over these
        M = self.margin
        self.XC, self.YC = M + self.W // 2, self.H // 2
        self.RW, self.RH = self.W + 1 + 2 * M, self.H + 1
        self.cell_x = [x for x in range(M, M + self.W + 1) if x != self.XC]      # cell column j -> x
        self.cell_y = [y for y in range(self.RH) if y != self.YC]
        self.off_x, self.off_y = [x - M for x in self.cell_x], self.cell_y        # offsets on the row / column lines
        m = {"SIM": SIM, "CS3": CS3}[self.model]
        R = Region(M, 0, self.W + 1, self.RH)
        XC, YC, RW, RH = self.XC, self.YC, self.RW, self.RH
        cols = Scope("cellcols", (Region(M, 0, XC - M, RH), Region(XC + 1, 0, RW - M - XC - 1, RH)))
        rows = Scope("cellrows", (Region(M, 0, self.W + 1, YC), Region(M, YC + 1, self.W + 1, RH - YC - 1)))
        # The stream column's lines leave out no row (the router PE is their root) and cross the cell rows' lines only at
        # stream PEs, where row colors are in use: they may share colors with the column lines only. Same for the mid row.
        strm = Scope("stream", (Region(XC, 0, 1, RH),))
        mid = Scope("mid", (Region(M, YC, self.W + 1, 1),))
        reg = ColorRegistry()
        self.reg = reg
        a_mc = row_multicast(R, reg, X_WORDS, "A.mcast", root=XC - M, model=m, scope=rows)
        seg = best_segment(max(YC, RH - 1 - YC) + 1, A_N, m)      # chosen for the 64 sums of an MLP block, also if the head's are longer
        a_rd = column_reduce(R, reg, max(A_N, self.vc if self.head else 0), seg, "A.reduce", root=YC, model=m, root_owns=False,
                             scope=cols)
        b_mc = column_multicast(R, reg, B_WORDS, "B.mcast", root=YC, model=m, scope=cols)
        b_rd = row_reduce(R, reg, B_N, "auto", "B.reduce", root=XC - M, model=m, root_owns=False, scope=rows)
        n_rd = column_reduce(R, reg, NORM_N, "auto", "norm.reduce", root=YC, model=m, root_owns=False, scope=strm)
        r_mc = column_multicast(R, reg, IDS_WORDS, "record.col", root=YC, model=m, scope=strm)
        q_mc = row_multicast(R, reg, REC_WORDS, "record.row", root=XC - M, model=m, scope=mid)
        cx, cy = tuple(self.cell_x), tuple(self.cell_y)
        self.lines: Dict[str, Placed] = {p.name: p for p in (
            Placed("amc", a_mc, cy, False), Placed("ard", a_rd, cx), Placed("bmc", b_mc, cx, False), Placed("brd", b_rd, cy, False),
            Placed("nrd", n_rd, (XC,)), Placed("rmc", r_mc, (XC,), False), Placed("qmc", q_mc, (YC,), False))}
        self.pool = None
        if self.NL:                   # the links cross the cells south of the mid row
            from models.deepseek_v2_lite.gen.pool import PoolPlan
            below = Scope("below", tuple(Region(a, YC, b - a, RH + 1 - YC) for a, b in runs(cx)))
            links = reg.alloc("pool.link", 2, scope=below)
            self.pool = PoolPlan(self.shape, self.R, self.NL, self.segs, self.model, links, self.W, M)
        if self.head:
            x_rd = row_reduce(R, reg, 1, "auto", "max.reduce", root=XC - M, model=m, scope=mid)
            self.lines["xrd"] = Placed("xrd", x_rd, (YC,), False)
        self.check = check_routes(list(self.lines.values()))
        self.TH = RH + (self.pool.height if self.pool else 0)              # rectangle height
        self.res = self._resources()

    @property
    def NB(self): return len(self.blocks)
    @property
    def LM(self): return self.blocks.count("m")
    @property
    def moe_mask(self): return sum(1 << b for b, k in enumerate(self.blocks) if k == "m")
    @property
    def cell_words(self):
        """u16 words of weights per cell."""
        sl = SLICE_WORDS
        n = self.LM * CFG.slices * sl + self.NL * X * (A_OUT + B_IN) - (sl * (CFG.slices - CFG.active) if self.dense else 0)
        return n + (self.emb + self.head) * X * self.vc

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
        if self.NL:
            self.lk_res = dict(oq=r.oq("lk"), iq=r.iq("lk"), ut_down=r.ut("lk.down"), ut_up=r.ut("lk.up"), t_up=r.task("lk.up"))
        self.x_res = reduce_resources(r, "xrd") if self.head else {}
        r = PEResources()
        out["router"] = dict(n_rd=dict(reduce_resources(r, "nrd", out=False), start=r.task("start")), r_mc=multicast_resources(r, "rmc", recv=False),
                             q_mc=multicast_resources(r, "qmc", recv=False))
        self.x_root_res = reduce_resources(r, "xrd", out=False) if self.head else {}
        if self.looped:                              # in a ring. tok: results; tg: positions to go back; dr: the lookup column's questions and answers
            take = lambda n: dict(iq=r.iq(n), oq=r.oq(n), ut=r.ut(n), t=r.task(n))
            if self.emb != self.head:
                self.tok_res = take("tok")
            self.tg_res = take("tg")
            if self.emb:
                self.dr_res = take("dr")
        r = PEResources()
        self.lookup_res = dict(iq=r.iq("msg"), iq_up=r.iq("far"), oq=r.oq("out"), ut=r.ut("msg"), ut_up=r.ut("far"), t=r.task("msg"), t_up=r.task("far"))
        return out

    def to_json(self) -> dict:
        return dict(W=self.W, H=self.H, blocks=self.blocks, model=self.model, shape=[self.shape.nl, self.shape.nr], R=self.R, segs=self.segs, vc=self.vc,
                    looped=self.looped, margin=self.margin, dense=self.dense, prof=self.prof, XC=self.XC, YC=self.YC, pool=self.pool.to_json() if self.pool else None,
                    colors=self.reg.table(), check=self.check, resources=self.res,
                    segments={k: p.coll.info.get("segment") for k, p in self.lines.items()})

    # ---- layout text ----
    EXPORTS = (("look", "[*]u32"), ("ctl", "[*]u32"), ("prompt", "[*]u32"), ("cnt", "[*]u32"), ("log", "[*]u32"), ("w", "[*]u16"), ("kv", "[*]f16"), ("h", "[*]f32"),
               ("c32", "[*]f32"), ("tab", "[*]u32"), ("dbg", "[*]f32"), ("stats", "[*]u32"), ("nkb", "[*]f32"), ("seen", "[*]f32"))

    def layout(self, csl_dir: str) -> str:
        """A program of this region alone."""
        return "\n".join([f"// GENERATED by models/deepseek_v2_lite/gen/region.py: W {self.W} H {self.H} blocks {self.blocks}. Do not edit.",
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

    @property
    def look_x(self): return self.RW - self.margin         # column of the lookup PEs: the first one east of the cells, from the mid row down

    def header(self) -> List[str]:
        """Constants that do not depend on which layers the region holds (shared by the regions of a wafer)."""
        o = [p.cfg_arrays() for p in self.lines.values()]
        o += [f"const {role}_{k}_res = {csl_struct(d)};" for role, rs in self.res.items() for k, d in rs.items()]
        return o + (["const LOOP: bool = " + csl_value(self.loop) + ";", "const OFF = .{ .on = false, .c_in = 0, .c_out = 0 };"] + self.pool.header()
                    if self.pool else [])

    def body(self, csl_dir: str, at=HERE, ho=None, tok=None, seam=None, tg=None, look=None) -> List[str]:
        """Tile code and routes of the region placed at `at`. ho: hand-off of the stream PEs, dict(recv, c_in, send, c_out);
        tok: color of the token link of the router PE; seam: the field of ho that takes the row's color from the header's SEAM array;
        tg: the router PE's hand-off, like ho; look: the lookup column (gen/wafer.Lookup), or None."""
        L, M = self.lines, self.margin
        ho = ho or dict(recv=False, c_in=0, send=False, c_out=0)
        kind = (f".NB = {self.NB}, .MOE = {self.moe_mask}, .LM = {self.LM}, .EMB = {csl_value(self.emb)}, .HEAD = {csl_value(self.head)}, "
                f".PROF = {csl_value(self.prof)}, .LOOP = {csl_value(self.loop)}, ")
        lk = csl_struct(dict(down=self.pool.down, up=self.pool.up)) if self.pool else "0"
        lk_res = csl_struct(self.lk_res) if self.pool else "0"
        ox = f"x - {M}" if M else "x"

        def tile(prog, role, args, extra, x="x", y="y"):
            a = ", ".join(f".{k} = {v}, .{k}_res = {role}_{k}_res" for k, v in args.items())
            return (f"      @set_tile_code({at.x(x)}, {at.y(y)}, \"{csl_dir}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}), "
                    f"{kind}{a}, {extra} }});")
        o = []
        cell = tile("cell", "cell", dict(a_mc="amc_recv", a_rd=L["ard"].cfg("y"), b_mc="bmc_recv", b_rd=L["brd"].cfg(ox)),
                    f".VC = {self.vc}, .DENSE = {csl_value(self.dense)}")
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
        xrd = (f".x_rd = {L['xrd'].cfg(ox)}, .x_rd_res = {csl_struct(self.x_res)}" if self.head else ".x_rd = 0, .x_rd_res = 0")
        for xa, xb in runs(self.cell_x):
            o += [f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{",
                  tile("mid", "mid", dict(a_rd=L["ard"].root_cfg(), b_mc="bmc_send", q_mc="qmc_recv"),
                       f".lk = {lk}, .lk_res = {lk_res}, .VC = {self.vc}, {xrd}", y=self.YC), "  }"]
        xrd = (f".x_rd = {L['xrd'].root_cfg()}, .x_rd_res = {csl_struct(self.x_root_res)}" if self.head else ".x_rd = 0, .x_rd_res = 0")
        t = csl_struct(dict(self.tok_res, c=tok)) if tok is not None else "0"
        tgs = csl_struct(dict(self.tg_res, **tg)) if tg else csl_struct(dict(recv=False, send=False))
        drs = csl_struct(dict(self.dr_res, on=True, down=look.down, up=look.up[0])) if look else csl_struct(dict(on=False))
        o.append(tile("router", "router", dict(n_rd=L["nrd"].root_cfg(), r_mc="rmc_send", q_mc="qmc_send"),
                      f".D = {self.hidden}, .EPS = {CFG.norm_eps:.1e}, .PMAX = {PMAX}, .LMAX = {LMAX}, .tok = {t}, .tg = {tgs}, .dr = {drs}, {xrd}",
                      x=self.XC, y=self.YC))
        o += [p.route_loops(at=at) for p in L.values()]
        if M:
            xy = f"{at.x('x')}, {at.y('y')}"
            idle = f"@set_tile_code({xy}, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({at.x('x')}) }});"
            n = look.n if look else 0                         # rows YC .. YC + n - 1 of column look_x hold the lookup PEs
            assert self.YC + n <= self.RH
            for a, b, ya, yb in ((0, M, 0, self.RH), (self.look_x, self.look_x + 1, 0, self.YC), (self.look_x, self.look_x + 1, self.YC + n, self.RH),
                                 (self.look_x + 1, self.RW, 0, self.RH)):
                o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{ for (@range(u16, {a}, {b}, 1)) |x| {{ {idle} }} }}")
        if look:
            x = at.x(self.look_x)
            o.append(f"  const look_res = {csl_struct(self.lookup_res)};")
            o.append(f"  for (@range(u16, {look.n})) |k| {{ @set_tile_code({x}, {at.y(f'{self.YC} + k')}, \"{csl_dir}/lookup.csl\", .{{ .memcpy_params = "
                     f"memcpy.get_params({x}), .LO = @as(u32, k) * {look.size}, .N = {look.size}, .last = k == {look.n - 1}, "
                     f".c = .{{ .down = {look.down}, .in = LU[(k + 1) % 2], .out = LU[k % 2] }}, .res = look_res }}); }}")
        if self.pool:                                         # the pool counts its columns from -margin on
            o += self.pool.body(csl_dir, replace(at, x0=at.x0 + M), self.RH, self.YC)
        return o


def plan_from_json(d: dict) -> RegionPlan:
    return RegionPlan(d["W"], d["H"], d["blocks"], d["model"], Shape(*d["shape"]), d["R"], tuple(map(tuple, d["segs"])), d["vc"], d["looped"],
                      d["margin"], d["dense"], d["prof"])


def parse_segs(s: str) -> tuple:
    return tuple(tuple(int(v) for v in q.split(":")) for q in s.split(",")) if s else ()


def compile_args(plan: RegionPlan, fabric: str = "", channels: int = 1) -> List[str]:
    f = fabric or f"{plan.RW + 7},{plan.TH + 2}"
    return ["--arch=wse3", f"--fabric-dims={f}", "--fabric-offsets=4,1", "--memcpy", f"--channels={channels}"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--W", type=int, required=True)
    p.add_argument("--H", type=int, required=True)
    p.add_argument("--blocks", default="m")
    p.add_argument("--dense", action="store_true", default=None, help="the first 'm' is the dense MLP of layer 0")
    p.add_argument("--nl", type=int, default=PROD.nl, help="latent slices of the pool")
    p.add_argument("--nr", type=int, default=PROD.nr, help="rotary slices")
    p.add_argument("--R", type=int, default=0, help="page rows of the KV pool")
    p.add_argument("--segs", default="", help="fill order of the pool (gen/pool.py)")
    p.add_argument("--vc", type=int, default=0, help="tokens per column ('e', 'h'); production 291")
    p.add_argument("--margin", type=int, default=0, help="idle columns on each side of the cells; production 12")
    p.add_argument("--no-prof", action="store_true", help="no time stamps")
    p.add_argument("--model", default="SIM", choices=["SIM", "CS3"])
    p.add_argument("--out", required=True, help="build directory, relative to the repository root")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--fabric", default="", help="fabric dims (default: just large enough)")
    p.add_argument("--channels", type=int, default=1)
    a = p.parse_args()
    plan = RegionPlan(a.W, a.H, a.blocks, a.model, Shape(a.nl, a.nr), a.R, parse_segs(a.segs), a.vc, False, a.margin, a.dense, not a.no_prof)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(ROOT / "models/deepseek_v2_lite/csl", d)
    (d / "layout.csl").write_text(plan.layout(rel))
    (d / "plan.json").write_text(json.dumps(plan.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, **plan.check, colors=len(plan.reg.used()), cell_weight_words=plan.cell_words)))
    if a.compile:
        cmd = ["cslc", f"{a.out}/layout.csl", *compile_args(plan, a.fabric, a.channels), "-o", f"{a.out}/out"]
        sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
