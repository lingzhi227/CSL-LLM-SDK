#!/usr/bin/env python3
"""Attention band and KV pool (docs/design.md section 6): geometry, colors, routes, PE parameters, and a test layout.

    python3 models/gptoss20b/gen/pool.py --R 6 --kinds wf --segs 0:2:1,0:6:4 --out build/pool-r6 --compile

One KV group is a block GW = 45 columns wide: the band row, then R page rows of 5 PE rows (slice 0, slice 1, softmax,
slice 2, slice 3). `--segs r0:r1:n,..`: the fill order of full layers (csl/fill.csl). --kinds: one letter per attention layer of
the region, 'w' window or 'f' full. The test layout puts a row of feeders (csl/feeder.csl) above the band row of one group.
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
                                       column_reduce, csl_route, csl_struct, csl_value, multicast_resources,
                                       reduce_resources, row_reduce)
from framework.gen.emit import HERE, RouteMap, runs                # noqa: E402

GW, NH, D, SLICES, PR = 45, 8, 16, 4, 5                      # columns, heads, dims per slice, slices, PE rows per page row
WIN, W_ROWS = 128, 3                                          # window layers: 128 positions visible, a ring of
RING = GW * W_ROWS                                            # 135 pages on the first 3 page rows (7 positions more: room to go back)
S_ROW = 2                                                     # the softmax PE's row in a page
ROW_OF = {0: 0, 1: 1, 2: 3, 3: 4}                             # slice -> row in a page
SLICE_AT = {r: c for c, r in ROW_OF.items()}
QW = (NH + 2) * D // 2 + 1                                    # words of the query packet
V_COL = [10 * c + 9 for c in range(SLICES)]                   # column of the v band PE = trunk of slice c's packet tree
A_COL = [10 * c + 4 for c in range(SLICES)]                   # root column of slice c's acc (within its q PEs)
S_COL = 42                                                    # root column of the sums of weights (a spare band column)
# Weights are scaled by 2^PS, exponents biased by KB (csl/softmax.csl). In this common scale the sink's weight is 2^(PS + KB); a sum of weights
# times values (|v| < 2^6) must stay below 2^128, so a score may lie about 62 nats above the sink (PS 10 gave 55; largest seen: see docs/design.md).
# PS 0 costs nothing: an f16 weight is exact to 2^-25 of its chunk's largest one.
PS, KB = 0, 30
L_MAX = 2.0 ** 118                                            # a band PE counts sums of weights beyond this (stats[4])
SINK = 2.0 ** (PS + KB)
POLY = (0.9999992847442627, 0.6931217908859253, 0.240247443318367, 0.05591786280274391, 0.009570102207362652)


def band_role(u: int) -> dict:
    """Role of band column u: q0..q7, k, v of slice 0..3, then spares."""
    if u >= 10 * SLICES:
        return dict(kind=3, slice=0, head=0, up=0)
    c, i = divmod(u, 10)
    return dict(kind=0 if i < 8 else i - 7, slice=c, head=i if i < 8 else 0, up=i)


class Fixed:
    """A color registry stand-in that hands out given colors, so that several lines can share them on disjoint PEs."""
    def __init__(self, **by_suffix):
        self.by = by_suffix

    def alloc(self, name, count=1, switchable=False, scope=None):
        c = self.by[name.rsplit(".", 1)[-1]]
        assert len(c) >= count, name
        return tuple(c[:count])


class PoolPlan:
    def __init__(self, R: int, kinds: str, segs, model="SIM", links=None):
        self.R, self.kinds, self.segs, self.model = R, kinds, [tuple(s) for s in segs], model
        assert set(kinds) <= {"w", "f"} and R >= W_ROWS
        assert all(0 <= a < b <= R and n > 0 for a, b, n in self.segs)
        m = {"SIM": SIM, "CS3": CS3}[model]
        self.NL = len(kinds)
        self.full_mask = sum(1 << l for l, k in enumerate(kinds) if k == "f")
        self.LF = kinds.count("f")
        depth = [sum(n for a, b, n in self.segs if a <= k < b) for k in range(R)]
        self.SF = (max(depth) + 1) // 2 * 2
        self.positions = sum(GW * (b - a) * n for a, b, n in self.segs)
        # ---- colors: coordinates of one group, band row y = 0, pool rows 1 .. 5R; links come from y = -1 ----
        band = Scope("band", (Region(0, -400, GW, 401),))     # the band row and everything the links cross above it
        pool = Scope("pool", (Region(0, 1, GW, PR * R),))
        reg = ColorRegistry()
        if links:                                             # the region chose them: they cross its cells
            reg.hold("link", links, band)
        self.reg = reg
        self.qt = reg.alloc("q.tree", 4)
        self.ret = reg.alloc("acc.ret", 1)[0]
        self.lc = reg.alloc("l.ret", 1)[0]
        self.chain = reg.alloc("gather", 2, scope=band)
        self.down, self.up = links or reg.alloc("link", 2, scope=band)
        self.sr = reg.alloc("scores", 2, scope=pool)
        self.pc = reg.alloc("weights", 1, scope=pool)[0]
        self.ar = reg.alloc("rows", 4, scope=pool)
        self.tc = reg.alloc("trunk", 2, scope=pool)
        # ---- lines ----
        page = Region(0, 0, 1, PR)
        self.srd = column_reduce(page, Fixed(seg=self.sr), NH * self.SF, None, "s", root=S_ROW, model=m, root_owns=True)
        self.pmc = column_multicast(page, Fixed(p=(self.pc,)), NH // 2 + NH * self.SF // 2, "p", root=S_ROW, model=m)
        row = Region(0, 0, GW, 1)
        fixed = Fixed(seg=self.ar[:2], lead=self.ar[2:])
        self.ard = [row_reduce(row, fixed, NH * D, "auto", f"a{c}", root=A_COL[c], model=m) for c in range(SLICES)]
        self.lrd = row_reduce(row, fixed, NH, "auto", "l", root=S_COL, model=m)
        self.routes = self._routes()
        self._verify()
        self.res = self._resources()

    # ---- routes of one group ----
    def _routes(self) -> RouteMap:
        m, R = RouteMap(), self.R
        last = PR * R                                         # last pool row
        y_of = lambda k, r: 1 + PR * k + r
        # packet trees
        for c in range(SLICES):
            u0, col = V_COL[c], self.qt[c]
            m.add(u0, 0, col, Route("RAMP", ("SOUTH",)), "tree source")
            end = y_of(R - 1, ROW_OF[c])
            for y in range(1, end + 1):
                on_row = (y - 1) % PR == ROW_OF[c]
                down = ("SOUTH",) if y < end else ()
                if on_row:
                    m.add(u0, y, col, Route("NORTH", ("RAMP", "WEST", "EAST") + down), "tree trunk")
                    for u in range(GW):
                        if u < u0:
                            m.add(u, y, col, Route("EAST", ("RAMP",) + (("WEST",) if u > 0 else ())), "tree row")
                        elif u > u0:
                            m.add(u, y, col, Route("WEST", ("RAMP",) + (("EAST",) if u < GW - 1 else ())), "tree row")
                else:
                    m.add(u0, y, col, Route("NORTH", ("SOUTH",)), "tree trunk")
        # page lines and row lines
        for k in range(R):
            for r in range(PR):
                y = y_of(k, r)
                rows = self.lrd if r == S_ROW else self.ard[SLICE_AT[r]]
                for u in range(GW):
                    for coll, o in ((self.srd, r), (self.pmc, r), (rows, u)):
                        for col, rt in coll.positions[o].routes.items():
                            m.add(u, y, col, rt, coll.name)
        # root columns: page row k sends up to page row k - 1 on tc[k % 2]; page row 0 to the band
        for r in range(PR):
            u, back = (S_COL, self.lc) if r == S_ROW else (A_COL[SLICE_AT[r]], self.ret)
            for k in range(R):
                col = self.tc[k % 2] if k else back
                y, stop = y_of(k, r), (y_of(k - 1, r) if k else 0)
                m.add(u, y, col, Route("RAMP", ("NORTH",)), "trunk")
                for yy in range(y - 1, stop, -1):
                    m.add(u, yy, col, Route("SOUTH", ("NORTH",)), "trunk")
                if k:
                    m.add(u, stop, col, Route("SOUTH", ("RAMP",)), "trunk")
        # band row: acc to the 8 q PEs of the slice, l to all q PEs, the gather chains
        for c in range(SLICES):
            a, b, u0 = 10 * c, 10 * c + 7, A_COL[c]
            for u in range(a, b + 1):
                w, e = (("WEST",) if u > a else ()), (("EAST",) if u < b else ())
                m.add(u, 0, self.ret, Route("SOUTH", ("RAMP",) + w + e) if u == u0 else
                      Route("EAST", ("RAMP",) + w) if u < u0 else Route("WEST", ("RAMP",) + e), "acc.ret")
            for i in range(9):                                # q0 -> q1 .. -> k -> v
                m.add(a + i, 0, self.chain[i % 2], Route("RAMP", ("EAST",)), "gather")
                m.add(a + i + 1, 0, self.chain[i % 2], Route("WEST", ("RAMP",)), "gather")
        for u in range(S_COL + 1):
            tap = ("RAMP",) if band_role(u)["kind"] == 0 else ()
            w = ("WEST",) if u > 0 else ()
            m.add(u, 0, self.lc, Route("SOUTH", tap + w) if u == S_COL else Route("EAST", tap + w), "l.ret")
        return m

    def _verify(self):
        m, R = self.routes, self.R
        for c in range(SLICES):
            got = m.trace(V_COL[c], 0, self.qt[c])
            assert got == sorted((u, 1 + PR * k + ROW_OF[c]) for k in range(R) for u in range(GW)), f"packet tree {c}"
            assert m.trace(A_COL[c], 1 + ROW_OF[c], self.ret) == [(u, 0) for u in range(10 * c, 10 * c + 8)]
            for k in range(1, R):
                assert m.trace(A_COL[c], 1 + PR * k + ROW_OF[c], self.tc[k % 2]) == [(A_COL[c], 1 + PR * (k - 1) + ROW_OF[c])]
        assert m.trace(S_COL, 1 + S_ROW, self.lc) == [(u, 0) for u in range(GW) if band_role(u)["kind"] == 0]
        self.check = dict(pes=len(m.at), max_colors=m.max_colors(), colors=len(self.reg.used()))

    def _resources(self):
        out = {}
        r = PEResources()
        out["cache"] = dict(q_mc=multicast_resources(r, "q", send=False), s_rd=reduce_resources(r, "s", acc=False),
                            p_mc=multicast_resources(r, "p", send=False), a_rd=reduce_resources(r, "a"),
                            ch=dict(iq=r.iq("ch"), oq=r.oq("ch"), ut=r.ut("ch"), done=r.task("ch")))
        self.t_work = r.task("work")
        r = PEResources()
        out["softmax"] = dict(s_rd=reduce_resources(r, "s", out=False), p_mc=multicast_resources(r, "p", recv=False),
                              l_rd=reduce_resources(r, "l"), ch=dict(iq=r.iq("ch"), oq=r.oq("ch"), ut=r.ut("ch"), done=r.task("ch")))
        r = PEResources()
        out["band"] = dict(iq_down=r.iq("down"), iq_ch=r.iq("ch"), iq_ret=r.iq("ret"), iq_l=r.iq("l"), oq_up=r.oq("up"),
                           oq_ch=r.oq("ch"), **{f"ut_{k}": r.ut(k) for k in ("down", "ch", "ret", "l", "up")},
                           **{f"t_{k}": r.task(k) for k in ("down", "up", "seg", "fwd", "acc", "l")})
        return out

    # ---- CSL text ----
    def header(self) -> List[str]:
        o = [f"const NL: u16 = {self.NL};", f"const FULL: u16 = {self.full_mask};", f"const LF: u16 = {self.LF};",
             f"const SF: u16 = {self.SF};", f"const KB: i16 = {KB};"]
        n = len(self.segs)
        arr = lambda i: f"[{n}]u16{{ " + ", ".join(str(s[i]) for s in self.segs) + " }"
        o.append(f"const FILL = .{{ .GW = {GW}, .WIN = {WIN}, .RING = {RING}, .W_ROWS = {W_ROWS}, .NSEG = {n}, .seg_r0 = {arr(0)}, .seg_r1 = {arr(1)}, "
                 f".seg_n = {arr(2)} }};")
        o.append("const POLY = .{ " + ", ".join(f".c{i} = @as(f32, {c * 2.0 ** PS!r})" for i, c in enumerate(POLY)) + " };")
        from models.gptoss20b.gen import rope_consts
        o.append("const ROPE = .{ " + ", ".join(f".{k} = @as(f32, {v})" for k, v in rope_consts.CONSTS.items()) + " };")
        return o

    def _chain(self, k: int, r: int) -> str:
        back = self.lc if r == S_ROW else self.ret
        return csl_struct(dict(on=True, c_in=self.tc[(k + 1) % 2], c_out=self.tc[k % 2] if k else back))

    NO_CHAIN = csl_struct(dict(on=False, c_in=0, c_out=0))

    def _tile(self, u: int, k: int, r: int, csl_dir: str, xy: str, mem: str) -> str:
        res = self.res
        rd = lambda coll, o: csl_struct(dict(coll.positions[o].cfg, var_n=True))
        mc = lambda n, col, send: csl_struct(dict(is_reduce=False, n=n, send=send, recv=not send, c=col, var_n=True))
        fixed = lambda coll, o: csl_struct(coll.positions[o].cfg)
        at_root = u == (S_COL if r == S_ROW else A_COL[SLICE_AT[r]])
        ch = self._chain(k, r) if at_root else self.NO_CHAIN
        head = f"@set_tile_code({xy}, \"{csl_dir}/" + ("softmax" if r == S_ROW else "cache") + f".csl\", .{{ .memcpy_params = {mem}, .LOOP = LOOP, .NL = NL, .SF = SF, "
        if r == S_ROW:
            a = dict(s_rd=rd(self.srd, r), p_mc=mc(self.pmc.info["n_words"], self.pc, True), l_rd=fixed(self.lrd, u), ch=ch)
            extra, rs = ".KB = KB, .poly = POLY, ", res["softmax"]
        else:
            c = SLICE_AT[r]
            a = dict(q_mc=csl_struct(dict(is_reduce=False, n=QW, send=False, recv=True, c=self.qt[c])), s_rd=rd(self.srd, r),
                     p_mc=mc(self.pmc.info["n_words"], self.pc, False), a_rd=fixed(self.ard[c], u), ch=ch)
            extra, rs = f".FULL = FULL, .LF = LF, .fl_par = FILL, .t_work = {self.t_work}, ", res["cache"]
        return head + extra + ", ".join(f".{n} = {v}, .{n}_res = {csl_struct(rs[n])}" for n, v in a.items()) + " });"

    def _band_tile(self, u: int, csl_dir: str, xy: str, mem: str) -> str:
        role = band_role(u)
        i = role["up"]
        out = self.qt[role["slice"]] if role["kind"] == 2 else self.chain[i % 2]
        c = dict(down=self.down, up=self.up, ch_in=self.chain[(i + 1) % 2], ch_out=out, ret=self.ret, l=self.lc)
        return (f"@set_tile_code({xy}, \"{csl_dir}/band.csl\", .{{ .memcpy_params = {mem}, .LOOP = LOOP, .NL = NL, .SINK = {SINK!r}, .L_MAX = {L_MAX!r}, .rope_c = ROPE, "
                f".role = {csl_struct(role)}, .c = {csl_struct(c)}, .res = {csl_struct(self.res['band'])} }});")

    def kclasses(self) -> List[Tuple[List[int], int]]:
        """Page rows with equal routes and parameters: (members, representative)."""
        by: Dict[tuple, List[int]] = {}
        for k in range(self.R):
            by.setdefault((k == 0, k % 2, k == self.R - 1), []).append(k)
        for ks in by.values():                                # the claim is checked, not assumed
            for k in ks[1:]:
                for r in range(PR):
                    for u in range(GW):
                        assert self.routes.at[(u, 1 + PR * k + r)] == self.routes.at[(u, 1 + PR * ks[0] + r)]
        return [(ks, ks[0]) for ks in by.values()]

    def body(self, csl_dir: str, groups: List[int], y_band: int, at=HERE, name="GX") -> List[str]:
        """Tile code and routes of the band row and the pool for the groups at x offsets `groups` (band row y = y_band), in the block placed at `at`."""
        mem = "memcpy.get_params({x})"
        o = [f"  const {name} = [{len(groups)}]u16{{ " + ", ".join(at.x(g) for g in groups) + " };",
             f"  for (@range(u16, {len(groups)})) |g| {{", f"    const gx = {name}[g];"]
        cfg = lambda x, y, routes: [f"@set_color_config({x}, {y}, @get_color({c}), {csl_route(at.route(rt))});" for c, rt in sorted(routes.items())]
        for u in range(GW):
            x = f"gx + {u}"
            o.append("    " + self._band_tile(u, csl_dir, f"{x}, {at.y(y_band)}", mem.format(x=x)))
            o += ["    " + s for s in cfg(x, at.y(y_band), self.routes.at.get((u, 0), {}))]
        for ks, k0 in self.kclasses():
            step = ks[1] - ks[0] if len(ks) > 1 else 1
            assert ks == list(range(ks[0], ks[-1] + 1, step))
            o.append(f"    for (@range(u16, {ks[0]}, {ks[-1] + 1}, {step})) |k| {{")
            for r in range(PR):
                o.append(f"      {{ const y = {at.y(f'{y_band + 1 + r} + 5 * k')};")
                for u in range(GW):
                    x = f"gx + {u}"
                    o.append("      " + self._tile(u, k0, r, csl_dir, f"{x}, y", mem.format(x=x)))
                    o += ["      " + s for s in cfg(x, "y", self.routes.at[(u, 1 + PR * k0 + r)])]
                o.append("      }")
            o.append("    }")
        return o + ["  }"]

    def to_json(self):
        return dict(R=self.R, links=[self.down, self.up], kinds=self.kinds, segs=self.segs, model=self.model, SF=self.SF, positions=self.positions,
                    check=self.check, colors=self.reg.table())


def plan_from_json(d: dict) -> PoolPlan:
    return PoolPlan(d["R"], d["kinds"], d["segs"], d["model"], tuple(d["links"]))


def test_layout(p: PoolPlan, csl_dir: str) -> str:
    """One group with a feeder row: y = 0 feeders, y = 1 band, y = 2 .. pool."""
    RH = 2 + PR * p.R
    o = [f"// GENERATED by models/gptoss20b/gen/pool.py: {p.to_json()}", "const LOOP: bool = false;", *p.header(),
         f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {GW}, .height = {RH} }});", "layout {",
         f"  @set_rectangle({GW}, {RH});", f"  for (@range(u16, {GW})) |x| {{",
         f"    @set_tile_code(x, 0, \"{csl_dir}/feeder.csl\", .{{ .memcpy_params = memcpy.get_params(x), .NL = NL, "
         f".c = .{{ .down = {p.down}, .up = {p.up} }} }});",
         "  }"]
    o += p.body(csl_dir, [0], 1)
    o += [f"  for (@range(u16, {GW})) |x| {{",              # the links, one hop
          f"    @set_color_config(x, 0, @get_color({p.down}), {csl_route(Route('RAMP', ('SOUTH',)))});",
          f"    @set_color_config(x, 1, @get_color({p.down}), {csl_route(Route('NORTH', ('RAMP',)))});",
          f"    @set_color_config(x, 1, @get_color({p.up}), {csl_route(Route('RAMP', ('NORTH',)))});",
          f"    @set_color_config(x, 0, @get_color({p.up}), {csl_route(Route('SOUTH', ('RAMP',)))});", "  }"]
    for name, ty in (("w", "[*]u16"), ("ctl", "[*]u32"), ("c32", "[*]f32"), ("dbg", "[*]f32"), ("stats", "[*]u32"), ("vin", "[*]u32"), ("vout", "[*]u32")):
        o.append(f"  @export_name(\"{name}\", {ty}, true);")
    return "\n".join(o + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--R", type=int, required=True)
    a.add_argument("--kinds", default="wf")
    a.add_argument("--segs", required=True)
    a.add_argument("--model", default="SIM", choices=["SIM", "CS3"])
    a.add_argument("--out", required=True)
    a.add_argument("--compile", action="store_true")
    a = a.parse_args()
    p = PoolPlan(a.R, a.kinds, [tuple(int(v) for v in s.split(":")) for s in a.segs.split(",")], a.model)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(test_layout(p, os.path.relpath(ROOT / "models/gptoss20b/csl", d)))
    (d / "plan.json").write_text(json.dumps(p.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, SF=p.SF, positions=p.positions, **p.check)))
    if a.compile:
        cmd = ["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={GW + 7},{2 + PR * p.R + 2}", "--fabric-offsets=4,1",
               "--memcpy", "--channels=1", "-o", f"{a.out}/out"]
        sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
