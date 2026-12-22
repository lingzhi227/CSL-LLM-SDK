#!/usr/bin/env python3
"""The whole wafer: four regions in a ring, hand-offs, token link (docs/design.md sections 2 and 7).

    python3 models/deepseek_v2_lite/gen/wafer.py --out hw/deepseek_v2_lite --no-prof    # production (tools/build.sh): 27 layers, 163,840 positions
    python3 models/deepseek_v2_lite/gen/wafer.py --W 32 --H 8 --blocks em,m,m,mh --vc 20 --out build/ring-32 --compile    # simulator

 region 0 (top left)      region 1 (top right)        top regions are mirrored north-south: their pools lie to the north,
 region 3 (bottom left)   region 2 (bottom right)     row 0 of every region lies at the seam in the middle

Hand-offs, 5 f32 per stream PE, one path each, routers only:
  0 -> 1 and 2 -> 3   along the stream PE's own row (all rows in parallel)
  1 -> 2              stream PE i of region 1 -> i of region 2: out along its row to a column of its own, over the seam, back along the
                      mirrored row. Rows farther from the seam use columns farther from the stream column, so the paths nest and one
                      color carries many of them; --nv colors share the columns out (shorter detours).
The router PEs hand one word on the same way (positions to go back, csl/router.csl), on paths of their own along the mid row.
Token link: region 3's router PE straight up its stream column to region 0's.
Lookup column (csl/lookup.csl): the first margin column east of region 0's cells, from the mid row on away from the seam; questions go there by a router multicast along the mid row,
answers come back from PE to PE and then along the mid row to the router PE.
Every path is traced through the generated routes, together with all routes of the regions on the PEs it crosses.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import ResourceError, Route, csl_route     # noqa: E402
from framework.gen.emit import Place                                      # noqa: E402
from models.deepseek_v2_lite.gen.region import RegionPlan, parse_segs     # noqa: E402
from models.deepseek_v2_lite.gen.shape import Shape                       # noqa: E402

# fill order of the pool, from plan/fill_plan.py: 164,372 positions
SEGS = ((0, 1, 164, 213, 1), (0, 1, 140, 164, 1), (0, 1, 213, 237, 1), (0, 1, 116, 140, 1), (0, 1, 237, 261, 1), (1, 2, 116, 261, 1), (0, 2, 116, 261, 1),
        (0, 2, 92, 116, 2), (0, 2, 261, 285, 2), (2, 3, 92, 285, 2), (0, 3, 68, 92, 2), (0, 3, 285, 309, 2), (0, 3, 68, 309, 1), (3, 4, 68, 309, 3),
        (0, 4, 44, 68, 3), (0, 4, 309, 333, 3), (0, 4, 44, 333, 2), (0, 4, 20, 44, 5), (0, 4, 333, 357, 5), (0, 4, 20, 357, 6), (0, 4, 0, 20, 11),
        (0, 4, 357, 377, 11), (0, 4, 0, 377, 98))
PRODUCTION = dict(W=352, H=410, blocks=("e" + 7 * "am", 7 * "am", 7 * "am", 6 * "am" + "h"), model="CS3", shape=(37, 5), R=4, segs=SEGS, vc=291, nv=2, look=(80, 2048), margin=12)


@dataclass(frozen=True)
class Lookup:
    n: int                       # PEs
    size: int                    # tokens per PE
    down: int                    # colors
    up: Tuple[int, int]


class WaferPlan:
    def __init__(self, W, H, blocks, model="SIM", shape=(37, 5), R=0, segs=(), vc=0, nv=2, look=(0, 0), margin=0, prof=True):
        self.args = dict(W=W, H=H, blocks=list(blocks), model=model, shape=list(shape), R=R, segs=segs, vc=vc, nv=nv, look=list(look), margin=margin, prof=prof)
        self.regions = [RegionPlan(W, H, b, model, Shape(*shape), R if "a" in b else 0, tuple(map(tuple, segs)) if "a" in b else (), vc if b[0] == "e" or b[-1] == "h" else 0, True, margin, prof=prof)
                        for b in blocks]
        r = self.regions
        assert r[0].emb and r[3].head and len(r) == 4
        shared = lambda p: {k: v for k, v in p.reg.table().items() if k != "max.reduce.seg" and k != "max.reduce.lead"}
        assert all(shared(p) == shared(r[0]) for p in r), "the regions disagree on a color"
        self.TH = r[0].TH
        self.width, self.height = 2 * r[0].RW, 2 * self.TH
        self.at = [Place(0, 0, self.TH, True), Place(r[0].RW, 0, self.TH, True), Place(r[0].RW, self.TH, self.TH, False),
                   Place(0, self.TH, self.TH, False)]
        used = set().union(*(set(p.reg.used()) for p in r))
        free = [c for c in range(20) if c not in used]
        need = 2 + nv + (3 if look[0] else 0)
        if len(free) < need:
            raise ResourceError(f"hand-offs and lookup need {need} colors, free: {free}")
        self.ch, self.ct, self.cv = free[0], free[1], tuple(free[2:2 + nv])
        self.look = Lookup(*look, free[2 + nv], tuple(free[3 + nv:5 + nv])) if look[0] else None
        if self.look and (not margin or r[0].YC + self.look.n > r[0].RH):
            raise ResourceError(f"the lookup column has {r[0].RH - r[0].YC} PEs in a margin of {margin} columns")
        self.vcol = self._columns()
        self._verify()

    def _columns(self) -> List[int]:
        """Column (local x) of the vertical part of row y's path, 1 -> 2: nearest free columns first, per color, both sides of XC."""
        p, nv = self.regions[1], len(self.cv)
        east, west = list(range(p.XC + 1, p.RW)), list(range(p.XC - 1, -1, -1))
        order = [c for pair in zip(east, west) for c in pair] + (east[len(west):] or west[len(east):])
        assert (p.RH + nv - 1) // nv <= len(order), "not enough columns for the hand-off paths"
        return [order[y // nv] for y in range(p.RH)]

    # ---- paths as (wafer x, y, color, route) ----
    def _path(self, pts: List[Tuple[int, int]], color: int):
        """Routes of a path through the given corner points (straight segments)."""
        cells = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            dx, dy = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
            assert (dx == 0) != (dy == 0) or a == b
            while cells[-1] != b:
                cells.append((cells[-1][0] + dx, cells[-1][1] + dy))
        name = {(1, 0): "EAST", (-1, 0): "WEST", (0, 1): "SOUTH", (0, -1): "NORTH"}
        back = {"EAST": "WEST", "WEST": "EAST", "SOUTH": "NORTH", "NORTH": "SOUTH"}
        step = [name[(q[0] - c[0], q[1] - c[1])] for c, q in zip(cells, cells[1:])]
        for i, c in enumerate(cells):
            yield c, color, Route("RAMP" if i == 0 else back[step[i - 1]], ("RAMP",) if i == len(cells) - 1 else (step[i],))

    def paths(self):
        r, at = self.regions, self.at
        for a, b in ((0, 1), (2, 3)):
            for y in range(r[0].RH):                          # (the mid row: the router PE's word)
                yield f"h {a}->{b}", self._path([at[a].xy(r[a].XC, y), at[b].xy(r[b].XC, y)], self.ch)
        for y, c in enumerate(self.vcol):
            yield "h 1->2", self._path([at[1].xy(r[1].XC, y), at[1].xy(c, y), at[2].xy(c, y), at[2].xy(r[2].XC, y)], self.cv[y % len(self.cv)])
        yield "token", self._path([at[3].xy(r[3].XC, r[3].YC), at[0].xy(r[0].XC, r[0].YC)], self.ct)
        if self.look:
            xy, rt, L, p = at[0].xy, at[0].route, self.look, r[0]
            xl = p.look_x
            path = [(xy(x, p.YC), L.down, rt(Route("RAMP" if x == p.XC else "WEST", ("EAST",)))) for x in range(p.XC, xl)]
            for k in range(L.n):
                path.append((xy(xl, p.YC + k), L.down, rt(Route("WEST" if k == 0 else "NORTH", ("RAMP",) + (("SOUTH",) if k < L.n - 1 else ())))))
            yield "question", path
            yield "answer", self._path([xy(xl, p.YC), xy(p.XC, p.YC)], L.up[0])
            for k in range(1, L.n):
                yield "answer", self._path([xy(xl, p.YC + k), xy(xl, p.YC + k - 1)], L.up[k % 2])

    def _verify(self):
        """No PE gets two of these routes on one color; path lengths. (The colors are free in every region, so they cannot meet a
        region's own routes.)"""
        seen: Dict[Tuple[int, int, int], str] = {}
        self.hops: Dict[str, int] = {}
        for name, path in self.paths():
            n = 0
            for (x, y), c, _ in path:
                if (x, y, c) in seen:
                    raise ResourceError(f"{name}: color {c} at ({x}, {y}) already carries {seen[(x, y, c)]}")
                seen[(x, y, c)] = name
                n += 1
            self.hops[name] = max(self.hops.get(name, 0), n - 1)
        self.n_routes = len(seen)

    # ---- layout ----
    def _handoff_text(self) -> List[str]:
        """The same paths as loops (the tracer above and this text are compared in tests/check_wafer.py)."""
        r, at, o = self.regions, self.at, []
        one = lambda x, y, c, rx, tx: f"@set_color_config({x}, {y}, @get_color({c}), {csl_route(Route(rx, (tx,)))});"
        o += [f"  const VX = [{r[0].RH}]u16{{ " + ", ".join(map(str, self.vcol)) + " };"]
        for a, b in ((0, 1), (2, 3)):                         # along the rows
            xa, xb = at[a].x0 + r[a].XC, at[b].x0 + r[b].XC
            d, bk = ("EAST", "WEST") if xb > xa else ("WEST", "EAST")
            lo, hi = min(xa, xb), max(xa, xb)
            o += [f"  for (@range(u16, {r[0].RH})) |i| {{", f"    const y = {at[a].y('i')};",
                  "    " + one(xa, "y", self.ch, "RAMP", d), f"    for (@range(u16, {lo + 1}, {hi}, 1)) |x| {{ {one('x', 'y', self.ch, bk, d)} }}",
                  "    " + one(xb, "y", self.ch, bk, "RAMP"), "  }"]
        x0, xc, nv = at[1].x0, at[1].x0 + r[1].XC, len(self.cv)  # 1 -> 2, over the seam
        o += [f"  const CV = [{nv}]u16{{ " + ", ".join(map(str, self.cv)) + " };"]
        for east in (True, False):
            idx = [y for y, c in enumerate(self.vcol) if (c > r[1].XC) == east]
            if not idx:
                continue
            out, back = ("EAST", "WEST") if east else ("WEST", "EAST")
            o += [f"  const VI{'E' if east else 'W'} = [{len(idx)}]u16{{ " + ", ".join(map(str, idx)) + " };",
                  f"  for (@range(u16, {len(idx)})) |n| {{", f"    const i = VI{'E' if east else 'W'}[n]; const c = CV[i % {nv}];",
                  f"    const xv = {x0} + VX[i]; const y1 = {at[1].y('i')}; const y2 = {at[2].y('i')};",
                  "    " + one(xc, "y1", "c", "RAMP", out)]
            o += [f"    for (@range(u16, {xc + 1 if east else 'xv + 1'}, {'xv' if east else xc}, 1)) |x| {{ "
                  f"{one('x', 'y1', 'c', back, out)} {one('x', 'y2', 'c', out, back)} }}",
                  "    " + one("xv", "y1", "c", back, "SOUTH"),
                  f"    for (@range(u16, y1 + 1, y2, 1)) |y| {{ {one('xv', 'y', 'c', 'NORTH', 'SOUTH')} }}",
                  "    " + one("xv", "y2", "c", "NORTH", back), "    " + one(xc, "y2", "c", out, "RAMP"), "  }"]
        xt, ya, yb = at[3].x0 + r[3].XC, at[3].xy(0, r[3].YC)[1], at[0].xy(0, r[0].YC)[1]
        o += ["  " + one(xt, ya, self.ct, "RAMP", "NORTH"), f"  for (@range(u16, {yb + 1}, {ya}, 1)) |y| {{ {one(xt, 'y', self.ct, 'SOUTH', 'NORTH')} }}",
              "  " + one(xt, yb, self.ct, "SOUTH", "RAMP")]
        if self.look:                                          # region 0 is mirrored: away from the seam is NORTH on the wafer
            L, p, g = self.look, r[0], at[0]
            rt = lambda route: csl_route(g.route(route))
            cfg = lambda x, y, c, route: f"@set_color_config({x}, {y}, @get_color({c}), {rt(route)});"
            xl, xc, yc, n = g.x(p.look_x), g.x(p.XC), g.y(p.YC), L.n
            o += ["  " + cfg(xc, yc, L.down, Route("RAMP", ("EAST",))) + " " + cfg(xc, yc, L.up[0], Route("EAST", ("RAMP",))),
                  f"  for (@range(u16, {p.XC + 1}, {p.look_x}, 1)) |x| {{ {cfg(g.x('x'), yc, L.down, Route('WEST', ('EAST',)))} {cfg(g.x('x'), yc, L.up[0], Route('EAST', ('WEST',)))} }}",
                  "  " + cfg(xl, yc, L.down, Route("WEST", ("RAMP", "SOUTH") if n > 1 else ("RAMP",))) + " " + cfg(xl, yc, L.up[0], Route("RAMP", ("WEST",)))]
            y = g.y(f"{p.YC} + k")
            if n > 1:
                o += [f"  for (@range(u16, 1, {n - 1}, 1)) |k| {{ {cfg(xl, y, L.down, Route('NORTH', ('RAMP', 'SOUTH')))} }}",
                      f"  for (@range(u16, {n - 1}, {n}, 1)) |k| {{ {cfg(xl, y, L.down, Route('NORTH', ('RAMP',)))} }}",
                      f"  for (@range(u16, 1, {n}, 1)) |k| {{ {cfg(xl, y, 'LU[k % 2]', Route('RAMP', ('NORTH',)))} }}",
                      f"  for (@range(u16, {n - 1})) |k| {{ {cfg(xl, y, 'LU[(k + 1) % 2]', Route('SOUTH', ('RAMP',)))} }}"]
        return o

    def _router_handoff(self, k: int, ho: dict, YC: int) -> dict:
        """The router PE's hand-off: as the stream PEs' of region k, with its own row's color over the seam."""
        c = self.cv[YC % len(self.cv)]
        return dict(ho, c_out=c if k == 1 else ho["c_out"], c_in=c if k == 2 else ho["c_in"])

    def layout(self, csl_dir: str, handoff=True) -> str:
        """handoff = False: without the hand-off routes, for tools that only look at programs (framework/tools/mini_link.py)."""
        r = self.regions
        o = [f"// GENERATED by models/deepseek_v2_lite/gen/wafer.py: {self.args}. Do not edit.",
             f"// hand-off colors: rows {self.ch}, over the seam {self.cv}, token {self.ct}; longest paths {self.hops}", "", *r[3].header(), r[0].seam_array(self.cv),
             *([f"const LU = [2]u16{{ {self.look.up[0]}, {self.look.up[1]} }};                 // colors of the lookup column's answers"] if self.look else []),
             *RegionPlan.frame(self.width, self.height)]
        for k, (p, at) in enumerate(zip(r, self.at)):
            ho = dict(recv=k > 0, c_in=0, send=k < 3, c_out=0)
            if k in (1, 3): ho["c_in"] = self.ch
            if k in (0, 2): ho["c_out"] = self.ch
            seam = "c_out" if k == 1 else "c_in" if k == 2 else None
            o += p.body(csl_dir, at, ho, self.ct if k in (0, 3) else None, seam, self._router_handoff(k, ho, p.YC), self.look if k == 0 else None)
        return "\n".join(o + (self._handoff_text() if handoff else []) + RegionPlan.tail()) + "\n"

    def to_json(self):
        return dict(self.args, width=self.width, height=self.height, hops=self.hops, colors=dict(rows=self.ch, token=self.ct, seam=self.cv, look=[self.look.down, *self.look.up] if self.look else []),
                    regions=[p.to_json() for p in self.regions])


def plan_from_json(d: dict) -> WaferPlan:
    return WaferPlan(**{k: d[k] for k in ("W", "H", "blocks", "model", "shape", "R", "segs", "vc", "nv", "look", "margin", "prof") if k in d})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--W", type=int)
    a.add_argument("--H", type=int)
    a.add_argument("--blocks", help="the four regions' blocks, comma separated")
    a.add_argument("--nl", type=int, default=2)
    a.add_argument("--nr", type=int, default=1)
    a.add_argument("--margin", type=int, default=0)
    a.add_argument("--R", type=int, default=0)
    a.add_argument("--segs", default="")
    a.add_argument("--vc", type=int, default=0)
    a.add_argument("--nv", type=int, default=2, help="colors of the hand-off over the seam")
    a.add_argument("--look", default="0:0", help="lookup column: PEs:tokens per PE")
    a.add_argument("--model", default="SIM", choices=["SIM", "CS3"])
    a.add_argument("--no-prof", action="store_true", help="no time stamps: about 200 cycles less per MLP block")
    a.add_argument("--out", required=True)
    a.add_argument("--compile", action="store_true")
    a.add_argument("--channels", type=int, default=1)
    a = a.parse_args()
    if a.W:
        p = WaferPlan(a.W, a.H, tuple(a.blocks.split(",")), a.model, (a.nl, a.nr), a.R, parse_segs(a.segs), a.vc, a.nv, tuple(int(v) for v in a.look.split(":")), a.margin, not a.no_prof)
    else:
        p = WaferPlan(**PRODUCTION, prof=not a.no_prof)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(p.layout(os.path.relpath(ROOT / "models/deepseek_v2_lite/csl", d)))
    (d / "programs.csl").write_text(p.layout(os.path.relpath(ROOT / "models/deepseek_v2_lite/csl", d), False))
    (d / "plan.json").write_text(json.dumps(p.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, width=p.width, height=p.height, longest_paths=p.hops, handoff_routes=p.n_routes,
                          positions=p.regions[0].pool.positions if p.regions[0].pool else 0)))
    if a.compile:
        cmd = ["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={p.width + 7},{p.height + 2}", "--fabric-offsets=4,1", "--memcpy",
               f"--channels={a.channels}", "-o", f"{a.out}/out"]
        sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
