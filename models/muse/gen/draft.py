#!/usr/bin/env python3
"""The drafter beside regions 1 ..: geometry, collectives over the tall columns, colors, resources, layout text (docs/drafter.md sections 3, 5 and 7).

    python3 models/muse/gen/draft.py --prod --out build/d-prod                                 the production shape alone (link check, ELF count)
    python3 models/muse/gen/draft.py --out build/dt [--compile]                                a small one with feeders, for the simulator (tests/test_draft.py)

Local coordinates: x = 0 lane PEs, 1 .. cells, XR row PEs (and the centre PE), .. cells, XA .. attention PEs; y = 0 the first row of strip 1, over strips, pools and mid rows down to the last strip.
Every line of a column runs over all its rows; the rows between that have no part of it are passed by the routers (framework expand_skips).

  cm  column multicast   mid PE -> cells          rm  row multicast   row PE -> cells           nr  sums of squares along the mid row -> centre PE       ao  row PE -> attention PEs
  cr  column reduce      cells -> mid PE          rr  row reduce      lane PE, cells -> row PE                                                             ai  attention PEs -> row PE, a chain
  xr  maximum of the scores along the row PEs' column -> centre PE       tr  commands and norm factors, a tree from the centre PE: row PEs' column, mid row, lane PEs' column
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, PEResources, Region, Route, best_segment, column_multicast, column_reduce, csl_route, csl_struct, csl_value, expand_skips,    # noqa: E402
                                       multicast_resources, reduce_resources, row_multicast, row_reduce)
from framework.gen.emit import HERE, Place, Placed, RouteMap, check_routes, runs           # noqa: E402
from models.muse.gen import draft_attention as da, rope_consts                             # noqa: E402
from models.muse.gen.draft_shape import PROD, PROD_PLACES, DraftShape, Places, cell_size, places      # noqa: E402

# Colors. Where the lines of the columns cross the pools only 7 .. 17 are free; the lanes of the regions (9) and the bus (12, 13) end in the lane PEs; 6 is kept for the results' way in the last columns.
COLORS = {"cm": (7,), "cr.seg": (8, 10), "cr.lead": (11, 14), "xr.seg": (7, 8), "xr.lead": (10, 11), "tr": (15,),
          "rr.seg": (0, 1), "rr.lead": (2, 3), "rm": (4,), "nr.seg": (0, 1), "nr.lead": (2, 3), "ao": (5,), "ai.seg": (18, 19)}
LANE, BUS = 9, (12, 13)                          # gen/wafer.LANE, gen/front.Front.BUS
CMD = 3                                          # words of a command
BLOCK = 6                                        # words of an answer


class Table:
    """stands for the framework's ColorRegistry: the colors are fixed above"""
    @staticmethod
    def alloc(name, count=1, switchable=False, scope=None): return COLORS[name][:count]


class DraftPlan:
    """slots: positions per attention PE (A x slots is the window of context); ring: packets that a lane PE keeps; debug: the PEs keep intermediate sums for the host; seg: lengths of the reduces' segments {line: length}, where the cost model's choice is not wanted (small shapes: chains)"""

    def __init__(self, shape: DraftShape = PROD, where: Places = PROD_PLACES, model="CS3", slots=43, ring=32, debug=False, lane=LANE, seg=None):
        s = self.s = shape
        self.where, self.model, self.slots, self.ring, self.debug, self.lane, self.seg = where, model, slots, ring, debug, lane, dict(seg or {})
        self.att = da.HeadPlan(s.hr, s.A, slots, s.NL, s.PM, model)
        m = {"SIM": SIM, "CS3": CS3}[model]
        self.TH, self.TW = where.height, s.width
        self.row_y = [where.y(*s.strip(R)) for R in range(s.rows)]                     # row R -> y
        self.YM = where.y(s.mid, None)
        self.cell_x = [s.xj(j) for j in range(s.W)]
        act = [R for R in range(s.rows) if s.head(R)]
        self.act_y = [self.row_y[R] for R in act]
        rows, cx = tuple(sorted(self.row_y)), tuple(self.cell_x)
        part = sorted(self.row_y + [self.YM])                                          # rows with a part in a column line
        skip = [y for y in range(self.TH) if y not in set(part)]
        R1 = Region(0, 0, 1, len(part)); Rt = Region(0, 0, self.TW, self.TH)
        root = part.index(self.YM)
        arm = max(root, len(part) - 1 - root)
        tall = lambda c: expand_skips(c, skip, Rt)
        self.n = dict(cr=64 * s.PM, cm=33 * s.PM, rr=64 * s.PM, rm=17 * 2 * s.PM, nr=s.PM, xr=s.PM - 1, ao=12 * s.PM * 2 + 3 * s.PM, ai=9 * s.PM, tr=max(CMD, (2 * s.NL + 2) * s.PM))
        n, t = self.n, Table
        seg = lambda name, a, k: self.seg.get(name) or best_segment(a, k, m)
        Rr, Rm, Ra = Region(0, 0, s.W + 2, self.TH), Region(1, 0, s.W + 1, self.TH), Region(s.XR, 0, s.width - s.XR, self.TH)
        east = list(range(1, s.W // 2 + 1))                                            # the cells between the row PE and the attention PEs
        mid = (self.YM,)
        chain = Region(0, 0, s.A + 1, self.TH)
        self.lines = {p.name: p for p in (
            Placed("cm", tall(column_multicast(R1, t, n["cm"], "cm", root=root, model=m)), cx),
            Placed("cr", tall(column_reduce(R1, t, n["cr"], seg("cr", arm, 64 * s.PM), "cr", root=root, model=m, root_owns=False)), cx),
            Placed("xr", tall(column_reduce(R1, t, n["xr"], seg("xr", arm, n["xr"]), "xr", root=root, model=m, root_owns=True)), (s.XR,), var_n=False),
            Placed("rr", row_reduce(Rr, t, n["rr"], seg("rr", s.W // 2 + 1, 48 * s.PM), "rr", root=s.XR, model=m, root_owns=False), rows),
            Placed("rm", row_multicast(Rm, t, n["rm"], "rm", root=s.XR - 1, model=m), rows),
            Placed("nr", row_reduce(Rm, t, n["nr"], seg("nr", s.W // 2 + 1, s.PM), "nr", root=s.XR - 1, model=m, root_owns=False), mid, var_n=False),
            Placed("ao", expand_skips(row_multicast(chain, t, n["ao"], "ao", root=0, model=m), east, Ra), tuple(sorted(self.act_y))),
            Placed("ai", expand_skips(row_reduce(chain, t, n["ai"], None, "ai", root=0, model=m, root_owns=False), east, Ra), tuple(sorted(self.act_y))))}
        self.check = check_routes(list(self.lines.values()))
        self.map = self._tree()
        self._resources()

    # ---- streams that are not lines: the command's tree, the lanes' ends, the bus
    def _tree(self) -> RouteMap:
        s, m, c, YM, XR = self.s, RouteMap(), COLORS["tr"][0], self.YM, self.s.XR
        last = self.TH - 1
        rows = set(self.row_y)
        ramp = lambda y: ("RAMP",) if y in rows else ()
        for x in (0, XR):                                                              # the lane PEs' and the row PEs' columns
            for y in range(self.TH):
                if y == YM: continue
                rx, on = ("SOUTH", "NORTH" if y > 0 else None) if y < YM else ("NORTH", "SOUTH" if y < last else None)
                m.add(x, y, c, Route(rx, ramp(y) + ((on,) if on else ())), "command")
        for x in range(1, s.W + 2):                                                    # the mid row
            if x == XR: continue
            rx, on = ("EAST", "WEST") if x < XR else ("WEST", "EAST" if x < s.W + 1 else None)
            m.add(x, YM, c, Route(rx, ("RAMP",) + ((on,) if on else ())), "command")
        m.add(0, YM, c, Route("EAST", ("NORTH", "SOUTH")), "command")
        m.add(XR, YM, c, Route("RAMP", ("NORTH", "SOUTH", "WEST", "EAST")), "command")
        for y in self.row_y: m.add(0, y, self.lane, Route("WEST", ("RAMP",)), "lane")
        assert not self.where.strips[0][1], "strip 1 is mirrored: its row 0 is not at the seam to region 0"
        for i in range(s.H):
            y = self.where.y(1, i)
            m.add(0, y, BUS[i % 2], Route("NORTH", ("RAMP",)), "bus in")
            if i + 1 < s.H: m.add(0, y, BUS[(i + 1) % 2], Route("RAMP", ("SOUTH",)), "bus out")
        m.add(0, self.where.y(1, None), BUS[s.H // 2 % 2], Route("NORTH", ("SOUTH",)), "bus past the mid row")
        for p in self.lines.values():
            for xy, col, _ in p.routes(): assert col not in m.at.get(xy, {}), (p.name, xy, col)
        return m

    def all_routes(self):
        """((x, y), color, route), local"""
        for p in self.lines.values(): yield from p.routes()
        for xy, d in self.map.at.items():
            for c, r in d.items(): yield xy, c, r

    def _resources(self):
        mc, rd = multicast_resources, reduce_resources
        r = PEResources()
        self.res = dict(cell=dict(cm=mc(r, "cm", send=False), cr=rd(r, "cr"), rm=mc(r, "rm", send=False), rr=rd(r, "rr")))
        for k in ("cr", "rr"): self.res["cell"][k]["ut2"] = r.ut(k + ".2")                # for a leader's or a root's second stream (csl/lib/reduce_stream.csl)
        r = PEResources()
        self.res["mid"] = dict(cr=rd(r, "cr", out=False), cm=mc(r, "cm", recv=False), nr=rd(r, "nr"), tr=mc(r, "tr", send=False))
        for k in ("cr", "nr"): self.res["mid"][k]["ut2"] = r.ut(k + ".2")
        r = PEResources()
        self.res["ctl"] = dict(nr=rd(r, "nr", out=False), xr=rd(r, "xr", out=False), tr=mc(r, "tr", recv=False))
        self.io_res = dict(iq=r.iq("cmd"), ut=r.ut("cmd"), t=r.task("cmd"), oq=r.oq("dr"), ut_dr=r.ut("dr"), t_dr=r.task("dr"))
        self.res["ctl"]["nr"]["ut2"] = self.io_res["ut"]                                    # (no sums are awaited while a command is)
        r = PEResources()
        self.res["row"] = dict(rr=rd(r, "rr", out=False), rm=mc(r, "rm", recv=False), tr=mc(r, "tr", send=False), xr=rd(r, "xr"), ao=mc(r, "ao", recv=False), ai=rd(r, "ai", acc=False, out=False))
        self.res["row"]["rr"]["ut2"] = self.res["row"]["ai"]["ut"]                          # (the cells' sums are not awaited while the attention PEs' are)
        r = PEResources()
        self.res["lane"] = dict(rr=rd(r, "rr", acc=False, fwd=False), tr=mc(r, "tr", send=False))
        self.lane_res = dict(iq=r.iq("lane"), ut=r.ut("lane"), t=r.task("lane"))
        self.bus_res = dict(iq=r.iq("bus"), oq=r.oq("bus"), ut=r.ut("bus"), t=r.task("bus"))

    # ---- layout text ----
    EXPORTS = (("w", "[*]u16"), ("c32", "[*]f32"), ("kv", "[*]f16"), ("dbg", "[*]f32"), ("stats", "[*]u32"))

    def header(self):
        o = [p.cfg_arrays().replace("const ", "const d_") for p in self.lines.values()]
        o += [f"const d_{role}_{k} = {csl_struct(d)};" for role, rs in self.res.items() for k, d in rs.items()]
        o += self.att.header() + ["const d_rope = .{ " + ", ".join(f".{k} = @as(f32, {v})" for k, v in rope_consts.CONSTS.items()) + " };"]
        return o + [f"const d_tr_{k} = .{{ .is_reduce = false, .n = {self.n['tr']}, .send = {csl_value(k == 'send')}, .recv = {csl_value(k == 'recv')}, .c = {COLORS['tr'][0]}, .var_n = true }};" for k in ("send", "recv")]

    def cfg(self, name, o): return self.lines[name].cfg(o).replace(f" {name}_", f" d_{name}_")
    def stream(self, name, root): return f"d_{name}_{'send' if root else 'recv'}"

    def tile(self, d, at: Place, prog, role, args, extra="", x="x", y="y"):
        a = ", ".join(f".{k} = {v}, .{k}_res = d_{role}_{k}" for k, v in args.items())
        return f"@set_tile_code({at.x(x)}, {at.y(y)}, \"{d}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}), {a}{extra} }});"

    def idle(self, d, at, x="x", y="y"): return f"@set_tile_code({at.x(x)}, {at.y(y)}, \"{d}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({at.x(x)}) }});"

    def body(self, d, at: Place = HERE, c_cmd=0, c_dr=0):
        """Tiles (of the strips' rows; the rows between belong to the pools) and routes. c_cmd, c_dr: colors of the driver's commands and of the answers at the centre PE, both from and to the east"""
        s, o, L = self.s, ["  // ---------------- the drafter"], self.lines
        size = f", .NL = {s.NL}, .PM = {s.PM}"
        dbg = f", .DBG = {csl_value(self.debug)}"
        loop = lambda v, a, b, text: f"  for (@range(u16, {a}, {b}, 1)) |{v}| {{ {text} }}"
        act = set(self.act_y)
        for ya, yb in runs(self.row_y):
            o.append(f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{")
            cell = self.tile(d, at, "dcell", "cell", dict(cm=self.stream("cm", False), cr=self.cfg("cr", "y"), rm=self.stream("rm", False), rr=self.cfg("rr", "x")),
                             f"{size}{dbg}, .NW = {cell_size(s)}")
            o += ["  " + loop("x", a, b, cell) for a, b in runs(self.cell_x)]
            o.append("  }")
        for ya, yb in runs(self.row_y):
            for on in (True, False):
                ys = [y for y in range(ya, yb) if (y in act) == on]
                for a, b in runs(ys):
                    args = dict(rr=L["rr"].root_cfg(), rm=self.stream("rm", True), tr=self.stream("tr", False), xr=self.cfg("xr", "y"), ao=self.stream("ao", True), ai=L["ai"].root_cfg())
                    o.append(loop("y", a, b, self.tile(d, at, "drow", "row", args, f"{size}{dbg}, .PV = {max(s.va, s.vi)}, .ACTIVE = {csl_value(on)}, .rope_c = d_rope", x=s.XR)))
        for k in range(1, s.strips + 1):
            for ya, yb in runs([self.where.y(k, i) for i in range(s.H)]):
                odd = f"(y - {int(ya > self.where.y(k, None))}) % 2 == 1"
                bus = ".{ .on = false }" if k > 1 else (f".{{ .on = true, .c_in = if ({odd}) {BUS[1]} else {BUS[0]}, .c_out = if ({odd}) {BUS[0]} else {BUS[1]}, .y0 = {at.y(0)}, .gap = {s.H // 2}, .rows = {s.H}, "
                                                       + csl_struct(self.bus_res)[2:])
                lane = f".{{ .c = {self.lane}, " + csl_struct(self.lane_res)[2:]
                o.append(loop("y", ya, yb, self.tile(d, at, "dlane", "lane", dict(rr=self.cfg("rr", 0), tr=self.stream("tr", False)), f"{size}, .RING = {self.ring}, .lane = {lane}, .bus = {bus}", x=0)))
        o += [loop("x", a, b, self.tile(d, at, "dmid", "mid", dict(cr=L["cr"].root_cfg(), cm=self.stream("cm", True), nr=self.cfg("nr", "x - 1"), tr=self.stream("tr", False)), size + dbg, y=self.YM))
              for a, b in runs(self.cell_x)]
        o.append("  " + self.tile(d, at, "dctl", "ctl", dict(nr=L["nr"].root_cfg(), xr=L["xr"].root_cfg(), tr=self.stream("tr", True)),
                                  f"{size}, .io = .{{ .cmd = {c_cmd}, .dr = {c_dr} }}, .io_res = {csl_struct(self.io_res)}", x=s.XR, y=self.YM))
        o += self._others(d, at, loop)
        o += [p.route_loops(at=at) for p in L.values()]
        return o + self.map_text(at)

    def _others(self, d, at, loop):
        """idle PEs, and the attention columns (gen/draft_attention.py)"""
        s, o = self.s, []
        for k in range(1, s.strips + 1):
            if k != s.mid: o.append(loop("x", 0, s.XA, self.idle(d, at, y=self.where.y(k, None))))
        o.append("  " + self.idle(d, at, x=0, y=self.YM))
        free = set(self.row_y + [self.where.y(k, None) for k in range(1, s.strips + 1)])
        for h in range(s.heads):
            lines, rows = da.head(self, self.att, d, at, h)
            o += lines; free -= set(rows)
        for a, b in runs(free): o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ " + loop("x", s.XA, self.TW, self.idle(d, at)).strip() + " }")
        return o

    def map_text(self, at: Place):
        """the free routes as loops over runs of equal ones along y, else x"""
        o, by = ["  // command tree, ends of the lanes, bus"], {}
        for (x, y), cs in self.map.at.items():
            for c, r in cs.items(): by.setdefault((c, r), set()).add((x, y))
        for (c, r), pes in sorted(by.items(), key=str):
            put = lambda x, y: f"@set_color_config({at.x(x)}, {at.y(y)}, @get_color({c}), {csl_route(at.route(r))});"
            if len({y for _, y in pes}) == 1 and len(pes) > 1:
                y = next(iter(pes))[1]
                o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{ {put('x', y)} }}" for a, b in runs([x for x, _ in pes])]
                continue
            for x in sorted({x for x, _ in pes}):
                ys = sorted(y for q, y in pes if q == x)
                step = 2 if c in BUS else 1                                            # (the bus alternates)
                while ys:
                    n = 1
                    while n < len(ys) and ys[n] == ys[0] + step * n: n += 1
                    o.append(f"  {put(x, ys[0])}" if n == 1 else f"  for (@range(u16, {ys[0]}, {ys[n - 1] + 1}, {step})) |y| {{ {put(x, 'y')} }}")
                    ys = ys[n:]
        return o

    def to_json(self): return dict(shape=asdict(self.s), places=[self.where.H, [list(p) for p in self.where.strips]], model=self.model, slots=self.slots, ring=self.ring, debug=self.debug, seg=self.seg)


def plan_from_json(d) -> DraftPlan: return DraftPlan(DraftShape(**d["shape"]), Places(d["places"][0], tuple(tuple(p) for p in d["places"][1])), d["model"], d["slots"], d["ring"], d["debug"], seg=d["seg"])


class Drafter:
    """The drafter as gen/wafer.py places it (make_drafter). spec: dict(kind="dflash", and parameters of DraftShape and DraftPlan)"""
    EXPORTS = DraftPlan.EXPORTS

    def __init__(self, spec, wafer):
        self.w = wafer
        n, H = len(wafer.regions) - 1, wafer.shape.H
        y0 = wafer.at[1].y0
        starts = [(min(a.xy(0, 0)[1], a.xy(0, H)[1]) - y0, a.flip) for a in wafer.at[1:]]
        par = {k: v for k, v in spec.items() if k != "kind"}
        opt = {k: par.pop(k) for k in ("slots", "ring", "debug") if k in par}
        shape = DraftShape(**{**dict(strips=n, H=H), **par})
        self.plan = DraftPlan(shape, Places(H, tuple(starts)), wafer.model, **opt)
        self.at = Place(wafer.XS, y0 + min(a for a, _ in starts))
        assert wafer.XS + self.plan.TW == wafer.width, (wafer.XS, self.plan.TW, wafer.width)
        self.centre = self.at.xy(shape.XR, self.plan.YM)
        mine = self.colors()                                               # the lines of the columns cross the pools
        for r in range(1, n + 1):
            for q, cs in wafer._region_busy(r).items(): assert not cs & mine.get(q, set()), f"PE {q}: colors {cs & mine[q]} of region {r} and of the drafter"

    def colors(self):
        u = {}
        for xy, c, _ in self.plan.all_routes(): u.setdefault(self.at.xy(*xy), set()).add(c)
        s, inside = self.plan.s, {c for p in self.plan.att.lines.values() for c in p.coll.colors}          # (the attention PEs' own lines)
        for h in range(s.heads):
            for r in range(self.plan.att.rows):
                for x in range(s.XA, s.width): u.setdefault(self.at.xy(x, self.plan.where.y(*s.strip(h * s.period + r))), set()).update(inside)
        return u

    def header(self): return self.plan.header()
    def body(self, d): return self.plan.body(d, self.at, *self.w.c_draft)


class Alone:
    """The block alone, with feeders around it: csl/dfeed.csl west of the lane PEs and north of the bus, csl/dhost.csl for the driver (east of the centre PE, at the end of the attention columns).
    The program's coordinates are the block's plus (1, 1)."""

    def __init__(self, plan: DraftPlan):
        self.p, self.at = plan, Place(1, 1)
        self.W, self.H = plan.TW + 2, plan.TH + 1
        self.c_cmd, self.c_dr = 12, 13
        self.tokens = min(plan.s.PM + 1, 10000 // (32 * plan.s.H))         # whose packets the feeders can hold: so many are fed per launch
        r = PEResources()
        self.feed_res = dict(oq=r.oq("out"), ut=r.ut("out"), t=r.task("out"))
        r = PEResources()
        self.host_res = dict(oq=r.oq("cmd"), ut=r.ut("cmd"), iq=r.iq("dr"), ut_dr=r.ut("dr"), t_dr=r.task("dr"), t=r.task("cmd"))

    EXPORTS = (("pk", "[*]u32"), ("cmds", "[*]u32"), ("out", "[*]u32"))

    def layout(self, d):
        p, s, at = self.p, self.p.s, self.at
        o = [f"// GENERATED by models/muse/gen/draft.py: {s}. Do not edit.", *p.header(), "", f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {self.W}, .height = {self.H} }});", "", "layout {",
             f"  @set_rectangle({self.W}, {self.H});"]
        tile = lambda x, y, prog, extra="": f"@set_tile_code({x}, {y}, \"{d}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({x}){extra} }});"
        put = lambda x, y, c, rx, *tx: f"@set_color_config({x}, {y}, @get_color({c}), {csl_route(Route(rx, tx))});"
        feed = lambda c, n, words: f", .c = {c}, .N = {n}, .PW = {words}, .res = {csl_struct(self.feed_res)}"
        rows, yc, xe = [y + 1 for y in sorted(p.row_y)], p.YM + 1, self.W - 1
        o.append(f"  for (@range(u16, 1, {self.H}, 1)) |y| {{ {tile(0, 'y', 'dfeed', feed(p.lane, self.tokens, 16))} }}")
        o += [f"  {tile(1, 0, 'dfeed', feed(BUS[0], 2 * self.tokens, 16 * s.H))}", f"  {tile(xe, yc, 'dhost', f', .c_cmd = {self.c_cmd}, .c_dr = {self.c_dr}, .res = {csl_struct(self.host_res)}')}"]
        for a, b in runs(rows): o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {put(0, 'y', p.lane, 'RAMP', 'EAST')} }}")
        o.append(f"  {put(1, 0, BUS[0], 'RAMP', 'SOUTH')} {put(xe, yc, self.c_cmd, 'RAMP', 'WEST')} {put(xe, yc, self.c_dr, 'WEST', 'RAMP')}")
        o.append(f"  for (@range(u16, {s.XR + 2}, {xe}, 1)) |x| {{ {put('x', yc, self.c_cmd, 'EAST', 'WEST')} {put('x', yc, self.c_dr, 'WEST', 'EAST')} }}")
        o.append(f"  {put(s.XR + 1, yc, self.c_cmd, 'EAST', 'RAMP')} {put(s.XR + 1, yc, self.c_dr, 'RAMP', 'EAST')}")
        o += [f"  {tile(0, 0, 'idle')}", f"  for (@range(u16, 2, {self.W}, 1)) |x| {{ {tile('x', 0, 'idle')} }}"]
        for a, b in runs([y for y in range(1, self.H) if y != yc]): o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {tile(xe, 'y', 'idle')} }}")
        mids = {p.where.y(k, None) for k in range(1, s.strips + 1)}
        for a, b in runs([y + 1 for y in range(p.TH) if y not in mids and y not in p.row_y]):                # the pool rows between the strips
            o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ for (@range(u16, 1, {xe}, 1)) |x| {{ {tile('x', 'y', 'idle')} }} }}")
        ex = DraftPlan.EXPORTS + self.EXPORTS
        o = [q for q in o if "@set_color_config" not in q] + p.body(d, at, self.c_cmd, self.c_dr) + [q for q in o if "@set_color_config" in q]
        o += [f"  @export_name(\"{n}\", {t}, true);" for n, t in ex] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]
        return "\n".join(o) + "\n"


SMALL = dict(strips=2, H=8, period=4, hr=2, group=2, A=6, NL=2, va=1, vi=2, PM=4, mid=2)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--prod", action="store_true"); a.add_argument("--shape", default="", help="parameters of DraftShape on top of the small shape, H=16,vi=3,..")
    a.add_argument("--gap", type=int, default=2, help="pool rows between the strips"); a.add_argument("--model", default=""); a.add_argument("--out", required=True)
    a.add_argument("--slots", type=int, default=0); a.add_argument("--debug", action="store_true"); a.add_argument("--seg", default="", help="segments of the reduces, cr=4,rr=2,.."); a.add_argument("--compile", action="store_true"); a.add_argument("--channels", type=int, default=1)
    a = a.parse_args()
    over = {k: int(v) for k, v in (q.split("=") for q in a.shape.split(",") if q)}
    if a.prod: shape, where = DraftShape(**over), PROD_PLACES
    else:
        shape = DraftShape(**{**SMALL, **over})
        where = places(shape, [a.gap] * (shape.strips - 1))
    plan = DraftPlan(shape, where, a.model or ("CS3" if a.prod else "SIM"), a.slots or (43 if a.prod else 5), debug=a.debug, seg={k: int(v) for k, v in (q.split("=") for q in a.seg.split(",") if q)})
    top = Alone(plan)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(top.layout(os.path.relpath(ROOT / "models/muse/csl", d)))
    (d / "plan.json").write_text(json.dumps(plan.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, size=[top.W, top.H], D=shape.D, rows=shape.rows, tokens=shape.vocab, cell_bytes=2 * cell_size(shape), **plan.check, segments={k: p.coll.info.get("segment") for k, p in plan.lines.items() if p.coll.kind == "reduce"})))
    if a.compile:
        assert 2 * a.channels <= top.H
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={top.W + 7},{top.H + 2}", "--fabric-offsets=4,1", "--memcpy", f"--channels={a.channels}", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
