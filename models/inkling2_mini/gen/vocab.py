#!/usr/bin/env python3
"""The vocabulary strip and what connects it with the regions: embedding, head, token loop, guesses (docs/vocab.md).

    python3 -m models.inkling2_mini.gen.vocab --tc 2 --nt 8 --height 10 --out build/v1 [--variant B] [--compile]          alone, with a line of stand-ins for the regions (csl/echo.csl), for the simulator
    python3 -m models.inkling2_mini.gen.vocab --production --out build/vp                                                 at its places on the wafer and in full size, nothing else there: for the link check (framework/tools/mini_link.py)

The strip, columns x0 ..: TC = hidden / 48 of table PEs (csl/table.csl), the pick column (csl/pick.csl), the lookup column (csl/lookup.csl). Row yd is special: the edge PEs (csl/edge.csl) below the tables, the driver (csl/driver.csl)
in the lookup column. Every other row holds NT tokens of both tables.
Left of it, anywhere in free rows: the entry line and the exit line (csl/entry.csl, csl/exit.csl), H + 1 PEs each, in the columns of the first and of the last region's stream line.

Embedding: [token | tag] from the driver west along row yd and up and down every column;  column reduce to the edge PEs;  these string their words together on the way west (two colors in turn, then the stream's);  the stream runs to
  the entry line and all along it.
Head: the exit line's stream, strung together in the same way, runs to row yd and all along the edge PEs;  every edge PE sends its part up and down its column;  row reduce to the pick column.
A stream that does not lie in row yd turns in column xt.
Pick column: from both ends toward the driver. n = distance from row yd less one; the PE at n sends to n - R^q, q = the number of times R divides n (2 at most): about 3 R steps and the way. Colors: two per q, in turn.
Lookup column: questions by a multicast from the driver, answers by a reduce to it.

A wafer generator makes a Vocab, puts header() above the layout, tiles() and, when all its own PEs have code (those that the streams only pass as well, passes()), routes() into it, and sends the bundles of Line.c on from the lines'
routers to the regions and back.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, PEResources, Region, Route, Scope, column_multicast, column_reduce, csl_route, csl_struct,   # noqa: E402
                                       csl_value, multicast_resources, reduce_resources, row_reduce)
from framework.gen.emit import Placed, RouteMap, check_routes, runs       # noqa: E402
from models.inkling2_mini.gen.region import DIR, compile_args             # noqa: E402

D = 48                                # hidden values of a table PE
X = 16                                # of a stream PE
R = 9                                 # radix of the pick column
PMAX, LMAX = 4096, 1024               # tokens of the prompt buffer, of the driver's log
G = 7                                 # most guesses of a wave
NI = 32                               # slots of a table PE for vectors that are no token's (images)
OPP = dict(NORTH="SOUTH", SOUTH="NORTH", EAST="WEST", WEST="EAST")


@dataclass(frozen=True)
class Line:
    """The entry or the exit line: H + 1 PEs in wafer row y, local index i (as y in gen/region.py: the root at H / 2) in column x + step i; the region lies to the `region`, NORTH or SOUTH; c: color of the bundles."""
    x: int
    step: int
    y: int
    region: str
    c: int

    def at(self, i): return self.x + self.step * i


class Vocab:
    """H: PEs of a stream line without the root, 3 per table column; x0: the strip's first column; rows 0 .. height - 1; yd: the special one; nt: tokens per row; look: (log2 of the lookup PEs, log2 of a block's tokens,
    blocks per PE); xt: column where streams change their row; hold: [(name, colors, Regions)] that others use in the lines' rows; ni: slots per row for image vectors."""

    def __init__(self, H: int, x0: int, height: int, yd: int, nt: int, entry: Line, exit_: Line, look=(8, 6, 16), xt: int = -1, hold=(), model="CS3", ni=NI):
        m = {"SIM": SIM, "CS3": CS3}[model]
        assert H % 6 == 0 and nt <= 256 and 0 < yd < height - 1
        self.H, self.x0, self.height, self.yd, self.NT, self.entry, self.exit, self.look, self.model, self.NI = H, x0, height, yd, nt, entry, exit_, look, model, ni
        self.YC, self.TC, self.WORDS = H // 2, H // 3, H * X // 2
        self.XP, self.XL = x0 + self.TC, x0 + self.TC + 1
        self.xt = x0 - 1 if xt < 0 else xt
        self.width = self.TC + 2
        P = 1 << look[0]
        self.la = min(P // 2, yd)                                              # lookup PEs above the driver
        assert yd + P - self.la < height and look[2] << look[0] << look[1] <= 1 << 18
        # ---- colors ----
        TB, PK, ED, DR = Region(x0, 0, self.TC, height), Region(self.XP, 0, 1, height), Region(x0, yd, self.TC, 1), Region(self.XL, yd, 1, 1)
        self.es_way = [(x0, yd), *self._turn(entry.y), (max(entry.at(0), entry.at(H)), entry.y)]
        self.xs_way = [(max(exit_.at(0), exit_.at(H)), exit_.y), *reversed(self._turn(exit_.y)), (x0, yd)]
        line = lambda l: Region(min(l.at(0), l.at(H)), l.y, H + 1, 1)
        for l in (entry, exit_): assert max(l.at(0), l.at(H)) < (self.xt if l.y != yd else x0), "a line lies left of the place where its stream turns"
        table = Scope("table", (TB,))
        reg = self.reg = ColorRegistry()
        for n, c, rects in hold: reg.hold(n, c, Scope(n, tuple(rects)))
        reg.hold("entry.bundle", (entry.c,), Scope("entry", (line(entry),)))
        reg.hold("exit.bundle", (exit_.c,), Scope("exit", (line(exit_),)))
        self.c_es, = reg.alloc("entry.stream", scope=Scope("es", (*self._rects(self.es_way), line(entry))))
        self.c_xs, = reg.alloc("exit.stream", scope=Scope("xs", (*self._rects(self.xs_way), ED)))
        self.c_id, = reg.alloc("token", scope=Scope("id", (TB, Region(self.XP, yd, 1, 1), DR)))
        x_mc = column_multicast(TB, reg, D // 2, "head.mcast", root=yd, model=m, scope=table)
        e_rd = column_reduce(TB, reg, D, "auto", "embed.reduce", root=yd, model=m, root_owns=False, scope=table)
        r_rd = row_reduce(Region(x0, 0, self.TC + 1, height), reg, nt, None, "logits.reduce", root=self.TC, model=m, root_owns=False, scope=Scope("rows", (TB, PK)))
        self.ec = reg.alloc("edge.line", 2, scope=Scope("edge", (ED,)))
        self.xc = reg.alloc("exit.line", 2, scope=Scope("exit", (line(exit_),)))
        self.pc = reg.alloc("pick", 6, scope=Scope("pick", (PK, DR)))
        LK = Region(self.XL, yd - self.la, 1, P + 1)
        q_mc = column_multicast(LK, reg, 4, "lookup.ask", root=self.la, model=m, scope=Scope("look", (LK,)))
        a_rd = column_reduce(LK, reg, G, None, "lookup.answer", root=self.la, model=m, scope=Scope("look", (LK,)))
        cols, rows = tuple(range(x0, x0 + self.TC)), tuple(y for y in range(height) if y != yd)
        self.lines: Dict[str, Placed] = {p.name: p for p in (Placed("vx", x_mc, cols, False), Placed("ve", e_rd, cols, False), Placed("vr", r_rd, rows, False),
                                                             Placed("vq", q_mc, (self.XL,), False), Placed("va", a_rd, (self.XL,), False))}
        self._resources()
        self.map, self.text = RouteMap(), []
        self._free_routes()
        self.check = self._check()

    def to_json(self): return dict(H=self.H, x0=self.x0, height=self.height, yd=self.yd, nt=self.NT, entry=asdict(self.entry), exit=asdict(self.exit), look=self.look, xt=self.xt, model=self.model, ni=self.NI)

    # ---- geometry ----
    def _turn(self, y): return [] if y == self.yd else [(self.xt, self.yd), (self.xt, y)]

    @staticmethod
    def _rects(pts): return [Region(min(a[0], b[0]), min(a[1], b[1]), abs(a[0] - b[0]) + 1, abs(a[1] - b[1]) + 1) for a, b in zip(pts, pts[1:])]

    def lo(self, y):
        """first token of row y"""
        return self.NT * (y - (y > self.yd))

    def slot(self, y):
        """id of row y's first image slot: the slots' ids follow the last token's"""
        return self.tokens + self.NI * (y - (y > self.yd))

    @property
    def slots(self): return self.NI * (self.height - 1)
    @property
    def rows(self): return [y for y in range(self.height) if y != self.yd]
    @property
    def tokens(self): return self.NT * (self.height - 1)
    @property
    def hidden(self): return X * self.H
    @property
    def tokens_known(self): return self.look[2] << self.look[0] << self.look[1]         # capacity of the lookup column

    def look_rows(self):
        """wafer rows of lookup PEs 0, 1 .."""
        return [y for y in range(self.yd - self.la, self.yd - self.la + (1 << self.look[0]) + 1) if y != self.yd]

    def hidden_index(self, i):
        """number of the line's PE i among those with hidden values"""
        return i - (i > self.YC)

    def entry_ctl(self, i):
        """[word of the stream where PE i's values start, has it any]"""
        return X // 2 * self.hidden_index(i), int(i != self.YC)

    def exit_ctl(self, i):
        """[words of the stream from behind, own words]. The stream runs east: behind are the lower indices if the line goes east, the higher ones if it goes west"""
        k, own = self.hidden_index(i), 0 if i == self.YC else X // 2
        return X // 2 * k if self.exit.step > 0 else self.WORDS - X // 2 * k - own, own

    # ---- pick column ----
    def arm(self, y): return (0, self.yd - 1 - y) if y < self.yd else (1, y - self.yd - 1)
    def arm_len(self, s): return self.yd if s == 0 else self.height - 1 - self.yd
    def y_of(self, s, n): return self.yd - 1 - n if s == 0 else self.yd + 1 + n

    @staticmethod
    def level(n): return 2 if n % R ** 2 == 0 else 1 if n % R == 0 else 0

    def pick_out(self, s, n):
        """(target n, or None for the driver; color)"""
        if n == 0: return None, self.pc[2 * s]
        q = self.level(n)
        return n - R ** q, self.pc[2 * q + n // R ** q % 2]

    def pick_in(self, s, n):
        """color per input q = 0 .. 2, or None"""
        out = []
        for q in range(3):
            k = n + R ** q
            out.append(self.pick_out(s, k)[1] if k < self.arm_len(s) and self.level(k) == q and n % R ** q == 0 else None)
        return out

    # ---- routes that are not line collectives: kept in self.map for the checks and as layout text ----
    def _route(self, c, xs, ys, rx, *tx):
        """one route on a rectangle of PEs; xs, ys: a number or a range"""
        xs, ys = (range(v, v + 1) if isinstance(v, int) else v for v in (xs, ys))
        if not (len(xs) and len(ys)): return
        r = Route(rx, tx)
        for x in xs:
            for y in ys: self.map.add(x, y, c, r, f"color {c}")
        t = f"@set_color_config({'x' if len(xs) > 1 else xs[0]}, {'y' if len(ys) > 1 else ys[0]}, @get_color({c}), {csl_route(r)});"
        for v, q in (("y", ys), ("x", xs)):
            if len(q) > 1: t = f"for (@range(u16, {q[0]}, {q[-1] + 1}, 1)) |{v}| {{ {t} }}"
        self.text.append("  " + t)

    def _way(self, c, pts, end=("RAMP",)):
        """a stream from the PE pts[0] over the corners to pts[-1], whose router hands it to `end`"""
        head = lambda a, b: ("EAST" if b[0] > a[0] else "WEST") if a[1] == b[1] else ("SOUTH" if b[1] > a[1] else "NORTH")
        rx = "RAMP"
        for k, p in enumerate(pts):
            tx = head(p, pts[k + 1]) if k < len(pts) - 1 else None
            self._route(c, *p, rx, *((tx,) if tx else end))
            if tx is None: break
            (xa, ya), (xb, yb) = p, pts[k + 1]
            between = lambda a, b: range(min(a, b) + 1, max(a, b)) if a != b else a
            self._route(c, between(xa, xb), between(ya, yb), OPP[tx], tx)
            rx = OPP[tx]

    def _free_routes(self):
        x0, yd, H, TC, XP, XL, n = self.x0, self.yd, self.height, self.TC, self.XP, self.XL, self.H + 1
        # the token: from the driver along row yd, up and down every column
        self._way(self.c_id, [(XL, yd), (x0 + TC - 1, yd)], ("NORTH", "SOUTH", *(("WEST",) if TC > 1 else ("RAMP",))))
        self._route(self.c_id, range(x0 + 1, x0 + TC - 1), yd, "EAST", "NORTH", "SOUTH", "WEST")
        if TC > 1: self._route(self.c_id, x0, yd, "EAST", "RAMP", "NORTH", "SOUTH")
        cols = range(x0, x0 + TC)
        self._route(self.c_id, cols, 0, "SOUTH", "RAMP"); self._route(self.c_id, cols, range(1, yd), "SOUTH", "RAMP", "NORTH")
        self._route(self.c_id, cols, range(yd + 1, H - 1), "NORTH", "RAMP", "SOUTH"); self._route(self.c_id, cols, H - 1, "NORTH", "RAMP")
        # the streams, each along a whole line at its end
        for c in range(1, TC): self._way(self.ec[c % 2], [(x0 + c, yd), (x0 + c - 1, yd)])
        e = self.es_way[-1]
        self._way(self.c_es, self.es_way, ("RAMP", "WEST"))
        self._route(self.c_es, range(e[0] - n + 2, e[0]), e[1], "EAST", "RAMP", "WEST"); self._route(self.c_es, e[0] - n + 1, e[1], "EAST", "RAMP")
        w = self.xs_way[0]
        for s in range(n - 1): self._way(self.xc[s % 2], [(w[0] - n + 1 + s, w[1]), (w[0] - n + 2 + s, w[1])])
        self._way(self.c_xs, self.xs_way, ("RAMP", *(("EAST",) if TC > 1 else ())))
        self._route(self.c_xs, range(x0 + 1, x0 + TC - 1), yd, "WEST", "RAMP", "EAST")
        if TC > 1: self._route(self.c_xs, x0 + TC - 1, yd, "WEST", "RAMP")
        # the bundles, as far as the lines' own routers
        self._route(self.entry.c, range(e[0] - n + 1, e[0] + 1), e[1], "RAMP", self.entry.region)
        self._route(self.exit.c, range(w[0] - n + 1, w[0] + 1), w[1], self.exit.region, "RAMP")
        # the pick column
        for s in (0, 1):
            for k in range(self.arm_len(s)):
                to, col = self.pick_out(s, k)
                self._way(col, [(XP, self.y_of(s, k)), *([(XP, yd), (XL, yd)] if to is None else [(XP, self.y_of(s, to))])])

    def _check(self):
        """No color twice on a PE, over the lines and the free routes, and the trees reach what they should."""
        c = check_routes(list(self.lines.values()))
        for p in self.lines.values():
            for xy, col, _ in p.routes(): assert col not in self.map.at.get(xy, {}), (p.name, xy, col)
        line = lambda l: {(l.at(i), l.y) for i in range(self.H + 1)}
        edge = {(x, self.yd) for x in range(self.x0, self.x0 + self.TC)}
        assert set(self.map.trace(self.XL, self.yd, self.c_id)) == {(x, y) for x in range(self.x0, self.x0 + self.TC) for y in self.rows} | {(self.x0, self.yd)}
        assert set(self.map.trace(*self.es_way[0], self.c_es)) == line(self.entry) and set(self.map.trace(*self.xs_way[0], self.c_xs)) == edge
        return dict(c, free_routes=sum(len(v) for v in self.map.at.values()))

    def passes(self) -> List[Tuple[int, int]]:
        """PEs that the streams pass on their way between the strip and the lines: the wafer generator gives them code"""
        own = {(l.at(i), l.y) for l in (self.entry, self.exit) for i in range(self.H + 1)}
        return sorted(p for p in self.map.at if p[0] < self.x0 and p not in own)

    def busy(self) -> Dict[Tuple[int, int], set]:
        """PE -> colors that are routed there, left of the strip"""
        return {p: set(cs) for p, cs in self.map.at.items() if p[0] < self.x0}

    # ---- queues, microthreads, tasks ----
    def _resources(self):
        relay = lambda r: dict(iq=r.iq("ln"), oq=r.oq("ln"), ut=r.ut("ln"), t_own=r.task("ln.own"), t_up=r.task("ln.up"))
        self.res: Dict[str, dict] = {}
        r = PEResources()
        self.res["table"] = dict(x_mc_res=multicast_resources(r, "vx", send=False), r_rd_res=reduce_resources(r, "vr", acc=False), e_rd_res=reduce_resources(r, "ve"), res=dict(iq_id=r.iq("id"), ut_id=r.ut("id"), t_id=r.task("id"), t_go=r.task("go")))
        r = PEResources()
        self.res["edge"] = dict(x_mc_res=multicast_resources(r, "vx", recv=False), e_rd_res=reduce_resources(r, "ve", out=False),
                                res=dict(ln=relay(r), iq_xs=r.iq("xs"), ut_xs=r.ut("xs"), t_xs=r.task("xs"), iq_id=r.iq("id"), ut_id=r.ut("id"), t_id=r.task("id")))
        r = PEResources()
        self.res["pick"] = dict(r_rd_res=reduce_resources(r, "vr", acc=False, out=False), res=dict(oq=r.oq("out"), ut_out=r.ut("out"), t_out=r.task("out"), **{k: [getattr(r, f)(f"in{q}") for q in range(3)] for k, f in (("iq", "iq"), ("ut", "ut"), ("t", "task"))}))
        r = PEResources()
        self.res["driver"] = dict(a_rd_res=reduce_resources(r, "va", out=False), res=dict(oq_id=r.oq("id"), oq_ask=r.oq("ask"), iq_n=r.iq("n"), iq_s=r.iq("s"), t_go=r.task("go"), **{f"ut_{k}": r.ut(k) for k in ("id", "n", "s")}, **{f"t_{k}": r.task(k) for k in ("id", "n", "s")}))
        r = PEResources()
        self.res["lookup"] = dict(q_mc_res=multicast_resources(r, "vq", send=False), a_rd_res=reduce_resources(r, "va"))
        ends = lambda r: dict(iq=r.iq("in"), ut_in=r.ut("in"), t_in=r.task("in"), oq=r.oq("out"), ut_out=r.ut("out"), t_out=r.task("out"))
        self.res["entry"] = dict(res=ends(PEResources()))
        r = PEResources()
        self.res["exit"] = dict(res=dict(ln=relay(r), iq=r.iq("in"), ut=r.ut("in"), t=r.task("in")))
        r = PEResources()
        self.res["echo"] = dict(res=dict(ends(r), t_look=r.task("look")))

    # ---- text ----
    EXPORTS = (("w", "[*]u16"), ("slots", "[*]u16"), ("ctl", "[*]u32"), ("stats", "[*]u32"), ("c32", "[*]f32"), ("bundle", "[*]u32"), ("z", "[*]f32"), ("prompt", "[*]u32"), ("cnt", "[*]u32"), ("log", "[*]u32"), ("look", "[*]u32"))

    @staticmethod
    def _value(v): return _struct(v) if isinstance(v, dict) else f"[{len(v)}]u16{{ {', '.join(str(x) for x in v)} }}" if isinstance(v, (list, tuple)) else csl_value(v)

    def header(self) -> List[str]:
        arr = lambda n, ty, v: f"const {n} = [{len(v)}]{ty}{{ " + ", ".join(csl_value(x) for x in v) + " };"
        o = [p.cfg_arrays() for p in self.lines.values()]
        o += [f"const voc_{role}_{k} = {_struct(v)};" for role, rs in self.res.items() for k, v in rs.items()]
        ins = [[None] * 3 if y == self.yd else self.pick_in(*self.arm(y)) for y in range(self.height)]
        for q in range(3): o += [arr(f"PK_H{q}", "bool", [v[q] is not None for v in ins]), arr(f"PK_C{q}", "u16", [v[q] or 0 for v in ins])]
        o.append(arr("PK_OUT", "u16", [0 if y == self.yd else self.pick_out(*self.arm(y))[1] for y in range(self.height)]))
        o.append(arr("ED_OUT", "u16", [self.c_es if c == 0 else self.ec[c % 2] for c in range(self.TC)]))
        o.append(arr("EX_OUT", "u16", [self.c_xs if s == self.H else self.xc[s % 2] for s in range(self.H + 1)]))             # s: place along the stream, from the west
        return o

    def tiles(self, d: str) -> List[str]:
        """Tile code of the strip and of the two lines. d: directory of the CSL files, as the layout sees it."""
        x0, yd, TC, XP, XL, H = self.x0, self.yd, self.TC, self.XP, self.XL, self.height

        def tile(x, y, prog, **kw):
            kw.update({k: f"voc_{prog}_{k}" for k in self.res.get(prog, {})})
            return f"@set_tile_code({x}, {y}, \"{d}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({x}), " + ", ".join(f".{k} = {v}" for k, v in kw.items()) + " });"
        loop = lambda v, a, b, t: f"for (@range(u16, {a}, {b}, 1)) |{v}| {{ {t} }}"
        idle = lambda x, y: f"@set_tile_code({x}, {y}, \"{d}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({x}) }});"
        o = ["// ---- the vocabulary strip"]
        at = lambda b: f"x - {b}" if b else "x"
        for a, b in runs(self.rows):
            o.append(loop("y", a, b, loop("x", x0, x0 + TC, tile("x", "y", "table", NT=self.NT, NI=self.NI, c_id=self.c_id, x_mc="vx_recv", r_rd=self.lines["vr"].cfg(at(x0)), e_rd=self.lines["ve"].cfg("y")))))
            pc = ".{ .out = PK_OUT[y], .in = [3]u16{ PK_C0[y], PK_C1[y], PK_C2[y] }, .has = [3]bool{ PK_H0[y], PK_H1[y], PK_H2[y] } }"
            o.append(loop("y", a, b, tile(XP, "y", "pick", NT=self.NT, r_rd=self.lines["vr"].root_cfg(), c=pc)))
        ln = lambda up: f".{{ .up = {csl_value(up)}, .c_in = {'ED_OUT[x - %d]' % (x0 - 1) if up else 0}, .c_out = ED_OUT[{at(x0)}] }}"
        for a, b in ((0, 1), (1, TC - 1), (TC - 1, TC)):
            if a < b and (a > 0 or b == 1): o.append(loop("x", x0 + a, x0 + b, tile("x", yd, "edge", WORDS=self.WORDS, FIRST=csl_value(a == 0), DOWN=csl_value(self.exit.step > 0), c_id=self.c_id, c_xs=self.c_xs, ln=ln(b < TC), e_rd=self.lines["ve"].root_cfg(), x_mc="vx_send")))
        o.append(idle(XP, yd))
        o.append(tile(XL, yd, "driver", PMAX=PMAX, LMAX=LMAX, c=csl_struct(dict(id=self.c_id, n=self.pc[0], s=self.pc[2], ask=self.lines["vq"].coll.colors[0])), a_rd=self.lines["va"].root_cfg()))
        lk = self.look_rows()
        at_y = f"y - {yd - self.la}" if yd > self.la else "y"
        for a, b in runs(lk): o.append(loop("y", a, b, tile(XL, "y", "lookup", PB=self.look[0], SB=self.look[1], BLOCKS=self.look[2], q_mc="vq_recv", a_rd=self.lines["va"].cfg(at_y))))
        for a, b in runs([y for y in range(H) if y != yd and y not in lk]): o.append(loop("y", a, b, idle(XL, "y")))
        o.append("// ---- the entry line, the exit line")
        e, x, n = self.entry, self.exit, self.H
        w = min(e.at(0), e.at(n))
        o.append(loop("x", w, w + n + 1, tile("x", e.y, "entry", WORDS=self.WORDS, c_es=self.c_es, c_out=e.c)))
        w = min(x.at(0), x.at(n))
        for a, b in ((0, 1), (1, n), (n, n + 1)):
            ln = f".{{ .up = {csl_value(a > 0)}, .c_in = {'EX_OUT[x - %d]' % (w + 1) if a else 0}, .c_out = EX_OUT[{at(w)}] }}"
            o.append(loop("x", w + a, w + b, tile("x", x.y, "exit", FIRST=csl_value(a == n), c_in=x.c, ln=ln)))
        return ["  " + t for t in o]

    def routes(self) -> List[str]: return [p.route_loops() for p in self.lines.values()] + ["  // free routes of the vocabulary strip and its streams", *self.text]


def _struct(d): return ".{ " + ", ".join(f".{k} = {Vocab._value(v)}" for k, v in d.items()) + " }"


def from_json(j) -> Vocab: return Vocab(j["H"], j["x0"], j["height"], j["yd"], j["nt"], Line(**j["entry"]), Line(**j["exit"]), tuple(j["look"]), j["xt"], model=j["model"], ni=j["ni"])


# ---- alone, for the simulator ----
CAP = 8                               # bundles a stand-in holds


def alone(tc, nt, height, yd, look, variant="A", model="SIM", ni=3):
    """The strip with its lines to the left and one row of stand-ins between them. -> Vocab, the stand-ins' row
    A: as on the wafer: both lines go east, the region lies to the entry line's north and to the exit line's south, both streams turn.  B: both go west, the region on the other sides, the entry line in row yd."""
    H = 3 * tc
    if variant == "A": return Vocab(H, H + 2, height, yd, nt, Line(0, 1, yd - 1, "NORTH", 18), Line(0, 1, yd - 3, "SOUTH", 19), look, model=model, ni=ni), yd - 2
    return Vocab(H, H + 2, height, yd, nt, Line(H, -1, yd, "SOUTH", 18), Line(H, -1, yd + 2, "NORTH", 19), look, model=model, ni=ni), yd + 1


def production() -> Vocab:
    """as on the wafer (docs/design.md section 2)"""
    return Vocab(144, 701, 1170, 876, 172, Line(539, 1, 875, "NORTH", 18), Line(486, 1, 878, "SOUTH", 19))


def alone_layout(v: Vocab, ye: int, d: str) -> str:
    """ye: row of the stand-ins, -1: none"""
    W, H, n = v.x0 + v.width, v.height, v.H + 1
    o = [f"// GENERATED by {DIR}/gen/vocab.py. {v.check} {v.reg.table()}", *v.header(), f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {W}, .height = {H} }});", "layout {", f"  @set_rectangle({W}, {H});"]
    o += v.tiles(d)
    used = {l.y: range(min(l.at(0), l.at(v.H)), max(l.at(0), l.at(v.H)) + 1) for l in (v.entry, v.exit)}
    if ye >= 0:
        used[ye] = range(n)
        o.append(f"  for (@range(u16, {n})) |x| {{ @set_tile_code(x, {ye}, \"{d}/echo.csl\", .{{ .memcpy_params = memcpy.get_params(x), .CAP = {CAP}, .c_in = {v.entry.c}, .c_out = {v.exit.c}, .res = voc_echo_res }}); }}")
    rest = [(y, y + 1, a, b) for y, r in used.items() for a, b in ((0, r[0]), (r[-1] + 1, v.x0))] + [(a, b, 0, v.x0) for a, b in runs([y for y in range(H) if y not in used])]
    o += [f"  for (@range(u16, {ya}, {yb}, 1)) |y| {{ for (@range(u16, {xa}, {xb}, 1)) |x| {{ @set_tile_code(x, y, \"{d}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}" for ya, yb, xa, xb in rest if xa < xb]
    o += v.routes()
    if ye >= 0:
        for c, rx, tx in ((v.entry.c, OPP[v.entry.region], "RAMP"), (v.exit.c, "RAMP", OPP[v.exit.region])):
            o.append(f"  for (@range(u16, {n})) |x| {{ @set_color_config(x, {ye}, @get_color({c}), {csl_route(Route(rx, (tx,)))}); }}")
    o += [f"  @export_name(\"{s}\", {t}, true);" for s, t in (*Vocab.EXPORTS, ("bundles", "[*]u32"))] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]
    return "\n".join(o) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--tc", type=int, default=2, help="table columns: 48 hidden values each"); a.add_argument("--nt", type=int, default=8, help="tokens per row"); a.add_argument("--ni", type=int, default=3, help="image slots per row"); a.add_argument("--height", type=int, default=10); a.add_argument("--yd", type=int, default=4)
    a.add_argument("--look", default="2:2:16", help="log2 of the lookup PEs : log2 of a block's tokens : blocks per PE"); a.add_argument("--variant", default="A", choices=["A", "B"]); a.add_argument("--model", default="SIM")
    a.add_argument("--production", action="store_true"); a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true"); a.add_argument("--channels", type=int, default=1)
    a = a.parse_args()
    v, ye = (production(), -1) if a.production else alone(a.tc, a.nt, a.height, a.yd, tuple(int(x) for x in a.look.split(":")), a.variant, a.model, a.ni)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(alone_layout(v, ye, os.path.relpath(ROOT / DIR / "csl", d)))
    (d / "plan.json").write_text(json.dumps(dict(plan=v.to_json(), echo=ye, colors=v.reg.table())) + "\n")
    print(json.dumps(dict(out=a.out, size=[v.x0 + v.width, v.height], **v.check, colors=len(v.reg.used()))))
    if a.compile: sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *compile_args(v.x0 + v.width, v.height, "", a.channels), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
