#!/usr/bin/env python3
"""Generator of the vocabulary: token embedding, output head with argmax, token loop (docs/vocab.md). The two tables are
rectangles of their own, anywhere on the wafer, each with its own bits per value; the host's side of them is the
class Host below.

    python3 models/qwen4/gen/strip.py --H 8 --out build/vocab [--compile]           alone, with stubs in place of the
      regions (csl/vocab/stub.csl), for the simulator
    python3 models/qwen4/gen/strip.py --arrangements                                what fits where: bytes, rows and
      cycles of the arrangements
    python3 models/qwen4/gen/strip.py --placed --nt 616 --nb 4 --bits 8 --rows2 19 --ent 4160           the
      production vocabulary in its places

Head rectangle, local coordinates: columns are hidden pieces of 64 values, rows are tokens. Blocks of TC = hidden /
  64 columns of head PEs (csl/vocab/head.csl) around pick columns P: up to two blocks on either side of one, [2 TC |
  P | 2 TC]; the sums of an outer block pass through the inner one's routers. Row yr: the roots of the columns
  (csl/vocab/hroot.csl), in the last pick column the gate. Rows behind it: NT tokens each.
  The first rectangle also holds the driver and the lookup PEs: in a row before the root row (side "row") or in a
    column behind the last block (side "col").
  x: stream PE i of the last region sends 16 f16 on lane i mod 4 to the root of piece i / 4 in the block west of the
    gate; the roots pass their pieces on to the gate, the gate puts them on the bus to all roots.
Embedding rectangle, local coordinates: a column per stream PE of the first region, 16 values each; rows are tokens;
  row yr holds the columns' roots (csl/vocab/eroot.csl). The driver's [token, tag] come in at one end of row yr and
  go up and down all columns; every root sends its 16 values and the tag on a lane of its own (one color) to its
  stream PE.
`At` puts a rectangle on the wafer: mirrored and transposed as the place needs it. Ways outside the rectangles are
given by their corners (wafer coordinates), with colors that are free on the way.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import (CS3, SIM, ColorRegistry, LineCollective, PEResources, Region, Route, Scope, column_multicast, column_reduce, csl_route, csl_struct,      # noqa: E402
                                       csl_value, multicast_resources, reduce_resources, row_reduce)
from framework.gen.emit import Placed, RouteMap, runs            # noqa: E402

PMAX, LMAX = 4096, 2048                                 # prompt buffer, token log
FLIGHT = 39  # tokens under way at most: the regions in front of the last layer hold one each (csl/vocab/driver.csl)
STOPS = (248046, 248044)                                # <|im_end|>, <|endoftext|>
TOKENS = 248077  # real tokens: 0 .. 248076 (the checkpoint's 248,320 rows are padded)
MODEL = {"SIM": SIM, "CS3": CS3}
OPP = dict(NORTH="SOUTH", SOUTH="NORTH", EAST="WEST", WEST="EAST")


@dataclass(frozen=True)
class At:
    """Local coordinates -> the wafer's: mirror (local x, local y), then transpose, then the origin. w, h: the local
    rectangle."""
    x0: int
    y0: int
    w: int
    h: int
    mx: bool = False
    my: bool = False
    t: bool = False

    def pt(self, x, y):
        x, y = (self.w - 1 - x if self.mx else x), (self.h - 1 - y if self.my else y)
        return (self.x0 + y, self.y0 + x) if self.t else (self.x0 + x, self.y0 + y)

    def text(self, x, y):
        """the wafer's coordinates as text; x, y: numbers or loop variables"""
        f = lambda e, n, m: (n - 1 - e if m else e) if isinstance(e, int) else (f"({n - 1} - {e})" if m else e)
        x, y = f(x, self.w, self.mx), f(y, self.h, self.my)
        if self.t: x, y = y, x
        g = lambda o, e: str(o + e) if isinstance(e, int) else (f"{o} + {e}" if o else str(e))
        return g(self.x0, x), g(self.y0, y)

    def local(self, X, Y):
        """the wafer's coordinates -> local ones"""
        x, y = (Y - self.y0, X - self.x0) if self.t else (X - self.x0, Y - self.y0)
        return (self.w - 1 - x if self.mx else x), (self.h - 1 - y if self.my else y)

    def route(self, r: Route) -> Route:
        def d(s):
            if self.mx and s in ("EAST", "WEST"): s = OPP[s]
            if self.my and s in ("NORTH", "SOUTH"): s = OPP[s]
            return {"EAST": "SOUTH", "SOUTH": "EAST", "WEST": "NORTH", "NORTH": "WEST"}.get(s, s) if self.t else s
        return Route(d(r.rx), tuple(d(s) for s in r.tx))

    @property
    def size(self): return (self.h, self.w) if self.t else (self.w, self.h)

    def rect(self, x, y, w, h):
        """wafer rectangle of a local one"""
        a, b = self.pt(x, y), self.pt(x + w - 1, y + h - 1)
        return min(a[0], b[0]), min(a[1], b[1]), abs(a[0] - b[0]) + 1, abs(a[1] - b[1]) + 1

    def turn(self, d):
        """d [h][w][n], a local block's data -> as it lies on the wafer; its own inverse but for the transposition
        (`back`)"""
        if self.mx: d = d[:, ::-1]
        if self.my: d = d[::-1]
        return d.swapaxes(0, 1) if self.t else d

    def back(self, d):
        if self.t: d = d.swapaxes(0, 1)
        if self.mx: d = d[:, ::-1]
        return d[::-1] if self.my else d


@dataclass
class Block:
    """tokens lo .. lo + rows NT - 1 of the head; x: its first local column"""
    x: int
    lo: int
    rows: int
    NT: int
    line: LineCollective                                # the reduce of its rows
    offsets: range                                      # of its columns on that line
    # its pick column and place there: "0w" the block next to it in the west, "0W" the one behind that, "0e", "0E"
    arm: str
    pieces: List[int] = field(default_factory=list)     # hidden piece of 64 values of each column


# ---------------------------------------------------------------- ways
def points(corners):
    """all PEs of a way given by its corners"""
    out = [tuple(corners[0])]
    for b in corners[1:]:
        a = out[-1]
        b = tuple(b)
        if a == b: continue
        assert (a[0] == b[0]) != (a[1] == b[1]), f"not along a row or a column: {a} -> {b}"
        dx, dy = int(np.sign(b[0] - a[0])), int(np.sign(b[1] - a[1]))
        while out[-1] != b: out.append((out[-1][0] + dx, out[-1][1] + dy))
    return out


def side(a, b): return ("EAST" if b[0] > a[0] else "WEST") if a[1] == b[1] else ("SOUTH" if b[1] > a[1] else "NORTH")


class Tree:
    """A stream from one PE to many: paths (corners) that begin at the source or at a PE that is on the tree already; a
    path's end and its taps take the stream."""

    def __init__(self, source): self.rx, self.tx, self.source = {source: "RAMP"}, {source: set()}, source

    def path(self, corners, taps=()):
        pts = points(corners)
        assert pts[0] in self.rx, pts[0]
        for a, b in zip(pts, pts[1:]):
            d = side(a, b)
            self.tx[a].add(d)
            assert b not in self.rx, f"the tree meets itself at {b}"
            self.rx[b] = OPP[d]
            self.tx[b] = set()
        for p in (pts[-1], *taps): self.tx[p].add("RAMP")
        return self

    def sinks(self): return {p for p, t in self.tx.items() if "RAMP" in t}

    def put(self, m: RouteMap, color, who):
        for p, r in self.rx.items():
            m.add(*p, color, Route(r, tuple(s for s in ("RAMP", "NORTH", "SOUTH", "EAST", "WEST") if s in self.tx[p])),
                who)


def rect_text(at_map):
    """{(x, y): {color: Route}} as loops over rectangles of PEs with the same route for a color"""
    by = {}
    for p, v in at_map.items():
        for c, r in v.items(): by.setdefault((c, r), set()).add(p)
    o = []
    for (c, r), pes in sorted(by.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        while pes:
            x, y = min(pes)
            h = 1
            while (x, y + h) in pes: h += 1
            w = 1
            while all((x + w, y + k) in pes for k in range(h)): w += 1
            pes -= {(x + i, y + k) for i in range(w) for k in range(h)}
            t = f"@set_color_config({'x' if w > 1 else x}, {'y' if h > 1 else y}, @get_color({c}), {csl_route(r)});"
            if h > 1: t = f"for (@range(u16, {y}, {y + h}, 1)) |y| {{ {t} }}"
            if w > 1: t = f"for (@range(u16, {x}, {x + w}, 1)) |x| {{ {t} }}"
            o.append("  " + t)
    return o


def line_text(p: Placed, at: At):
    """the routes of a line collective, as Placed.route_loops, but for a rectangle that may be transposed"""
    c = p.coll
    alongx = c.axis == "x"
    base = c.region.x0 if alongx else c.region.y0
    v = "y" if alongx else "x"
    o = [f"  // {p.name}: {c.kind} along the rectangle's {'rows' if alongx else 'columns'}, colors {list(c.colors)}"]
    for a, b in runs(p.ortho):
        o.append(f"  for (@range(u16, {a}, {b}, 1)) |{v}| {{")
        for i, q in enumerate(c.positions):
            X, Y = at.text(base + i, "y") if alongx else at.text("x", base + i)
            o += [f"    @set_color_config({X}, {Y}, @get_color({col}), {csl_route(at.route(r))});"
                for col, r in sorted(q.routes.items())]
        o.append("  }")
    return o


def arr(v): return f"[{len(v)}]u16{{ " + ", ".join(str(x) for x in v) + " }"
def struct(d):
    return ".{ " + ", ".join(f".{k} = {arr(x) if isinstance(x, (list, tuple)) else csl_value(x)}"
        for k, x in d.items()) + " }"


class Rect:
    """What the two tables have in common"""

    def tile(self, x, y, prog, args):
        X, Y = self.at.text(x, y)
        return f"@set_tile_code({X}, {Y}, \"{self.csl}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params({X}){args} }});"

    def loop(self, xs, ys, text):
        """text for local columns xs = (a, b), rows ys = (a, b)"""
        return f"  for (@range(u16, {ys[0]}, {ys[1]}, 1)) |y| {{ for (@range(u16, {xs[0]}, {xs[1]}, 1)) |x| {{ {text} }} }}"

    def put_lines(self, m: RouteMap):
        for p in self.lines:
            for (x, y), c, r in p.routes(): m.add(*self.at.pt(x, y), c, self.at.route(r), p.name)


class Head(Rect):
    """rows: token rows; nt tokens per PE in nb batches; bits per weight; lo: the first token; shape: per pick column
    (blocks to its west 1 .. 2, to its east 0 .. 2); side: where the driver is, "row", "col" or None (not the first
    rectangle); lanes: which blocks beside the last pick column (the gate) take x: dict(main="w" or "e", draft=the
    other or None). Geometry here; colors come with allocate()."""

    def __init__(self, name, TC, rows, nt, nb, bits, lo, shape, at, side, model, lanes=None):
        self.name, self.TC, self.rows, self.NT, self.NB, self.BITS, self.shape, self.n, self.side, self.model = name, TC, rows, nt, nb, bits, tuple(shape), nt // nb, side, model
        assert all(w in (1, 2) and e in (0, 1, 2) for w, e in shape) and nt % nb == 0 and (self.n % 8 == 0 if bits == 6
            else self.n % (16 // bits) == 0) and self.n % 2 == 0 and self.n <= 1024
        self.yr = 1 if side == "row" else 0
        y0 = self.y0 = self.yr + 1
        self.wt = sum((w + e) * TC + 1 for w, e in shape)  # columns of blocks and picks
        self.w = self.wt + (side == "col")
        self.h = y0 + rows
        self.at = At(*at[:2], self.w, self.h, *at[2:])
        self.P, self.blocks, x = [], [], 0
        for k, (w, e) in enumerate(shape):
            P = x + w * TC
            self.P.append(P)
            for q in range(w + e):
                near = q in (w - 1, w)
                west = q < w
                xb = x + q * TC + (not west)
                arm = f"{k}{('w' if near else 'W') if west else ('e' if near else 'E')}"
                self.blocks.append(Block(xb, lo + len(self.blocks) * rows * nt, rows, nt, None, None, arm))
            x = P + 1 + e * TC
        self.cols = sorted(b.x + o for b in self.blocks for o in range(TC))
        self.gate = self.P[-1]
        last = len(shape) - 1
        lanes = lanes or dict(main="w", draft=None)
        self.lanes = {k: next(b for b in self.blocks if b.arm == f"{last}{a}") for k, a in lanes.items() if a}
        self.lane_block = self.lanes["main"]
        self.tokens = len(self.blocks) * rows * nt
        if side == "row": self.driver = (self.P[0], 0)
        if side == "col": self.driver = (self.w - 1, 0)
        # a pick PE has six input queues: its blocks' sums and the neighbours of the tournament's levels
        self.LV = min(3, 6 - max(w + e for w, e in shape))
        self.R = next(r for r in range(2, 999) if r ** self.LV >= rows)

    def allocate(self, holds, c_bus):
        """holds: [(name, colors, [local Region])]: colors that streams from outside use on these PEs; c_bus: the bus's
          color (it may leave the rectangle)"""
        TC, rows, y0, name = self.TC, self.rows, self.y0, self.name
        m = MODEL[self.model]
        reg = self.reg = ColorRegistry()
        for n, cols, regions in holds:
            if regions: reg.hold(n, cols, Scope(n, tuple(regions)))
        self.c_bus = c_bus
        self.lines, pick_scope = [], []
        for k, P in enumerate(self.P): pick_scope.append(Region(P, y0, 1, rows))
        for b in self.blocks:
            k = int(b.arm[0])
            P = self.P[k]
            west = b.arm[1] in "wW"
            near = b.arm[1] in "we"
            r = Region(b.x, y0, P + 1 - b.x, rows) if west else Region(P, y0, b.x + TC - P, rows)
            # the inner block's columns only pass the outer one's sums
            skip = () if near else (range(TC, 2 * TC) if west else range(1, TC + 1))
            c = row_reduce(r, reg, self.n, None, f"logits.{b.arm}", root=r.width - 1 if west else 0, model=m,
                root_owns=False, scope=Scope(f"r{b.arm}", (r,)), skip=skip)
            self.lines.append(Placed(f"{name}r{b.arm}", c, tuple(range(y0, y0 + rows)), var_n=False))
            b.line, b.offsets = c, range(b.x - r.x0, b.x - r.x0 + TC)
        T = Region(0, self.yr, self.w, rows + 1)
        self.mc = column_multicast(T, reg, 33, "x.line", root=0, model=m,
            scope=Scope("columns", tuple(Region(b.x, self.yr, TC, rows + 1) for b in self.blocks)))
        self.lines.append(Placed(f"{name}x", self.mc, tuple(self.cols), var_n=False))
        self.pc = reg.alloc("pick", 2 * self.LV, scope=Scope("pick", tuple(pick_scope)))
        self.cc = reg.alloc("chain", 2, scope=Scope("root", (Region(0, self.yr, self.w, 1),)))
        self._resources()

    def side_place(self, n):
        """local place of the n-th PE beside the driver (the lookup PEs)"""
        if self.side == "col": p = (self.w - 1, 1 + n)
        else: p = (self.P[0] + 1 + n, 0)
        assert p[0] < self.w and p[1] < self.h, "no place for the lookup PEs beside the driver"
        return p

    # of a root from the gate: its place in its chain
    def dist(self, x): return self.gate - 1 - x if x < self.gate else x - self.gate - 1
    # wafer coordinates of the root that takes the lanes of column o of a lane block
    def root(self, o, kind="main"): return self.at.pt(self.lanes[kind].x + o, self.yr)
    # place of column o's piece on the bus: the gate's neighbour first
    def j(self, o): return self.dist(self.lane_block.x + o)

    # ---- the tournament of a pick column: n = rows from its end
    def level(self, n): return next(q for q in range(self.LV - 1, -1, -1) if n % self.R ** q == 0)

    def pick_out(self, n):
        q = self.level(n)
        return n - self.R ** q, self.pc[2 * q + n // self.R ** q % 2]

    def pick_in(self, n):
        return [self.pick_out(n + self.R ** q)[1] if q < self.LV and n + self.R ** q < self.rows
            and self.level(n + self.R ** q) == q and n % self.R ** q == 0 else None for q in range(3)]

    def bus_tree(self, bus: Tree):
        """the bus from the gate along the root row, to every root (geometry only)"""
        pt, g = self.at.pt, self.gate
        taps = [pt(x, self.yr) for x in self.cols]
        for end in [self.cols[0]] + [self.cols[-1]] * (self.cols[-1] > g):
            bus.path([pt(g, self.yr), pt(end, self.yr)], [p for p, x in zip(taps, self.cols) if x != end
                and (x < g) == (end < g)])

    def free_ways(self, m: RouteMap, first: bool):
        """the pick columns' tournament and, in the first part, the chains of the lane blocks to the gate"""
        pt = self.at.pt
        for P in self.P:
            for n in range(1, self.rows):
                to, c = self.pick_out(n)
                Tree(pt(P, self.y0 + n)).path([pt(P, self.y0 + n), pt(P, self.y0 + to)]).put(m, c, "pick")
        if first:
            for kind, b in self.lanes.items():
                for x in range(b.x, b.x + self.TC):
                    j = self.dist(x)
                    step = 1 if x < self.gate else -1
                    Tree(pt(x, self.yr)).path([pt(x, self.yr), pt(x + step, self.yr)]).put(m, self.chain_color(kind, j),
                        f"chain {kind}")

    def chain_color(self, kind, j):
        """colors take turns along a chain; the draft chain the other way round, so the gate takes the two on different
        ones"""
        return self.cc[(j + (kind == "draft")) % 2]

    def bus_from(self, bus: Tree, way):
        """the bus goes on from a PE of its tree to this rectangle's root row (whose last PE before the row is way[-1])
        and along it"""
        a, b = self.at.pt(0, self.yr), self.at.pt(self.w - 1, self.yr)
        C = self.cols
        near, far = (a, self.at.pt(C[-1], self.yr)) if abs(way[-1][0] - a[0]) + abs(way[-1][1] - a[1]) == 1 else (b,
            self.at.pt(C[0], self.yr))
        # (not into a pick column at the end: nobody reads there)
        bus.path([*way, near, far], [p for p in (self.at.pt(x, self.yr) for x in C) if p != far])

    def _resources(self):
        r = PEResources()  # (the logits' reduce is a plain chain: two colors, one input queue per block at the pick PE)
        self.t_res = dict(x_mc=multicast_resources(r, "x", send=False), r_rd=reduce_resources(r, "r", acc=False))
        self.t_go = dict(t_go=r.task("go"))
        r = PEResources()
        self.o_mc = multicast_resources(r, "x", recv=False)
        self.o_res = dict(iq_bus=r.iq("bus"), ut_bus=r.ut("bus"), t_bus=r.task("bus"),
            iq_lane=[r.iq(f"lane{k}") for k in range(4)], ut_lane=r.ut("lane"), t_lane=r.task("lane"),
            iq_chain=r.iq("chain"), oq_chain=r.oq("chain"), ut_chain=r.ut("chain"), t_own=r.task("own"),
            t_more=r.task("more"))
        r = PEResources()
        self.p_arm = [n for n in "wWeE" if any(b.arm[1] == n for b in self.blocks)]  # in this order in the pick program
        self.p_rd = [reduce_resources(r, n, acc=False, out=False) for n in self.p_arm]
        ins = [(r.iq(f"in{k}"), r.ut(f"in{k}"), r.task(f"in{k}")) for k in range(self.LV)]
        ins += [ins[0]] * (3 - self.LV)
        # (the sums are in when the result goes out)
        self.p_res = dict(iq=[i[0] for i in ins], ut=[i[1] for i in ins], t=[i[2] for i in ins], oq=r.oq("out"),
            ut_out=self.p_rd[0]["ut"], t_out=r.task("out"))
        r = PEResources()
        q = [(r.iq(f"in{k}"), r.ut(f"first{k}"), r.task(f"first{k}")) for k in range(2)]
        self.g_res = dict(iq=[a for a, _, _ in q], ut_first=[u for _, u, _ in q], t_first=[t for _, _, t in q],
            oq=r.oq("out"), ut=r.ut("out"), t=r.task("out"), oq_k=r.oq("kind"))

    # ---- text ----
    def header(self):
        o = [p.cfg_arrays() for p in self.lines] + [f"const {self.name}_{k}_res = {csl_struct(v)};"
            for k, v in self.t_res.items()]
        ins = [self.pick_in(n) for n in range(self.rows)]
        a = lambda n, ty, v: f"const {self.name}_{n} = [{self.h}]{ty}{{ " + ", ".join(csl_value(x) for x in v) + " };"
        pad = lambda v, z: [z] * self.y0 + list(v)
        for q in range(3):
            o += [a(f"H{q}", "bool", pad([i[q] is not None for i in ins], False)),
                a(f"C{q}", "u16", pad([i[q] or 0 for i in ins], 0))]
        return o + [a("OUT", "u16", pad([0] + [self.pick_out(n)[1] for n in range(1, self.rows)], 0))]

    def tiles(self, first, lanes, res_colors, c_kind=0):
        """lanes: dict(main=[4 colors], draft=[4 colors] or absent)"""
        N, o = self.name, []
        rows = (self.y0, self.h)
        ln = {p.name: p for p in self.lines}
        kinds = {id(b): k for k, b in self.lanes.items()} if first else {}
        for b in self.blocks:
            p = ln[f"{N}r{b.arm}"]
            x0 = p.coll.region.x0
            t = self.tile("x", "y", "head",
                f", .NT = {self.NT}, .NB = {self.NB}, .BITS = {self.BITS}, .x_mc = {N}x_recv, .x_mc_res = {N}_x_mc_res, .r_rd = {p.cfg(f'x - {x0}' if x0 else 'x')}, .r_rd_res = {N}_r_rd_res, .res = {struct(self.t_go)}")
            o.append(self.loop((b.x, b.x + self.TC), rows, t))
            kind = kinds.get(id(b))
            lane = kind is not None
            keys = ("iq_bus", "ut_bus", "t_bus") if not lane else tuple(self.o_res)
            for q in range(2 if lane else 1):  # the chain's colors take turns
                xs = range(b.x, b.x + self.TC) if not lane else range(b.x + q, b.x + self.TC, 2)
                c = dict(bus=self.c_bus)
                if lane:
                    j = self.dist(xs[0])
                    c.update(lane=list(lanes[kind]), chain_out=self.chain_color(kind, j),
                        chain_in=self.chain_color(kind, j + 1))
                t = self.tile("x", self.yr, "hroot",
                    f", .TC = {self.TC}, .BITS = {self.BITS}, .LANES = {csl_value(lane)}, .x_mc = {N}x_send, .x_mc_res = {csl_struct(self.o_mc)}, .c = {struct(c)}, .res = {struct({k_: self.o_res[k_] for k_ in keys})}")
                o.append(f"  for (@range(u16, {xs[0]}, {xs[-1] + 1}, {xs.step if len(xs) > 1 else 1})) |x| {{ {t} }}")
        none = csl_struct(dict(is_reduce=True, n=self.n, acc=False, fwd=False, out=False))
        for k, P in enumerate(self.P):
            on = [f"{N}r{k}{n}" in ln for n in self.p_arm]
            res = self.p_rd + [self.p_rd[0]] * (4 - len(self.p_rd))
            arms = ", ".join(f".rd{i} = {ln[f'{N}r{k}{self.p_arm[i]}'].root_cfg() if i < len(on) and on[i] else none}, .rd{i}_res = {csl_struct(res[i])}"
                for i in range(4))
            for a, b in ((self.y0, self.y0 + 1), (self.y0 + 1, self.h)):  # the end of the column sends to the driver
                if a == b: continue
                out = str(res_colors[k]) if a == self.y0 else f"{N}_OUT[y]"
                c = f".{{ .out = {out}, .in = [3]u16{{ {N}_C0[y], {N}_C1[y], {N}_C2[y] }}, .has = [3]bool{{ {N}_H0[y], {N}_H1[y], {N}_H2[y] }} }}"
                t = self.tile(P, "y", "pick",
                    f", .NT = {self.NT}, .NB = {self.NB}, .on = [4]bool{{ {', '.join(csl_value(i < len(on) and on[i]) for i in range(4))} }}, {arms}, .c = {c}, .res = {struct(self.p_res)}")
                o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {t} }}")
            if P == self.gate and first:
                draft = "draft" in self.lanes
                gc = dict(chain=[self.chain_color("main", 0), self.chain_color("draft", 0) if draft else 0],
                    bus=self.c_bus, kind=c_kind)
                o.append("  "
                    + self.tile(P, self.yr, "gate",
                    f", .TC = {self.TC}, .DRAFT = {csl_value(draft)}, .c = {struct(gc)}, .res = {struct(self.g_res)}"))
            else: o.append("  " + self.tile(P, self.yr, "idle", ""))
        return o


class Embed(Rect):
    """A column of PEs per stream PE of the first region; rows: token rows; yr: the roots' row (local); nt tokens per
    PE; bits; pieces[c]: the stream PE that column c serves. Geometry here; colors come with allocate()."""

    def __init__(self, name, cols, rows, nt, bits, yr, at, model):
        self.name, self.w, self.rows, self.NT, self.BITS, self.yr, self.h, self.model = name, cols, rows, nt, bits, yr, rows + 1, model
        self.at = At(*at[:2], self.w, self.h, *at[2:])
        self.yt = [y for y in range(self.h) if y != yr]
        self.tokens = rows * nt
        self.pieces = list(range(cols))

    def allocate(self, holds):
        reg = self.reg = ColorRegistry()
        for n, cols, regions in holds:
            if regions: reg.hold(n, cols, Scope(n, tuple(regions)))
        e_rd = column_reduce(Region(0, 0, self.w, self.h), reg, 16, "auto", "embed", root=self.yr,
            model=MODEL[self.model], root_owns=False)
        self.lines = [Placed(f"{self.name}r", e_rd, tuple(range(self.w)), var_n=False)]
        r = PEResources()
        self.e_rd = reduce_resources(r, "e")
        self.t_res = dict(iq_id=r.iq("id"), ut_id=r.ut("id"), t_id=r.task("id"))
        r = PEResources()
        self.o_rd = reduce_resources(r, "e", out=False)
        self.o_res = dict(iq_id=r.iq("id"), ut_id=r.ut("id"), t_id=r.task("id"), oq=r.oq("lane"), ut=r.ut("lane"),
            t=r.task("lane"), oq_m=r.oq("mlane"))

    def root(self, c): return self.at.pt(c, self.yr)
    def lo(self, y): return self.NT * (y - (y > self.yr))

    def ids_from(self, ids: Tree, way):
        """the id stream goes on from a PE of its tree to one end of the root row, along it, and up and down every
        column"""
        a, b = self.root(0), self.root(self.w - 1)
        near, far = (a, b) if abs(way[-1][0] - a[0]) + abs(way[-1][1] - a[1]) == 1 else (b, a)
        ids.path([*way, near, far], [self.root(c) for c in range(self.w) if self.root(c) != far])
        for c in range(self.w):
            for e in (0, self.h - 1):
                if e != self.yr:
                    ids.path([self.root(c), self.at.pt(c, e)], [self.at.pt(c, y)
                        for y in range(min(e, self.yr), max(e, self.yr) + 1) if y not in (e, self.yr)])

    def header(self):
        """c_lanes: the lane colors of the columns, to the first region and to M (or None), set by Vocab"""
        a, b = self.c_lanes
        return [self.lines[0].cfg_arrays(),
            f"const {self.name}_lane = {arr(a)};"] + ([f"const {self.name}_mlane = {arr(b)};"] if b else [])

    def tiles(self, c_id):
        p = self.lines[0]
        c_mlane = self.c_lanes[1]
        t = self.tile("x", "y", "embed",
            f", .NT = {self.NT}, .BITS = {self.BITS}, .c_id = {c_id}, .e_rd = {p.cfg('y')}, .e_rd_res = {csl_struct(self.e_rd)}, .res = {struct(self.t_res)}")
        o = [self.loop((0, self.w), r, t) for r in runs(self.yt)]
        t = self.tile("x", self.yr, "eroot",
            f", .c_id = {c_id}, .c_lane = {self.name}_lane[x], .DRAFT = {csl_value(c_mlane is not None)}, .c_mlane = {f'{self.name}_mlane[x]' if c_mlane else 0}, .e_rd = {p.root_cfg()}, .e_rd_res = {csl_struct(self.o_rd)}, .res = {struct(self.o_res)}")
        return o + [f"  for (@range(u16, 0, {self.w}, 1)) |x| {{ {t} }}"]


class Vocab:
    """All of it. heads[0] holds the driver. Built in two steps: the ways first (`groups`: the PEs of every stream that
    leaves a rectangle, before colors are known), then, if colors are given, the colors inside the rectangles around
    those of the streams from outside, and the routes.
    colors: dict(id, e, x=[4], bus, and with drafts em, xm=[4]; res2=[..] for further head parts; req: a color the
      hash PEs send on, held free along ways["req"]; through=[(name, colors, [PEs])]: colors of other streams that
      pass the rectangles (the pools' links), held free there). Every one must be free on its ways outside the
      rectangles (`foreign`). ways (wafer coordinates, corners):
      e      {stream PE i of the first region: corners from an embedding root}           em    the same to stream PE
        i of the drafting layer M (the same root sends to one of them)
      x      {stream PE i of the last region: corners} to the root of piece i / 4 in the main lane block    xm    the
        same from M's stream PE i to the draft lane block
      ids    corners from the driver to the PE before an end of the embedding's root row
      id_taps [PE]: PEs on the tree that take the id stream too: the hash PEs of the n-gram table;   more
        [(corners, taps)]: the stream goes on from any PE on its tree to further PEs
      bus    {k: corners} from a PE of the bus tree to the PE before heads[k]'s root row, k >= 1
      res    {(k, pick column number): corners} from the column's end to the driver, k >= 1
      req    [PE]: where the hash PEs' requests pass in the head's rectangle
    source: who proposes, None, "lookup" (then look = (lookup PEs, tokens each)) or "draft" (M); limit: positions of
      the context; versions: the regions' state versions; flight: tokens under way at most"""

    def __init__(self, heads, embed, colors, ways, source=None, look=None, limit=1 << 17, versions=8, flight=FLIGHT):
        self.heads, self.embed, self.colors, self.source, self.look, self.limit, self.GMAX, self.ways = heads, embed, colors, source, look, limit, versions - 1, ways
        self.flight = flight
        assert flight > self.GMAX, "the certain token and the proposals behind it have to be under way together"
        h = heads[0]
        assert h.side and not any(q.side for q in heads[1:])
        assert (source == "lookup") == bool(look) and (source != "draft"
            or ("draft" in h.lanes and ways.get("em") and ways.get("xm")))
        self.draft = source == "draft"
        self.tokens = sum(q.tokens for q in heads)
        self.TC = h.TC
        lo = 0
        for q in heads:
            assert q.blocks[0].lo == lo and q.TC == h.TC and q.BITS == h.BITS, "the parts of the head follow each other, with the same bits (the packer gives one k to all)"
            lo += q.tokens
        self.driver = h.at.pt(*h.driver)
        self.lp = [h.side_place(n) for n in range(look[0])] if look else []
        self._pieces(ways)
        self.groups = self._groups(ways)
        if colors is None: return  # the ways alone
        self._allocate()
        self.map = RouteMap()
        for q in (*heads, embed): q.put_lines(self.map)
        self._ways(ways)
        e = self.embed
        e.c_lanes = ([self.lane("e", i) for i in e.pieces], [self.lane("em", i) for i in e.pieces] if self.draft
            else None)
        r = PEResources()
        NR = len(self.r_colors)
        self.d_res = dict(oq_id=r.oq("id"), oq_ask=r.oq("ask"), iq_r=[r.iq(f"r{k}") for k in range(NR)], iq_a=r.iq("a"),
            iq_k=r.iq("k"), ut_id=r.ut("id"), ut_r=[r.ut(f"r{k}") for k in range(NR)], ut_a=r.ut("a"), ut_k=r.ut("k"),
            t_id=r.task("id"), t_r=[r.task(f"r{k}") for k in range(NR)], t_a=r.task("a"), t_k=r.task("k"),
            t_go=r.task("go"))
        r = PEResources()
        self.l_res = dict(iq=r.iq("q"), iq_up=r.iq("up"), oq=r.oq("out"), ut=r.ut("q"), ut_up=r.ut("up"), t=r.task("q"),
            t_up=r.task("up"))
        self.check = dict(head_tokens=self.tokens, embed_tokens=embed.tokens,
            pes=sum(q.w * q.h for q in (*heads, embed)), routes=sum(len(v) for v in self.map.at.values()),
            most_colors_on_a_pe=self.map.max_colors())

    def blocks(self): return [b for h in self.heads for b in h.blocks]

    # ---- the ways, before colors ----
    def _pieces(self, ways):
        h, e = self.heads[0], self.embed
        bp = {}  # place on the bus -> piece
        for kind, key in (("main", "x"), ("draft", "xm")):
            if kind not in h.lanes or not ways.get(key): continue
            ends = {}
            for i, w in ways[key].items(): ends.setdefault(tuple(w[-1]), []).append(i)
            for o in range(self.TC):
                i = sorted(ends[h.root(o, kind)])
                assert i == list(range(i[0], i[0]
                    + 4)) and i[0] % 4 == 0, "a root takes the lanes of four stream PEs of one group"
                j = h.dist(h.lanes[kind].x + o)
                assert bp.setdefault(j,
                    i[0] // 4) == i[0] // 4, f"x of the last region and of M put different pieces at place {j} of the bus: the lanes must arrive in the same order"
        self.bus_order = [bp[j] for j in range(self.TC)]
        assert sorted(self.bus_order) == list(range(self.TC))
        for q in self.heads:
            for b in q.blocks:
                b.pieces = [self.bus_order[q.dist(b.x + o)] if b in q.lanes.values() else self.bus_order[o]
                    for o in range(self.TC)]
        at = {tuple(w[0]): i for i, w in ways["e"].items()}
        e.pieces = [at[e.root(c)] for c in range(e.w)]
        assert sorted(e.pieces) == list(range(e.w))
        if self.draft:
            assert all(tuple(ways["em"][i][0]) == e.root(c)
                for c, i in enumerate(e.pieces)), "a root sends to stream PE i of layer 0 and of M"

    def _trees(self, ways):
        h = self.heads[0]
        ids = Tree(self.driver)
        self.embed.ids_from(ids, ways["ids"])
        for corners, taps in ways.get("more", ()): ids.path(corners, taps)
        for q in ways.get("id_taps", ()): ids.tx[tuple(q)].add("RAMP")
        bus = Tree(h.at.pt(h.gate, h.yr))
        h.bus_tree(bus)
        for k, q in enumerate(self.heads[1:], 1): q.bus_from(bus, ways["bus"][k])
        assert bus.sinks() == {q.at.pt(x, q.yr) for q in self.heads
            for x in q.cols}, "the bus must end at the roots and nowhere else"
        assert ids.sinks() == {self.embed.at.pt(x, y) for x in range(self.embed.w)
            for y in range(self.embed.h)} | {tuple(q) for q in ways.get("id_taps", ())} | {p
            for w, t in ways.get("more", ()) for p in (tuple(w[-1]), *t)}
        return ids, bus

    def _groups(self, ways):
        """{name: [[PEs of a way], ..]}: each group needs one color that is free on all its PEs outside the
        rectangles"""
        self.ids, self.bus = self._trees(ways)
        g = dict(id=[sorted(self.ids.rx)], bus=[sorted(self.bus.rx)])
        for key in ("e", "x", "em", "xm") if self.draft else ("e", "x"):
            for k in range(4): g[f"{key}{k}"] = [points(w) for i, w in ways[key].items() if i % 4 == k]
        for i, key in enumerate(sorted(ways.get("res", {}))): g[f"res2.{i}"] = [points(ways["res"][key])]
        if ways.get("req"): g["req"] = [list(map(tuple, ways["req"]))]
        at = {n: {p for w in v for p in w} for n, v in g.items()}
        # groups that share a PE: their colors must differ
        self.meets = sorted((a, b) for a in g for b in g if a < b and at[a] & at[b])
        return g

    # ---- colors ----
    def _color(self, name):
        C = self.colors
        # lanes by stream PE i % 4: x and xm a list of 4; e and em one color or a list of 4
        for key in ("xm", "em", "x", "e"):
            if name[:len(key)] == key and name[len(key):].isdigit():
                v = C[key]
                return v[int(name[len(key):])] if isinstance(v, (list, tuple)) else v
        if name.startswith("res2."): return C["res2"][int(name[5:])]
        return C[name]

    def lane(self, key, i): return self._color(f"{key}{i % 4}")  # the color of stream PE i's lane

    def _holds(self, q):
        """(name, colors, [local Region]) of the streams from outside that pass the rectangle q"""
        X, Y, w, h = q.at.rect(0, 0, q.w, q.h)
        out = []
        inside = lambda pes: sorted({q.at.local(*p) for p in pes if X <= p[0] < X + w and Y <= p[1] < Y + h})
        sets = [(n, [self._color(n)], [p for way in ways_ for p in way])
            for n, ways_ in self.groups.items()] + [(n, list(c), pes) for n, c, pes in self.colors.get("through", ())]
        for n, cols, pes in sets:
            loc = inside(pes)
            if not loc: continue
            rows = {}
            for x, y in loc: rows.setdefault(y, []).append(x)
            out.append((n, cols, [Region(a, y, b - a, 1) for y, xs in rows.items() for a, b in runs(xs)]))
        return out

    def _allocate(self):
        h = self.heads[0]
        for q in self.heads: q.allocate(self._holds(q), self.colors["bus"])
        self.embed.allocate(self._holds(self.embed))
        xd, yd = h.driver
        self.c_res = [h.reg.alloc(f"result.{k}", scope=Scope(f"result {k}",
            (Region(P, 0, 1, h.y0 + 1), Region(min(P, xd), yd, abs(P - xd) + 1, 1))))[0] for k, P in enumerate(h.P)]
        self.c_res2 = {key: self.colors["res2"][i] for i, key in enumerate(sorted(self.ways.get("res", {})))}
        self.r_colors = self.c_res + [self.c_res2[k] for k in sorted(self.c_res2)]
        assert 1 <= len(self.r_colors) <= 5
        if self.look:
            (xa, ya), (xb, yb) = h.driver, self.lp[-1]
            self.lk = h.reg.alloc("lookup", 3, scope=Scope("lookup", (Region(xa, ya, xb - xa + 1, yb - ya + 1),)))
        g = h.gate
        self.c_kind = h.reg.alloc("kind", scope=Scope("kind",
            (Region(g, 0, 1, h.yr + 1), Region(min(g, xd), yd, abs(g - xd) + 1, 1))))[0] if self.draft else 0

    def _ways(self, ways):
        m, h, C = self.map, self.heads[0], self.colors
        one = lambda corners, c, who: Tree(tuple(corners[0])).path(corners).put(m, c, who)
        for i, w in ways["e"].items(): one(w, self.lane("e", i), "embedding lane")
        for i, w in ways["x"].items(): one(w, self.lane("x", i), "x lane")
        if self.draft:
            for i, w in ways["em"].items(): one(w, self.lane("em", i), "embedding lane to M")
            for i, w in ways["xm"].items(): one(w, self.lane("xm", i), "x lane of M")
            one([h.at.pt(h.gate, h.yr), h.at.pt(h.gate, h.driver[1]), self.driver], self.c_kind, "kinds")
        self.ids.put(m, C["id"], "ids")
        for k, q in enumerate(self.heads): q.free_ways(m, k == 0)
        self.bus.put(m, C["bus"], "bus")
        for k, P in enumerate(h.P):
            one([h.at.pt(P, h.y0), h.at.pt(P, h.driver[1]), self.driver], self.c_res[k], "result")
        for key, w in ways.get("res", {}).items(): one(w, self.c_res2[key], "result")
        if self.look:
            q, a = self.lk[0], self.lk[1:]
            L = [h.at.pt(*p) for p in self.lp]
            Tree(self.driver).path([self.driver, L[-1]], L[:-1]).put(m, q, "ask")
            for n, p in enumerate(L): one([p, L[n - 1] if n else self.driver], a[n % 2], "answer")

    def foreign(self):
        """{wafer (x, y): colors} of the PEs outside the rectangles that pass streams of the vocabulary"""
        own = set()
        for q in (*self.heads, self.embed):
            X, Y, w, h = q.at.rect(0, 0, q.w, q.h)
            own |= {(x, y) for x in range(X, X + w) for y in range(Y, Y + h)}
        return {p: sorted(v) for p, v in self.map.at.items() if p not in own}

    # ---- text ----
    EXPORTS = (("vw", "[*]u16"), ("stats", "[*]u32"), ("vctl", "[*]u32"), ("vprompt", "[*]u32"), ("vcnt", "[*]u32"),
        ("vlog", "[*]u32"), ("vlook", "[*]u32"))

    def header(self): return [t for q in (*self.heads, self.embed) for t in q.header()]

    def body(self, csl):
        """Tile code, then routes. csl: directory models/qwen4/csl/vocab, as the layout sees it."""
        h, C = self.heads[0], self.colors
        for q in (*self.heads, self.embed): q.csl = csl
        o = ["  // ---------------- the vocabulary: head"]
        lanes = dict(main=C["x"], draft=C.get("xm"))
        for k, q in enumerate(self.heads):
            o += q.tiles(k == 0, lanes, self.c_res if k == 0 else [self.c_res2[k, i] for i in range(len(q.P))],
                self.c_kind)
        src = {None: 0, "lookup": 1, "draft": 2}[self.source]
        d = dict(id=C["id"], r=self.r_colors, ask=self.lk[0] if self.look else 0, answer=self.lk[1] if self.look else 0,
            kind=self.c_kind)
        o.append("  "
            + h.tile(*h.driver, "driver",
            f", .PMAX = {PMAX}, .LMAX = {LMAX}, .GMAX = {self.GMAX}, .LIMIT = {self.limit}, .FLIGHT = {self.flight}, .NR = {len(self.r_colors)}, .SRC = {src}, .c = {struct(d)}, .res = {struct(self.d_res)}"))
        for n, p in enumerate(self.lp):
            cc = {"down": self.lk[0], "in": self.lk[1 + (n + 1) % 2], "out": self.lk[1 + n % 2]}
            o.append("  "
                + h.tile(*p, "lookup",
                f", .N = {self.look[1]}, .last = {csl_value(n == self.look[0] - 1)}, .c = {csl_struct(cc)}, .res = {csl_struct(self.l_res)}"))
        # (the hash PEs' programs are the integrator's)
        taps = {tuple(q) for q in self.ways.get("id_taps", ())} | {tuple(p) for w, t in self.ways.get("more", ())
            for p in (w[-1], *t)}
        busy = {h.driver, *self.lp}
        free = [p for p in ([(x, 0) for x in range(h.w)] if h.side == "row" else [(h.w - 1, y) for y in range(h.h)])
            if p not in busy and h.at.pt(*p) not in taps]
        if h.side == "row":
            o += [f"  for (@range(u16, {a}, {b}, 1)) |x| {{ {h.tile('x', 0, 'idle', '')} }}"
                for a, b in runs([x for x, _ in free])]
        else:
            o += [f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {h.tile(h.w - 1, 'y', 'idle', '')} }}"
                for a, b in runs([y for _, y in free])]
        o += ["  // ---------------- the vocabulary: embedding"] + self.embed.tiles(C["id"])
        o += [t for q in (*self.heads, self.embed) for p in q.lines for t in line_text(p, q.at)]
        lines = {}
        for q in (*self.heads, self.embed):
            for p in q.lines:
                for (x, y), c, _ in p.routes(): lines.setdefault(q.at.pt(x, y), set()).add(c)
        free = {p: {c: r for c, r in v.items() if c not in lines.get(p, ())} for p, v in self.map.at.items()}
        return o + ["  // ids, lanes, bus, chain, pick, results, kinds, lookup"] + rect_text(free)


class Host:
    """The vocabulary as the host sees it. dev: put(symbol, data [height][width][n 32-bit words], x, y, w, h),
    get(symbol, x, y, w, h, n, dtype), launch(function, *args), all blocking."""

    def __init__(self, dev, plan: Vocab): self.dev, self.p = dev, plan

    def put(self, at, sym, data, x, y, w, h):
        """local rectangle of a part; data [h][w][n]"""
        self.dev.put(sym, at.turn(np.ascontiguousarray(data).reshape(h, w, -1)), *at.rect(x, y, w, h))

    def get(self, at, sym, x, y, w, h, n, dtype=np.uint32):
        return at.back(self.dev.get(sym, *at.rect(x, y, w, h), n, dtype))

    @staticmethod
    def _u32(w):
        w = np.asarray(w, np.uint16)
        return (np.concatenate([w, np.zeros((*w.shape[:-1], 1), np.uint16)], -1) if w.shape[-1] % 2
            else w).copy().view(np.uint32)

    def load(self, head, embed, rows_at_once=32):
        """head, embed: ref/strip_engine.Table (or anything with its fields). Tokens past the last one: the packer
        repeats token 0, which can never win against it."""
        from models.qwen4.ref import strip_engine as ref  # pylint: disable=import-outside-toplevel
        p, U32 = self.p, np.uint32
        embed = embed.split(ref.EMBED_PIECE)
        for q in p.heads:
            for b in q.blocks:
                for k in range(0, q.rows, rows_at_once):
                    m = min(rows_at_once, q.rows - k)
                    self.put(q.at, "vw", np.stack([np.stack([self._u32(ref.head_words(head, b.lo + (k + r) * q.NT, q.NT,
                        q.NB, g)) for g in b.pieces]) for r in range(m)]), b.x, q.y0 + k, p.TC, m)
            self._ctl(q)
        e = p.embed
        f = np.array([2.0 ** (24 - embed.k)], np.float32).view(U32)[0]
        for a, b_ in runs(e.yt):
            for k in range(a, b_, rows_at_once):
                m = min(rows_at_once, b_ - k)
                own = lambda y: np.array([e.lo(y), f], U32).view(np.uint16)
                self.put(e.at, "vw", np.stack([np.stack([self._u32(np.concatenate([own(y),
                    ref.embed_words(embed, e.lo(y), e.NT, i)])) for i in e.pieces]) for y in range(k, k + m)]), 0, k,
                    e.w, m)
        if p.look: self.put(p.heads[0].at, "vctl", p.look[1] * np.arange(p.look[0], dtype=U32), *self._lookup())

    def _lookup(self):
        """rectangle of the lookup PEs"""
        (xa, ya), (xb, yb) = self.p.lp[0], self.p.lp[-1]
        return xa, ya, xb - xa + 1, yb - ya + 1

    def _ctl(self, q, check=False):
        do = self.put if not check else lambda at, sym, data, x, y, w, h: self._same(at, sym, data, x, y, w, h)
        for b in q.blocks:
            # [place of the root's piece on the bus, roots behind it in its chain]
            lane = q is self.p.heads[0] and b in q.lanes.values()
            do(q.at, "vctl", np.array([[[self.p.bus_order.index(b.pieces[o]), self.p.TC - 1 - q.dist(b.x + o) if lane
                else 0] for o in range(self.p.TC)]], np.uint32), b.x, q.yr, self.p.TC, 1)
        for k, P in enumerate(q.P):
            lo = [next((b.lo for b in q.blocks if b.arm == f"{k}{n}"), 0) for n in q.p_arm]
            lo += [0] * (4 - len(lo))
            do(q.at, "vctl", np.array([[[v + r * q.NT for v in lo]] for r in range(q.rows)], np.uint32), P, q.y0, 1,
                q.rows)

    def _same(self, at, sym, data, x, y, w, h):
        assert (self.get(at, sym, x, y, w, h, data.shape[2]) == data).all(), (sym, x, y)

    def barrier(self):
        """Reads something back from every PE that was written, and compares what is known. On the CS-3 a launch
        overtakes uploads to other PEs: no f_init before this."""
        p = self.p
        for q in p.heads:
            self._ctl(q, True)
            for b in q.blocks: self.get(q.at, "vw", b.x, q.y0, p.TC, q.rows, 2)
        e = p.embed
        for a, b in runs(e.yt):
            assert (self.get(e.at, "vw", 0, a, e.w, b - a, 1)[:, :, 0] == np.array([e.lo(y) for y in range(a, b)])[:,
                None]).all()
        if p.look: self.get(p.heads[0].at, "vctl", *self._lookup(), 1)

    # ---- turns ----
    def start_turn(self, prompt, max_new, stops=STOPS, guesses=0, gap=0):
        stops = (list(stops) + [0xFFFFFFFF] * 3)[:3]
        assert 0 < len(prompt) <= PMAX, "a prompt of this length goes in as several turns"
        self.ctl = np.array([len(prompt), max_new, *stops, guesses, gap, 0], np.uint32)
        self.dev.put("vprompt", np.array(prompt, np.uint32).reshape(1, 1, -1), *self.p.driver, 1, 1)
        self.dev.put("vctl", self.ctl.reshape(1, 1, -1), *self.p.driver, 1, 1)
        self.dev.launch("f_run")

    def allow(self, n):
        """The turn under way ends after n tokens in all."""
        self.ctl[1] = n
        self.dev.put("vctl", self.ctl.reshape(1, 1, -1), *self.p.driver, 1, 1)

    def end_soon(self):
        """The turn under way ends with its next token."""
        self.allow(1)

    NAMES = ("results", "generated", "done", "start", "fed_guesses", "right", "position", "next_position", "why",
        "taken_back", "questions", "answers", "old", "lost", "chained")

    def counters(self):
        """The driver's counters by name. The words are read while the driver works: after `done` they are read
        again."""
        get = lambda: dict(zip(self.NAMES, (int(v) for v in self.dev.get("vcnt", *self.p.driver, 1, 1, len(self.NAMES),
            np.uint32)[0, 0])))
        c = get()
        return get() if c["done"] else c

    def read_log(self, n):
        """(token, TSC) of the first n generated tokens of the turn (n <= the driver's log)"""
        return self.dev.get("vlog", *self.p.driver, 1, 1, 2 * n, np.uint32)[0, 0].reshape(n, 2)


# ---------------------------------------------------------------- alone, with stubs
def alone(a) -> Vocab:
    """A test program: the embedding rectangle (H columns) at the west below the stubs' rows, a column of stubs (x = H,
    rows 0 .. H - 1: each is a stream PE of the first and of the last region), TC columns for the lanes' turns, the
    head. --transpose: the head's root row is a column of the wafer, as in the place east of the grid. --parts 2: a
    second head rectangle, with its own number of rows and tokens per PE.
    --draft: the drafting layer M as a second column of stubs east of the head (csl/vocab/stub_m.csl), its x to the
    block east of the gate: from the east, so its lanes nest in the order of the main ones, as M's mirrored rows do
    on the wafer."""
    H = a["H"]
    TC = H // 4
    m = a["model"]
    draft = a["draft"]
    C = dict(id=0, e=1, x=[2, 3, 4, 5], res2=[6], bus=7, em=8, xm=[9, 10, 11, 12])
    shape = lambda v: tuple((int(x[0]), int(x[1])) for x in v.split(","))
    hx, t = H + 1 + TC, a["transpose"]
    assert not (draft and t), "the stubs of M are for the head as it is in the test, not transposed"
    h0 = Head("ha", TC, a["rows"], a["nt"], a["nb"], a["bits"], 0, shape(a["shape"]), (hx, H, a["flip"], False, t),
        a["side"], m, dict(main="w", draft="e" if draft else None))
    heads = [h0]
    ways = dict(e={}, x={}, res={}, bus={}, em={}, xm={})
    if a["parts"] == 2:
        assert not t
        h1 = Head("hb", TC, a["rows2"], a["nt2"], a["nb"], a["bits"], h0.tokens, shape(a["shape2"]),
            (hx, H + h0.h, False, False, False), None, m)
        heads.append(h1)
        ways["bus"][1] = [(hx, H + h0.yr), (hx - 1, H + h0.yr), (hx - 1, H + h0.h)]
        assert len(h1.P) == 1
        d = h0.at.pt(*h0.driver)
        P = h1.at.pt(h1.P[0], 1)
        ways["res"][1, 0] = [P, (P[0], d[1]), d]  # north through the first part, then along the driver's row
    tokens = sum(h.tokens for h in heads)
    er = -(-tokens // a["ent"])
    e = Embed("em", H, er, a["ent"], a["ebits"], 0, (0, H, False, False, False), m)
    xm = hx + h0.w                                                                                    # M's stubs
    for i in range(H):
        ways["e"][i] = [e.root(i), (i, i), (H, i)]  # nearer rows <-> columns nearer to the stubs
        if draft: ways["em"][i] = [e.root(i), (i, i), (xm, i)]
    # (from the north into a row: nearer rows <-> nearer columns; through the turning columns: the order stays)
    along = sorted(range(TC), key=lambda o: h0.root(o)[1 if t else 0], reverse=not t)
    for g in range(TC):
        r = h0.root(along[g])
        for k in range(4):
            y = 4 * g + k
            ways["x"][y] = [(H, y), (H + TC - g, y), (H + TC - g, r[1]), r] if t else [(H, y), (r[0], y), r]
    if draft:
        # from the east: nearer rows <-> columns nearer to M's stubs
        along = sorted(range(TC), key=lambda o: h0.root(o, "draft")[0])
        for g in range(TC):
            r = h0.root(along[g], "draft")
            for k in range(4):
                y = 4 * g + k
                ways["xm"][y] = [(xm, y), (r[0], y), r]
    d = h0.at.pt(*h0.driver)
    ways["ids"] = [d, (H, d[1]), (H, H)] if d[1] != H else [d, (H, H)]
    if a["ids"]: ways["more"] = [([(H, d[1]), (H, d[1] + 2)], [])]
    look = tuple(int(v) for v in a["look"].split(":")) if a["look"] and not draft else None
    return Vocab(heads, e, C, ways, "draft" if draft else "lookup" if look else None, look, a["limit"],
        flight=a.get("flight", FLIGHT))


def alone_text(a, p: Vocab, csl: str):
    H = a["H"]
    ids = (H, p.driver[1] + 2)
    xm = p.heads[0].at.rect(0, 0, p.heads[0].w, p.heads[0].h)
    xm = xm[0] + xm[2]
    W = max(q.at.rect(0, 0, q.w, q.h)[0] + q.at.rect(0, 0, q.w, q.h)[2] for q in p.heads) + p.draft
    Hh = max(q.at.rect(0, 0, q.w, q.h)[1] + q.at.rect(0, 0, q.w, q.h)[3] for q in (*p.heads, p.embed))
    Hh = max(Hh, ids[1] + 1)
    o = [f"// GENERATED by models/qwen4/gen/strip.py, the vocabulary alone with stubs. {p.check}", *p.header(),
        f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {W}, .height = {Hh} }});", "layout {",
        f"  @set_rectangle({W}, {Hh});"]
    used = set()
    for y in range(H):
        c = dict(c_in=p.lane("e", y), c_out=p.lane("x", y))
        used.add((H, y))
        o.append(f"  @set_tile_code({H}, {y}, \"{csl}/stub.csl\", .{{ .memcpy_params = memcpy.get_params({H}), .V = {p.GMAX + 1}, .STAGE = {a['stage']}, .DELAY = {a['delay']}, .c = {csl_struct(c)} }});")
        if p.draft:
            c = dict(c_in=p.lane("em", y), c_out=p.lane("xm", y))
            used.add((xm, y))
            o.append(f"  @set_tile_code({xm}, {y}, \"{csl}/stub_m.csl\", .{{ .memcpy_params = memcpy.get_params({xm}), .c = {csl_struct(c)} }});")
    if a["ids"]:
        used.add(ids)
        o.append(f"  @set_tile_code({ids[0]}, {ids[1]}, \"{csl}/stub_ids.csl\", .{{ .memcpy_params = memcpy.get_params({ids[0]}), .N = 1024, .c_id = {p.colors['id']} }});")
    for q in (*p.heads, p.embed):
        X, Y, w, h = q.at.rect(0, 0, q.w, q.h)
        used |= {(x, y) for x in range(X, X + w) for y in range(Y, Y + h)}
    idle = {}
    for x in range(W):
        for s in runs([y for y in range(Hh) if (x, y) not in used]): idle.setdefault(s, []).append(x)
    for (ya, yb), xs in idle.items():
        for xa, xb in runs(xs):
            o.append(f"  for (@range(u16, {xa}, {xb}, 1)) |x| {{ for (@range(u16, {ya}, {yb}, 1)) |y| {{ @set_tile_code(x, y, \"{csl}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}")
    ex = [f"  @export_name(\"{n}\", {t}, true);" for n, t in (*Vocab.EXPORTS, ("h", "[*]f32"),
        ("wn", "[*]f32"))] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]
    return (W, Hh), o + p.body(csl) + ex


# ---------------------------------------------------------------- in its places (docs/design.md section 5)
SLOT = 129
def slot(c, r): return SLOT * c, SLOT * r + (9 if r > 3 else 0)  # the 9 spare rows lie under slot row 3

# an example; gen/engine.py chooses them (Vocab.groups, .meets)
COLORS = dict(id=0, e=[17, 16, 17, 17], em=[16, 17, 13, 13], x=[12, 13, 16, 17], xm=[12, 13, 16, 17], bus=3, res2=[6],
    req=7)


def placed(a, plan="models/qwen4/plan/slots.json", flip=(False, False, True), colors=COLORS, links=(4, 5)) -> Vocab:
    """The production vocabulary. Head, first part: A, below the n-gram table (x 645 .. 754, y 1072 .. 1169),
    transposed: [64 | P | 32] = 97 rows, the row y = 1072 beside the n-gram table's trunk for the driver, the hash
    PEs (and with source "lookup" the lookup PEs); roots in column 645, 109 columns of tokens. Second part: C, the
    last a["rows2"] + 1 rows of the pool slot (4,7) (its three pools use the first 108), [64 | P | 64] = 129 columns.
    Embedding: B, slot (3,3) under its pools, with the spare rows (y 459 .. 524). Layer 0, layer 39 and the drafting
    layer M from plan/slots.json; flip: (layer 0, layer 39, M) mirrored north-south. x of layer 39 comes into the
    block north of the gate over x 646 .. 677, x of M into the one south of it over x 678 .. 709; the embedding's
    lanes go north to layer 0 and south to M. That nests only if M is mirrored against layers 0 and 39, as the chain
    of slots makes it. colors=None: only the ways (`Vocab.groups`). links: colors of the pools' links that pass B and
    C."""
    L = json.loads((ROOT / plan).read_text())["slots"]
    N = SLOT - 1
    H, TC = N, N // 4
    draft = a.get("source", "draft") == "draft"
    first, last, mtp = ([(x + N // 2, y + (N - r if f else r)) for r in range(SLOT) if r != N // 2]
        for (x, y), f in zip((slot(*L[0]), slot(*L[39]), slot(*L[40])), flip))
    h = Head("ha", TC, 109, a["nt"], a["nb"], a["bits"], 0, ((2, 1),), (645, 1072, True, False, True), "col", "CS3",
        dict(main="e", draft="w" if draft else None))
    heads = [h]
    ways = dict(e={}, x={}, res={}, bus={}, em={}, xm={})
    if a["rows2"]:
        yc = slot(4, 7)[1] + SLOT - 1 - a["rows2"]  # the last rows of the slot
        c = Head("hb", TC, a["rows2"], a["nt"], a["nb"], a["bits"], h.tokens, ((2, 2),),
            (slot(4, 7)[0], yc, False, False, False), None, "CS3")
        heads.append(c)
        ways["bus"][1] = [h.at.pt(h.cols[-1], 0), (645, yc)]  # up the column beside the grid, past the driver
        ways["res"][1, 0] = [c.at.pt(c.P[0], 1), c.at.pt(c.P[0], 0), (645, yc), h.at.pt(*h.driver)]
    tokens = sum(q.tokens for q in heads)
    er = -(-TOKENS // a["ent"])
    assert er + 1 <= 66, f"the embedding needs {er + 1} rows"
    e = Embed("em", H, er, a["ent"], a["ebits"], 0, (387, 459, False, False, False), "CS3")
    # layer 0 is north of B: nearer rows (south) <-> columns nearer to it (east)
    for c_, i in enumerate(sorted(range(H), key=lambda i: first[i][1])):
        x, y = e.root(c_)
        ways["e"][i] = [(x, y), (x, first[i][1]), first[i]]
        # M is south of B: nearer rows (north) <-> eastern columns, so M's rows must run the other way
        if draft: ways["em"][i] = [(x, y), (x, mtp[i][1]), mtp[i]]
    if draft:
        ys = [mtp[i][1] for c_, i in enumerate(sorted(range(H), key=lambda i: first[i][1]))]
        assert ys == sorted(ys, reverse=True), "the lanes to M do not nest: M must be mirrored against layer 0"
    for kind, src, key, x0 in (("main", last, "x", 646), ("draft", mtp, "xm", 646 + TC)):
        if kind not in h.lanes: continue
        # northern groups turn south farther east, over the n-gram table's columns into the head from the north
        roots = sorted((h.root(o, kind) for o in range(TC)), key=lambda r: r[1])
        for o, g in enumerate(sorted(range(TC), key=lambda g: src[4 * g][1], reverse=True)):
            r = roots[o]
            for i in range(4 * g, 4 * g + 4): ways[key][i] = [src[i], (x0 + o, src[i][1]), (x0 + o, r[1]), r]
    d = h.at.pt(*h.driver)
    ways["ids"] = [d, (d[0], 459), (515, 459)]
    ways["id_taps"] = []
    # four hash PEs in the driver's row, behind the place of 64 lookup PEs
    ways["more"] = [([d, h.at.pt(h.w - 1, 69)], [h.at.pt(h.w - 1, y) for y in (66, 67, 68)])]
    ways["req"] = [h.at.pt(h.w - 1, y) for y in range(70)]  # their requests go west along that row to x = 645
    look = (64, 2048) if a.get("source") == "lookup" else None
    if colors is not None:
        colors = dict(colors)
        B, Cb = e.at.rect(0, 0, e.w, e.h), (heads[1].at.rect(0, 0, heads[1].w, heads[1].h) if a["rows2"] else None)
        colors["through"] = [(f"links {n}", links, [(x, y) for x in range(X, X + w_) for y in range(Y, Y + h_)])
            for n, r in (("B", B), ("C", Cb)) if r for X, Y, w_, h_ in [r]]
    v = Vocab(heads, e, colors, ways, "draft" if draft else a.get("source"), look)
    v.short = TOKENS - tokens
    return v


def ways_only(a, flip=(False, False, True)):
    """{group: [[PEs of a way], ..]} of the production vocabulary before colors are chosen: every group needs one color
    that is free on all its PEs outside the rectangles. Inside them the colors are held by `placed(a, colors=..)`,
    which gives out the others around them."""
    return placed(a, flip=flip, colors=None).groups


def print_placed(a):
    v = placed(a)
    names = {}
    used = lambda q: q.at.rect(0, 0, q.w, q.h)
    for q in (*v.heads, v.embed):
        X, Y, w, h = used(q)
        print(f"{q.name}: x {X} .. {X + w - 1}, y {Y} .. {Y + h - 1}, {q.w * q.h:,} PEs, "
            + (f"{len(q.blocks)} blocks of {q.TC} x {q.rows} head PEs, {q.NT} tokens each: {q.tokens:,} tokens"
            if q is not v.embed else f"{q.w} columns, {q.rows} token rows, {q.NT} tokens each"))
    print(f"tokens without a place in the head: {max(0, v.short):,}")
    L = json.loads((ROOT / "models/qwen4/plan/slots.json").read_text())
    for l, (c, r) in enumerate(L["slots"]): names[c, r] = f"layer {l}" if l < 40 else "drafting layer M"
    for c, r in L["free"]: names[c, r] = "pool slot"
    own = set(v.foreign()) ^ set(v.map.at)
    area = lambda x, y: "n-gram table" if x >= 645 else next((f"slot ({x // SLOT},{r}) {names[x // SLOT, r]}"
        for r in range(9) if slot(0, r)[1] <= y < slot(0, r)[1] + SLOT), "spare rows")
    print(json.dumps(v.check))
    for n, ways_ in v.groups.items():
        by = {}
        for p in {p for w in ways_ for p in w if p not in own}: by[area(*p)] = by.get(area(*p), 0) + 1
        if by: print(f"{n} (color {v._color(n)}): " + "; ".join(f"{k} {c} PEs" for k, c in sorted(by.items())))
    far = lambda w: len(points(w))
    print("longest ways: embedding lane", max(far(w) for w in v.ways["e"].values()), "x lane",
        max(far(w) for w in v.ways["x"].values()), "id", far(v.ways["ids"]))


# ---------------------------------------------------------------- what fits where
ROOM = 49152 - 512                                      # bytes of a PE without the least stack
# bytes of a program without its tables, measured by tools/strip_size.sh (rounded up): what it needs besides w and the
# buffers below
HEAD_REST, EMBED_REST = 6200, 5300
# cycles per weight, products and scales (simulator, tests/micro/run_vocab.py, at the sizes of docs/vocab.md)
RATE = {8: 0.83, 6: 1.62, 5: 0.722, 4: 0.78}


def head_bytes(nt, nb, bits):
    n = nt // nb
    L = 3 * (n // 8) if bits == 6 else n // (16 // bits)
    return 2 * (nt + nb * 64 * L) + 4 * n * min(nb, 2) + 2 * (n + (L if bits == 6 else 0)) + HEAD_REST


def most_tokens(bits, nb):
    """tokens a head PE takes"""
    u = {8: 2, 6: 8, 5: 3, 4: 4}[bits] * nb
    u *= 1 if u % 2 == 0 else 2
    return max(t for t in range(u, 2048, u) if t // nb <= 1024 and head_bytes(t, nb, bits) <= ROOM)


def arrangements():
    print("a head PE (model, 1 % from the links):")
    best = {}
    for bits in (8, 6, 5, 4):
        nb = max((1, 2, 3, 4), key=lambda q: (most_tokens(bits, q), -q))
        nt = best[bits] = most_tokens(bits, nb)
        print(json.dumps(dict(bits=bits, tokens=nt, batches=nb, bytes=head_bytes(nt, nb, bits),
            cycles=round(nt * 64 * RATE[bits], -2), rows_of_32_needed=-(-TOKENS // nt),
            without_a_place_in_A=max(0, TOKENS - 327 * nt))))
    print("embedding in B, 128 columns of 16 values, a scale each:")
    for bits in (8, 5, 4, 3):
        nt = (ROOM - EMBED_REST) // (2 * (1 + bits))
        rows = -(-TOKENS // nt) + 1
        print(json.dumps(dict(bits=bits, tokens=nt, rows=rows, rows_left_in_B=66 - rows)))
    print("head 8 bits, embedding 4 bits, where the head's rows of 32 PEs are (A: [64 | P | 32] x 109 = 327; another rectangle of 129 columns: [64 | P | 64], 4 a row, one row for the roots):")
    # linked
    nt = 616
    need = -(-TOKENS // nt)
    e16, e64 = 66 - (-(-TOKENS // 4330) + 1), 66 - (-(-TOKENS // (4 * ((ROOM - EMBED_REST - 200) // 34))) + 1)
    for name, lines in (("A alone", 327), (f"A and the {e16} rows B has left (embedding as built)", 327
            + 4 * (e16 - 1)),
            (f"A and the {e64} rows B would have left with 64 values in an embedding PE (model, not built)", 327
            + 4 * (e64 - 1)), ("A and 20 rows of 129 elsewhere", 327 + 76)):
        print(json.dumps(dict(where=name, rows_of_32=lines, tokens=lines * nt,
            missing_tokens=max(0, TOKENS - lines * nt), missing_rows_of_32=max(0, need - lines),
            missing_rows_of_129=max(0, -(-(need - lines) // 4)))))


def _main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arrangements", action="store_true")
    p.add_argument("--placed", action="store_true",
        help="the production vocabulary in its places: checks every way, prints what the other PEs must leave free")
    p.add_argument("--H", type=int, default=8, help="stream PEs of a region (hidden / 16)")
    p.add_argument("--shape", default="11,10",
        help="per pick column the blocks to its west and to its east: 22 = [2 TC | P | 2 TC]")
    p.add_argument("--side", default="row", choices=["row", "col"])
    p.add_argument("--rows", type=int, default=6, help="token rows of the head")
    p.add_argument("--nt", type=int, default=16)
    p.add_argument("--nb", type=int, default=2, help="batches")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--shape2", default="10")
    p.add_argument("--flip", action="store_true", help="the head mirrored along its pieces")
    p.add_argument("--rows2", type=int, default=3)
    p.add_argument("--nt2", type=int, default=24)
    p.add_argument("--transpose", action="store_true")
    p.add_argument("--ent", type=int, default=24, help="tokens of an embedding PE")
    p.add_argument("--ebits", type=int, default=4)
    p.add_argument("--look", default="2:64", help="lookup PEs : tokens each, or empty")
    p.add_argument("--ids", action="store_true", help="a stub of a hash PE at the driver's id stream")
    p.add_argument("--flight", type=int, default=FLIGHT, help="tokens under way at most")
    p.add_argument("--draft", action="store_true", help="the drafting layer M proposes (stubs of M)")
    p.add_argument("--source", default="draft", help="placed: draft, lookup or none")
    p.add_argument("--limit", type=int, default=128)
    p.add_argument("--stage", type=int, default=600)
    p.add_argument("--delay", type=int, default=4000, help="cycles of the stub's pass")
    p.add_argument("--model", default="SIM")
    p.add_argument("--out")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--channels", type=int, default=1)
    a = vars(p.parse_args())
    if a["arrangements"]:
        arrangements()
        return
    if a["placed"]:
        print_placed(a)
        return
    s = alone(a)
    d = ROOT / a["out"]
    d.mkdir(parents=True, exist_ok=True)
    (W, h), text = alone_text(a, s, os.path.relpath(ROOT / "models/qwen4/csl/vocab", d))
    (d / "layout.csl").write_text("\n".join(text) + "\n")
    (d / "plan.json").write_text(json.dumps(a))
    ch = a["channels"]
    print(json.dumps(dict(out=a["out"], size=[W, h], **s.check, foreign=len(s.foreign()),
        segments={p.name: p.coll.info.get("segment") for q in (*s.heads, s.embed) for p in q.lines
        if p.coll.kind == "reduce"})))
    if a["compile"]:
        k = -(-h // ch)
        assert ch == 1 or (k >= 2 and h - (ch - 1) * k >= 2), "the simulator dies with so few rows per channel"
        sys.exit(subprocess.run(["cslc", f"{a['out']}/layout.csl", "--arch=wse3", f"--fabric-dims={W + 7},{h + 2}",
            "--fabric-offsets=4,1", "--memcpy", f"--channels={ch}", "-o", f"{a['out']}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": _main()
