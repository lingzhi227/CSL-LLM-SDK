#!/usr/bin/env python3
"""The whole model on the wafer: regions one above the other, hand-offs of the hidden vector, the token loop (docs/design.md sections 3 and 8).

    python3 models/muse/gen/wafer.py --out hw/muse --draft '{"kind": "dflash"}'                              production (models/muse/tools/build.sh)
    python3 models/muse/gen/wafer.py --out hw/muse-plain                                                     the same without the drafter
    python3 models/muse/gen/wafer.py --H 8 --nh 1 --ns 2 --spare 0 --layers 1,1 --head 40 --emb 4:30 --look 3:64 --no-pool --out build/ring [--compile]         a small closed loop for the simulator

Regions are mirrored in turn: the even ones have their pool on top, so cell rows or pools face each other at every seam, and the ways of a hand-off (stream PE i of a region to stream PE i of the next one,
routers only) lie in each other: out along the own row to a column of its own, over the seam, back along the mirrored row; the farther a row is from the seam, the farther out its column. Half of the rows
go west, half east. One color per hand-off, free on every PE it crosses. `paths()` gives every way as a list of PEs; tests/check_draft_routes.py executes the text of small wafers and follows the streams, framework/tools/route_check.py checks every router of the production layout (tools/build.sh).
Results: the last region's norm PE -> the driver, one color: east along the mid row to a column beside the strip, up, and west.
With a drafter (docs/drafter.md): lanes from the stream PEs of every region along the cells to the first column of its strip, color LANE, and two ways between the driver and the drafter's centre PE (commands,
drafts), in the last column. The drafter itself is an object of its own (`drafters`): gen/draft.py, or gen/draft_stub.py for tests of everything around it.
"""
import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import MEMCPY_COLORS, N_COLORS, Route, csl_route            # noqa: E402
from framework.gen.emit import Place, runs                                                 # noqa: E402
from models.muse.gen.front import Front                                                    # noqa: E402
from models.muse.gen.pool import PoolPlan                                                  # noqa: E402
from models.muse.gen.region import RegionPlan, add_shape_args, shape_of                    # noqa: E402
from models.muse.gen.shape import PROD, REGIONS                                            # noqa: E402

WAFER = (755, 1170)                              # PEs a program can use
LANE = 9                                         # color of the lanes to the drafter: free on all cells east of a stream column


def make_drafter(spec, wafer):
    """spec: dict(kind, parameters of the class ..). The class: __init__(spec, wafer); centre (x, y); colors() -> {PE: colors}; header(), body(csl dir) -> lines; EXPORTS"""
    if spec is None: return None
    if spec["kind"] == "stub": from models.muse.gen.draft_stub import Stub as cls
    else: from models.muse.gen.draft import Drafter as cls
    return cls(spec, wafer)
OPP = dict(NORTH="SOUTH", SOUTH="NORTH", EAST="WEST", WEST="EAST")


def way_routes(way):
    """PE -> Route of a stream through neighbouring PEs, RAMP to RAMP"""
    out, d = {}, []
    for a, b in zip(way, way[1:]): d.append({(1, 0): "EAST", (-1, 0): "WEST", (0, 1): "SOUTH", (0, -1): "NORTH"}[(b[0] - a[0], b[1] - a[1])])
    for n, p in enumerate(way): out[p] = Route("RAMP" if n == 0 else OPP[d[n - 1]], ("RAMP" if n == len(way) - 1 else d[n],))
    return out


def line(a, b):
    """coordinates from a to b, both included"""
    return list(range(a, b, 1 if b > a else -1)) + [b]


@dataclass
class HandOff:
    """Region a -> region a + 1"""
    a: int
    x: int                                       # stream column
    rows: list                                   # per stream PE i: (y of the sender, y of the receiver)
    near: list                                   # stream PEs in the order of their distance from the seam
    color: int = -1


class WaferPlan:
    """layers: per region the number of layers; nws: words of its cells; rows: page rows of its KV pool (0: no pool, the attention output is zero), PG: pages of a page row and KV group;
    head: tokens per column of the last region's vocabulary head; emb: (embedding columns, tokens of each); look: (lookup PEs, tokens of each)"""

    def __init__(self, shape, layers, nws, head, emb, look, rows=None, PG=377, model="CS3", size=None, pool_par=None, draft=None, sum16=False):
        self.shape, self.layers, self.nws, self.head, self.emb, self.look, self.model = shape, list(layers), list(nws), head, emb, look, model
        n = len(self.layers)
        self.rows, self.PG, self.pool_par = list(rows or [0] * n), PG, dict(pool_par or {})
        self.sum16 = sum16                                                 # f16 sums inside the cells' tiles
        self.draft = draft                                                 # the drafter's description, or None
        lane = LANE if draft else -1
        last = n - 1
        self.regions = [RegionPlan(nl, nw, shape, model, looped=True, link=self.rows[r] > 0, head=head if r == last else 0, result=r == last, lane=lane, sum16=sum16) for r, (nl, nw) in enumerate(zip(self.layers, self.nws))]
        self.RW, self.RH = shape.W + 1, shape.H + 1
        self.XS = self.RW                                                  # the strip's west edge
        self.XR = self.XS + Front.width_of(emb[0])                          # the column of the results
        self.width = size[0] if size else max(self.XR + 1, shape.groups * PG if any(self.rows) else 0)
        self.pools = [PoolPlan(shape, k, PG, model, p.links, self.width, **(dict(looped=True, stamps=False) | self.pool_par)) if k else None for k, p in zip(self.rows, self.regions)]
        self.at, y = [], 0
        for r, p in enumerate(self.regions):
            h = self.RH + (self.pools[r].height if self.pools[r] else 0)
            self.at.append(Place(0, y, h, r % 2 == 0))
            y += h
        self.used = y
        busy0 = self._region_busy(0)
        self.front = Front(self.RH, shape.YC, self.regions[0].cell_y, emb[0], emb[1], look, model, no=self._row_colors(0) | ({lane} if draft else set()), lane=lane)
        self.height = size[1] if size else self.used
        assert self.XR < self.width and self.used <= self.height, (self.XR, self.width, self.used, self.height)
        self.hand = [self._hand_off(r) for r in range(n - 1)]
        self.drafter = make_drafter(draft, self)
        self._color(busy0)

    # ---- geometry ----
    def fat(self): return Place(self.XS, self.at[0].y0, self.at[0].height, self.at[0].flip)        # the strip is placed like region 0

    def _hand_off(self, r) -> HandOff:
        p = self.regions[r]
        ys = [tuple(self.at[q].xy(0, y)[1] for q in (r, r + 1)) for y in p.cell_y]
        near = sorted(range(p.H), key=lambda i: abs(ys[i][0] - ys[i][1]))
        return HandOff(r, p.XC, ys, near)

    def out_column(self, h: HandOff, k: int) -> int:
        """The column over the seam of the k-th nearest row"""
        return h.x - (k // 2 + 1) if k % 2 == 0 else h.x + (k // 2 + 1)

    def paths(self, h: HandOff):
        """Per stream PE: the PEs of its way, sender first"""
        out = [None] * len(h.rows)
        for k, i in enumerate(h.near):
            ya, yb = h.rows[i]
            c = self.out_column(h, k)
            out[i] = [(x, ya) for x in line(h.x, c)] + [(c, y) for y in line(ya, yb)[1:]] + [(x, yb) for x in line(c, h.x)[1:]]
        return out

    def result_way(self):
        p, a = self.regions[-1], self.at[-1]
        x0, y0 = a.xy(p.XC, p.YC)
        xd, yd = self.fat().xy(self.front.XD, self.front.YC)
        return [(x, y0) for x in line(x0, self.XR)] + [(self.XR, y) for y in line(y0, yd)[1:]] + [(x, yd) for x in line(self.XR, xd)[1:]]

    def lanes(self):
        """All lanes: from the stream PEs to the first column of the strips"""
        return [[at.xy(x, y) for x in range(p.XC, self.XS + 1)] for p, at in zip(self.regions, self.at) for y in p.cell_y] if self.draft else []

    def command_way(self):
        """driver -> centre PE of the drafter, by the last column"""
        (xd, yd), (xc, yc), xl = self.fat().xy(self.front.XD, self.front.YC), self.drafter.centre, self.width - 1
        return [(x, yd) for x in line(xd, xl)] + [(xl, y) for y in line(yd, yc)[1:]] + [(x, yc) for x in line(xl, xc)[1:]]

    def begun_way(self):
        """the embedding's root PE in the tag's row -> driver: along that row, and one row further"""
        f, fa = self.front, self.fat()
        return [fa.xy(x, f.YC - 1) for x in range(f.XD + 1)] + [fa.xy(f.XD, f.YC)]

    # ---- colors ----
    def _region_busy(self, r):
        """PE (wafer) -> colors, everything region r, its pool, links and band route"""
        p, at, u = self.regions[r], self.at[r], {}
        take = lambda x, y, cs: u.setdefault(at.xy(x, y), set()).update(cs)
        for l in p.lines.values():
            for (x, y), c, _ in l.routes(): take(x, y, (c,))
        for y in (p.YC - 1, p.YC): take(p.XC, y, (p.tg,))
        if self.pools[r]:
            for x in p.cell_x:
                for y in range(p.YC, p.RH + 1): take(x, y, p.links)
            for (x, y), cs in self.pools[r].routes.at.items(): take(x, y + self.RH, cs)
        return u

    def _row_colors(self, r):
        """colors on the region's cells in the way of the embedding"""
        p, u = self.regions[r], set()
        for l in p.lines.values():
            for (x, y), c, _ in l.routes():
                if y != p.YC and x >= p.XC: u.add(c)
        u |= set(p.links) | {p.tg}
        return u

    def _color(self, busy0):
        busy = {}
        for r in range(len(self.regions)):
            for q, cs in (busy0 if r == 0 else self._region_busy(r)).items(): busy.setdefault(q, set()).update(cs)
        fa = self.fat()
        for (x, y), cs in self.front.colors_at().items(): busy.setdefault(fa.xy(x, y), set()).update(cs)
        for y in self.front.cell_y:
            for x in range(self.regions[0].XC, self.RW + 1): busy.setdefault(self.at[0].xy(x, y), set()).add(self.front.eo)
        if self.drafter:
            for way in self.lanes():
                for q in way:
                    assert LANE not in busy.get(q, ()) or q == way[-1], f"the lanes' color is in use at {q}"
                    busy.setdefault(q, set()).add(LANE)
            for q, cs in self.drafter.colors().items(): busy.setdefault(q, set()).update(cs)
        taken = {}

        def pick(pes, who):
            assert len(set(pes)) == len(pes), f"{who}: ways cross"
            no = set(MEMCPY_COLORS)
            for q in pes: no |= busy.get(q, set()) | taken.get(q, set())
            free = [c for c in range(N_COLORS) if c not in no]
            assert free, f"{who}: no free color"
            for q in pes: taken.setdefault(q, set()).add(free[0])
            return free[0]
        self.longest = []
        for h in self.hand:
            ways = self.paths(h)
            h.color = pick([q for w in ways for q in w], f"hand-off {h.a}")
            self.longest.append(max(len(w) for w in ways) - 1)
        w = self.result_way()
        self.c_res = self.front.cres = pick(w, "results")
        self.regions[-1].rs = self.c_res
        self.longest.append(len(w) - 1)
        if self.drafter:
            w = self.command_way()
            self.front.c_cmd, self.front.c_dr = self.c_draft = pick(w, "commands"), pick(w, "drafts")
            self.front.c_begun = pick(self.begun_way(), "region 0's reports")
        self.most = max(len(busy.get(q, ())) + len(taken.get(q, ())) for q in set(busy) | set(taken))

    # ---- layout ----
    def hand_text(self, h: HandOff):
        """The routes of a hand-off as loops"""
        put = lambda x, y, rx, tx: f"@set_color_config({x}, {y}, @get_color({h.color}), {csl_route(Route(rx, (tx,)))});"
        o = [f"  // hand-off of region {h.a} to {h.a + 1}, color {h.color}, {max(len(w) for w in self.paths(h)) - 1} hops at most"]
        down = h.rows[0][1] > h.rows[0][0]
        v_in, v_out = ("NORTH", "SOUTH") if down else ("SOUTH", "NORTH")
        n = len(h.rows)
        for side in (0, 1):                                                                    # ways west and east of the stream column, the nearest rows first
            ks = list(range(side, n, 2))
            out, back = ("WEST", "EAST") if side == 0 else ("EAST", "WEST")
            seq = [(k, *h.rows[h.near[k]]) for k in ks]                                         # runs of ways whose rows follow one another without a gap (the mid row is not a cell row)
            part = [[seq[0]]]
            for q in seq[1:]: part[-1].append(q) if abs(q[1] - part[-1][-1][1]) == 2 and abs(q[2] - part[-1][-1][2]) == 2 else part.append([q])
            for g in part:
                k0, ya0, yb0 = g[0]
                sa = (1 if len(g) < 2 or g[1][1] > ya0 else -1)
                sb = (1 if len(g) < 2 or g[1][2] > yb0 else -1)
                y = lambda base, s: f"{base} + 2 * m" if s > 0 else f"{base} - 2 * m"
                c0 = self.out_column(h, k0)
                c = f"{c0} - m" if side == 0 else f"{c0} + m"
                o.append(f"  for (@range(u16, {len(g)})) |m| {{ const ya = {y(ya0, sa)}; const yb = {y(yb0, sb)}; const c = {c};")
                for yy, rx0, tx0, rxm, txm in (("ya", "RAMP", out, back, out), ("yb", out, "RAMP", out, back)):
                    o.append(f"    {put(h.x, yy, rx0, tx0)}")
                    lo, hi = ("c + 1", str(h.x)) if side == 0 else (str(h.x + 1), "c")
                    o.append(f"    for (@range(u16, {lo}, {hi}, 1)) |x| {{ {put('x', yy, rxm, txm)} }}")
                o.append(f"    {put('c', 'ya', back, v_out)} {put('c', 'yb', v_in, back)}")
                o.append(f"    for (@range(u16, {'ya + 1, yb' if down else 'yb + 1, ya'}, 1)) |y| {{ {put('c', 'y', v_in, v_out)} }}")
                o.append("  }")
        return o

    def way_text(self, way, color, what):
        """one way as its straight pieces"""
        r = way_routes(way)
        o, i = [f"  // {what}, color {color}, {len(way) - 1} hops"], 0
        while i < len(way):
            j = i
            while j + 1 < len(way) and r[way[j + 1]] == r[way[i]]: j += 1
            (xa, ya), (xb, yb) = way[i], way[j]
            x0, x1, y0, y1 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
            body = f"@set_color_config({'x' if x1 > x0 else x0}, {'y' if y1 > y0 else y0}, @get_color({color}), {csl_route(r[way[i]])});"
            if y1 > y0: body = f"for (@range(u16, {y0}, {y1 + 1}, 1)) |y| {{ {body} }}"
            if x1 > x0: body = f"for (@range(u16, {x0}, {x1 + 1}, 1)) |x| {{ {body} }}"
            o.append("  " + body)
            i = j + 1
        return o

    def embed_text(self):
        """the embedding's lanes: from the strip's root PEs through the region's cells to the stream PEs"""
        at, p, c = self.at[0], self.regions[0], self.front.eo
        put = lambda x, y, r: f"@set_color_config({at.x(x)}, {at.y(y)}, @get_color({c}), {csl_route(at.route(r))});"
        o = [f"  // the embedding's lanes to the stream PEs, color {c}"]
        for a, b in runs(p.cell_y):
            o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {put(p.XC, 'y', Route('EAST', ('RAMP',)))} for (@range(u16, {p.XC + 1}, {self.RW}, 1)) |x| {{ {put('x', 'y', Route('EAST', ('WEST',)))} }} {put(self.RW, 'y', Route('RAMP', ('WEST',)))} }}")
        return o

    def lane_text(self):
        o = [f"  // the lanes to the drafter, color {LANE}"]                                          # (the PE at the end of a lane takes it: its program's layout has that route)
        for p, at in zip(self.regions, self.at):
            for a, b in runs(p.cell_y):
                put = lambda x, rx: f"@set_color_config({x}, {at.y('y')}, @get_color({LANE}), {csl_route(Route(rx, ('EAST',)))});"
                o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {put(p.XC, 'RAMP')} for (@range(u16, {p.XC + 1}, {self.RW}, 1)) |x| {{ {put('x', 'WEST')} }} }}")
        return o

    def header(self):
        """Constants of all regions; a constant they share must be the same."""
        seen, o = {}, []
        for p in self.regions + [q for q in self.pools if q]:
            for text in "\n".join(p.header()).split("\n"):
                if not text.startswith("const "): o.append(text); continue
                n = text.split()[1].rstrip(":")
                if n in seen: assert seen[n] == text or n.startswith(("mid_", "norm_")), f"constant {n} differs between regions: {text[:200]}"
                else: seen[n] = text; o.append(text)
        return o + self.front.header() + (self.drafter.header() if self.drafter else [])

    def layout(self, d: str) -> str:
        n = len(self.regions)
        o = [f"// GENERATED by models/muse/gen/wafer.py: {n} regions, {self.layers} layers, W {self.shape.W} H {self.shape.H}. Do not edit.", *self.header()]
        o += RegionPlan.frame(self.width, self.height)
        for r, (p, at) in enumerate(zip(self.regions, self.at)):
            o.append(f"  // ---------------- region {r}: {p.nl} layers{', mirrored' if at.flip else ''}")
            ho = dict(recv=True, c_in=self.hand[r - 1].color if r else self.front.eo, send=r < n - 1, c_out=self.hand[r].color if r < n - 1 else 0)
            o += p.tiles(d, at, ho)
            if self.pools[r]:
                o += self.pools[r].body(d, at, self.RH, self.width)
                o += p.link_routes(at)
        o += self.front.body(d, self.fat(), self.regions[0].YC - 1)
        o += self.idle(d)
        if self.drafter: o += self.drafter.body(d)
        for h in self.hand: o += self.hand_text(h)
        o += self.embed_text()
        o += self.way_text(self.result_way(), self.c_res, "the results")
        if self.drafter:
            w = self.command_way()
            o += self.lane_text() + self.way_text(w, self.c_draft[0], "commands to the drafter") + self.way_text(w[::-1], self.c_draft[1], "drafts to the driver")
            o += self.way_text(self.begun_way(), self.front.c_begun, "region 0's reports to the driver")
        names = {}
        pool = [e for p in self.pools if p for e in p.EXPORTS]
        for e, t in (*RegionPlan.EXPORTS, *RegionPlan.HEAD_EXPORTS, *Front.EXPORTS, *pool, *(self.drafter.EXPORTS if self.drafter else ())): assert names.setdefault(e, t) == t, f"symbol {e} has two types"
        return "\n".join(o + RegionPlan.tail(names.items())) + "\n"

    def idle(self, d):
        """PEs without a role: beside region 0's strip, beside the other regions' rows (until the drafter's strips stand there), and below"""
        t = f"@set_tile_code(x, y, \"{d}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }});"
        o, boxes = ["  // PEs without a role"], []
        x1 = self.XS + self.front.width
        for r, at in enumerate(self.at):
            y0 = min(at.xy(0, 0)[1], at.xy(0, self.RH - 1)[1])
            if self.drafter and r: continue                                     # the drafter fills the strips
            boxes.append((x1 if r == 0 else self.RW, y0, self.width - (x1 if r == 0 else self.RW), self.RH))
        if self.height > self.used: boxes.append((0, self.used, self.width, self.height - self.used))
        for x, y, w, h in boxes:
            if w and h: o.append(f"  for (@range(u16, {y}, {y + h}, 1)) |y| {{ for (@range(u16, {x}, {x + w}, 1)) |x| {{ {t} }} }}")
        return o

    def to_json(self):
        from dataclasses import asdict
        return dict(shape=asdict(self.shape), layers=self.layers, nws=self.nws, head=self.head, emb=list(self.emb), look=list(self.look) if self.look else None, model=self.model, size=[self.width, self.height],
                    rows=self.rows, PG=self.PG, pool_par=self.pool_par, draft=self.draft, sum16=self.sum16, hand=[dict(a=h.a, color=h.color, hops=n) for h, n in zip(self.hand, self.longest)], result=dict(color=self.c_res, hops=self.longest[-1]), most_colors=self.most)


def plan_from_json(d) -> WaferPlan:
    from models.muse.gen import qtile
    from models.muse.gen.shape import Shape
    qtile.SUM16 = d.get("sum16", False)                                        # the packed steps and the twin follow the program
    return WaferPlan(Shape(**d["shape"]), d["layers"], d["nws"], d["head"], tuple(d["emb"]), tuple(d["look"]) if d["look"] else None, d["rows"], d["PG"], d["model"], tuple(d["size"]), d["pool_par"], d.get("draft"), d.get("sum16", False))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_shape_args(a)
    a.add_argument("--layers", default="", help="per region, e.g. 1,1"); a.add_argument("--nws", default="", help="words of the cells, per region"); a.add_argument("--head", type=int, default=324)
    a.add_argument("--emb", default="125:1617"); a.add_argument("--look", default="64:2048"); a.add_argument("--model", default="CS3", choices=["SIM", "CS3"]); a.add_argument("--no-pool", action="store_true")
    a.add_argument("--rows", default="", help="page rows of the pools, per region"); a.add_argument("--PG", type=int, default=377, help="pages of a page row and KV group"); a.add_argument("--pool", default="", help="further parameters of gen/pool.PoolPlan, kvw=..,keep=..")
    a.add_argument("--draft", default="", help="a drafter: json, e.g. '{\"kind\": \"stub\"}'")
    a.add_argument("--sum16", action="store_true", help="f16 sums inside the cells' tiles")
    a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true"); a.add_argument("--channels", type=int, default=1)
    a = a.parse_args()
    ints = lambda s, c=",": tuple(int(v) for v in s.split(c)) if s else None
    s = shape_of(a)
    layers = ints(a.layers) or tuple(e - b for b, e, _ in REGIONS)
    nws = ints(a.nws) or (17104,) * (len(layers) - 1) + (15904,)
    rows = ints(a.rows) or tuple(n for _, _, n in REGIONS)
    par = dict((k, int(v)) for k, v in (q.split("=") for q in a.pool.split(",") if q))
    w = WaferPlan(s, layers, nws, a.head, ints(a.emb, ":"), ints(a.look, ":"), None if a.no_pool else rows, a.PG, a.model, WAFER if s == PROD else None, par, json.loads(a.draft) if a.draft else None, a.sum16)
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(w.layout(os.path.relpath(ROOT / "models/muse/csl", d)))
    (d / "plan.json").write_text(json.dumps(w.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, regions=len(w.regions), size=[w.width, w.height], used=w.used, hand=[(h.color, n) for h, n in zip(w.hand, w.longest)], result=(w.c_res, w.longest[-1]), embed=w.front.eo, most_colors=w.most)))
    if a.compile:
        assert 2 * a.channels <= w.height
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={w.width + 7},{w.height + 2}", "--fabric-offsets=4,1", "--memcpy", f"--channels={a.channels}", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
