#!/usr/bin/env python3
"""The regions of the whole model on the wafer, joined by hand-offs of the hidden vector (docs/design.md section 7).

    python3 models/gemma4/gen/wafer.py --out hw/gemma4 --strip 253 --draft 20:128:16:16:339                production: 15 regions of 176 x 176 cells, all 30 layers, the vocabulary strip (tokens per row)
                                                                                                           with the closed token loop, and the drafter's array (cell columns west of its relays, cell rows,
                                                                                                           slots of the window layers and of the full layer, first row)
    python3 models/gemma4/gen/wafer.py --out hw/gemma4-layers                                              the layers alone; the host gives and takes the hidden vectors
    python3 models/gemma4/gen/wafer.py --W 44 --H 16 --ex 8 --win 6:4:20 --path 10w,00w,01w,11w --layers .. --out build/ring      a small one for the simulator

Slots: the wafer is a grid of slots, as wide as a region and as high as a region with its band row and window pool (177 x 234: 4 x 5 slots). A region with a full-attention layer takes a second slot
for that layer's pool. Slot rows are mirrored in turn (0 turned upside down, 1 not, ..), so that cell rows face each other across the borders 0|1 and 2|3 and pools across 1|2 and 3|4.

Hand-offs: stream PE i of a region sends its 16 values to stream PE i of the next region, through routers only. The regions are neighbours:
  same slot row               along the PE's own row
  across a border             out along the own row to a column of its own, over the border, back along the mirrored row. The farther a row is from the border, the farther out its column, so
                              the ways lie in each other and one color is enough. Half of the rows go out to the west of both stream columns, half to the east.
Every hand-off has one color for all its rows, chosen free of the colors of every PE it crosses; hand-offs that share a PE have different ones.
`paths()` gives every way as a list of PEs; the layout text holds it as loops; tests/check_wafer.py executes the text and compares.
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
from framework.gen.collectives import MEMCPY_COLORS, N_COLORS, Route, csl_route, csl_value            # noqa: E402
from framework.gen.emit import Place, runs                                                 # noqa: E402
from framework.gen.simulator import cslc_args                                              # noqa: E402
from models.gemma4.gen.drafter import DrafterPlan                                          # noqa: E402
from models.gemma4.gen.pool import tap_route                                               # noqa: E402
from models.gemma4.gen.region import RegionPlan                                            # noqa: E402
from models.gemma4.gen.strip import Strip                                                  # noqa: E402

WAFER = (755, 1170)                              # PEs a program can use
SWITCHABLE = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17)          # colors whose routers can have switches
# slot column, slot row, kind of the region (w: two window layers, f: a window and a full-attention layer) in layer order: gen/../plan/floorplan_search.py, first and last region in slot
# column 3, beside the strip that is left for embedding, vocabulary head and token loop
PATH = [(3, 0, "w"), (2, 0, "w"), (2, 1, "f"), (1, 0, "w"), (0, 0, "w"), (0, 1, "f"), (1, 1, "w"), (1, 2, "w"), (0, 3, "f"), (1, 3, "w"), (1, 4, "w"), (2, 4, "f"), (3, 4, "w"), (3, 3, "w"),
        (3, 2, "f")]
BLOCKS = dict(w="wmwm", f="wmfm")


class InLoop(Place):
    """Where the regions of one kind and orientation sit, inside a loop over them: GX, GY are the loop's constants (GY: the row of local y = 0). Equal PEs of different regions share
    an image only if one statement of the layout places them (docs/design.md section 7)."""

    def __init__(self, flip): super().__init__(0, 0, 0, flip)
    def x(self, e): return f"GX + {e}"
    def y(self, e): return f"GY - ({e})" if self.flip else f"GY + {e}"


@dataclass
class HandOff:
    """Region a -> region a + 1"""
    a: int
    kind: str                                    # 'row' or 'over'
    xa: int; xb: int                             # stream columns
    rows: list                                   # per stream PE i: (y of the sender, y of the receiver)
    near: list                                   # stream PEs in the order of their distance from the border
    color: int = -1


class WaferPlan:
    def __init__(self, W=176, H=176, path=PATH, model="CS3", experts=128, win=None, full=None, blocks=BLOCKS, size=None, strip=0, draft=None):
        self.W, self.H, self.path, self.model, self.experts, self.blocks = W, H, [tuple(p) for p in path], model, experts, dict(blocks)
        kw = dict(win=tuple(win)) if win else {}
        self.win, self.full = win, full
        kinds = {k for _, _, k in self.path}
        self.strip_par, self.draft_par = strip, tuple(draft) if draft else None
        self.type = {k: RegionPlan(W, H, blocks[k], model, looped=bool(strip), experts=experts, full=(tuple(full) if full else (234, 562)) if "f" in blocks[k] else (), **kw) for k in sorted(kinds)}
        self.RW, self.RH = W + 1, H + 1
        self.SH = self.type["w"].TH if "w" in self.type else self.type["f"].RH + 1 + self.type["f"].win[0]          # height of a slot
        self.SW = self.RW
        self.cols, self.rows = 1 + max(x for x, _, _ in self.path), 1 + max(y for _, y, _ in self.path)
        self.regions, self.at, self.slots = [], [], {}
        for r, (sx, sy, k) in enumerate(self.path):
            p = self.type[k]
            assert p.TH in (self.SH, 2 * self.SH), (k, p.TH, self.SH)
            two = p.TH == 2 * self.SH
            flip = sy % 2 == 0
            ext = (sy - 1 if flip else sy + 1) if two else None                                                   # the pool side: up if turned upside down
            for y in (sy,) + ((ext,) if two else ()):
                assert 0 <= y and (sx, y) not in self.slots, f"slot {(sx, y)} of region {r} is taken by region {self.slots.get((sx, y))}"
                self.slots[(sx, y)] = r
                self.rows = max(self.rows, y + 1)
            self.regions.append(p)
            self.at.append(Place(sx * self.SW, min(sy, ext if two else sy) * self.SH, p.TH, flip))
        self.width, self.height = size or (self.cols * self.SW + (H // 4 + 2 if strip else 0), self.rows * self.SH)
        assert self.cols * self.SW + (H // 4 + 2 if strip else 0) <= self.width and self.rows * self.SH <= self.height
        self.hand = [self._hand_off(r) for r in range(len(self.path) - 1)]
        busy = self._color()
        self.strip = self._strip(busy) if strip else None

    # ---- hand-offs ----
    def _hand_off(self, r) -> HandOff:
        (xa, ya, _), (xb, yb, _) = self.path[r], self.path[r + 1]
        p = self.regions[r]
        col = lambda q: self.at[q].xy(p.XC, 0)[0]
        ys = [tuple(self.at[q].xy(0, y)[1] for q in (r, r + 1)) for y in p.cell_y]
        if ya == yb:
            assert abs(xa - xb) == 1 and all(a == b for a, b in ys), (r, "regions of a slot row are neighbours")
            return HandOff(r, "row", col(r), col(r + 1), ys, list(range(self.H)))
        assert abs(ya - yb) == 1 and abs(xa - xb) <= 1, (r, "a hand-off goes to a neighbouring slot")
        near = sorted(range(self.H), key=lambda i: abs(ys[i][0] - ys[i][1]))
        return HandOff(r, "over", col(r), col(r + 1), ys, near)

    def out_column(self, h: HandOff, k: int) -> int:
        """The column over the border of the k-th nearest row"""
        return min(h.xa, h.xb) - (k // 2 + 1) if k % 2 == 0 else max(h.xa, h.xb) + (k // 2 + 1)

    def paths(self, h: HandOff):
        """Per stream PE: the PEs of its way, sender first"""
        out = [None] * self.H
        line = lambda a, b: range(a, b, 1 if b > a else -1)
        for k, i in enumerate(h.near):
            ya, yb = h.rows[i]
            if h.kind == "row": out[i] = [(x, ya) for x in line(h.xa, h.xb)] + [(h.xb, yb)]; continue
            c = self.out_column(h, k)
            out[i] = [(x, ya) for x in line(h.xa, c)] + [(c, y) for y in line(ya, yb)] + [(x, yb) for x in line(c, h.xb)] + [(h.xb, yb)]
        return out

    @staticmethod
    def routes(way):
        """PE -> Route of one way"""
        d = {(1, 0): ("WEST", "EAST"), (-1, 0): ("EAST", "WEST"), (0, 1): ("NORTH", "SOUTH"), (0, -1): ("SOUTH", "NORTH")}          # step: side it arrives on, side it leaves by
        out = {}
        for n, p in enumerate(way):
            rx = "RAMP" if n == 0 else d[(p[0] - way[n - 1][0], p[1] - way[n - 1][1])][0]
            tx = "RAMP" if n == len(way) - 1 else d[(way[n + 1][0] - p[0], way[n + 1][1] - p[1])][1]
            out[p] = Route(rx, (tx,))
        return out

    def _color(self):
        """One color per hand-off: free on every PE it crosses, and different from the other hand-offs' there."""
        busy = {}                                                                             # PE -> colors
        for p, at in zip(self.regions, self.at):
            for (x, y), cs in region_colors(p).items(): busy[at.xy(x, y)] = cs
        taken = {}
        self.longest = []
        for h in self.hand:
            ways = self.paths(h)
            pes = [q for w in ways for q in w]
            assert len(set(pes)) == len(pes), f"hand-off {h.a}: ways cross"
            no = set(MEMCPY_COLORS)
            for q in pes: no |= busy.get(q, set()) | taken.get(q, set())
            free = [c for c in range(N_COLORS) if c not in no]
            assert free, f"hand-off {h.a}: no free color"
            h.color = free[0]
            for q in pes: taken.setdefault(q, set()).add(h.color)
            self.longest.append(max(len(w) for w in ways) - 1)
        for q, cs in taken.items(): busy.setdefault(q, set()).update(cs)
        return busy

    # ---- the vocabulary strip ----
    def _strip(self, busy) -> Strip:
        """Beside the last slot column, where the first and the last region are."""
        x0 = self.cols * self.SW
        ends = []
        for r in (0, len(self.regions) - 1):
            assert self.path[r][0] == self.cols - 1, "the first and the last region are beside the strip"
            p, at = self.regions[r], self.at[r]
            ends.append((at.xy(p.XC, 0)[0], [at.xy(0, y)[1] for y in p.cell_y]))
        first, last = ends
        RE = first[1][0] + (1 if first[1][0] > first[1][-1] else -1)                            # beyond stream PE 0 of the first region
        RH = last[1][-1] + (1 if last[1][-1] > last[1][0] else -1)                              # beyond the last stream PE of the last region
        yd = self.height // 2 if self.height // 2 not in (RE, RH) else self.height // 2 + 1

        def free(xs, ys, n):
            no = set(MEMCPY_COLORS)
            for x in range(*xs):
                for y in ys: no |= busy.get((x, y), set())
            c = [c for c in range(N_COLORS) if c not in no]
            assert len(c) >= n, f"{len(c)} colors free on the ways between the strip and a region, {n} needed"
            return tuple(c[:n])
        s = free((first[0], x0), first[1], 4)
        l = free((last[0], x0), last[1], 1)
        draft = None
        if self.draft_par:
            west, rows, sw, sf, y0 = self.draft_par
            draft = dict(west=west, rows=rows, slots=(sw, sf), y0=y0, kv=self._taps(busy, x0 - 1, y0, rows))
        q = Strip(self.H, x0, self.height, self.strip_par, first, last, (RE, RH, yd), dict(s=s, l=l), self.regions[0].YC - 1, self.model, draft,
                  min([p.full[0] * p.full[1] for p in self.regions if p.full] or [1 << 18]))
        if q.draft:
            for xy, c in q.draft.colors(): assert xy[0] >= x0 or c not in busy.get(xy, ()), ("the drafter's array", xy, c)
        return q

    def _taps(self, busy, xr, y0, rows):
        """The last region's trains of keys and values to the drafter's relay column xr: along the last page rows, then down or up to the array's ends. -> their colors (window layer, full layer)"""
        r = len(self.regions) - 1
        p, at = self.regions[r], self.at[r]
        assert p.kinds == "wf", "the last region has the two layers that the drafter reads"
        self.tap_ways, colors = [], []
        for y, xs in p.taps():
            y, xs = at.xy(0, y)[1], [at.xy(x, 0)[0] for x in xs]
            end = y0 if y < y0 else y0 + rows
            assert xs == sorted(xs) and xs[-1] < xr and not y0 <= y <= y0 + rows
            up = [(xr, k) for k in (range(y + 1, end) if y < y0 else range(y - 1, end, -1))]
            no = set(MEMCPY_COLORS) | set(colors)
            for q in [(x, y) for x in range(xs[0], xr + 1)] + up + [(xr, k) for k in range(y0, y0 + rows + 1)]: no |= busy.get(q, set())
            c = next(c for c in SWITCHABLE if c not in no)
            colors.append(c); self.tap_ways.append((c, y, xs, xr, [k for _, k in up]))
        for (c, *_), pool in zip(self.tap_ways, (p.wpool, p.fpool)): pool.tap = (c, "TAP")
        p.cut = lambda x, y: f"TAP and {x} >= {xr - self.draft_par[0]} and {y} >= {y0} and {y} <= {y0 + rows}"
        for c, y, xs, _, col in self.tap_ways:
            for q in [(x, y) for x in range(xs[0], xr + 1)] + [(xr, k) for k in col]: busy.setdefault(q, set()).add(c)
        return tuple(colors)

    def tap_text(self):
        o = ["  // keys and values of the last two layers, to the drafter's array: at every PE those from the west, then its own (csl/tap.csl)"]
        for c, y, xs, xr, col in self.tap_ways:
            put = lambda x, y, rx, tx, own=False: tap_route(x, y, rx, tx, c, own)
            o.append("  " + put(xs[0], y, "RAMP", "EAST", True))
            for a, b in runs(xs[1:]): o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ {put('x', y, 'WEST', 'EAST', True)} }}")
            for a, b in runs([x for x in range(xs[0], xr) if x not in xs]): o.append(f"  for (@range(u16, {a}, {b}, 1)) |x| {{ {put('x', y, 'WEST', 'EAST')} }}")
            on, back = ("SOUTH", "NORTH") if y < self.draft_par[4] else ("NORTH", "SOUTH")
            o.append("  " + put(xr, y, "WEST", on))
            for a, b in runs(col): o.append(f"  for (@range(u16, {a}, {b}, 1)) |y| {{ {put(xr, 'y', back, on)} }}")
        return o

    # ---- layout ----
    def hand_text(self, h: HandOff):
        """The routes of a hand-off as loops"""
        put = lambda x, y, rx, tx: f"@set_color_config({x}, {y}, @get_color({h.color}), {csl_route(Route(rx, (tx,)))});"
        o = [f"  // hand-off of region {h.a} to {h.a + 1}, color {h.color}, {max(len(w) for w in self.paths(h)) - 1} hops at most"]
        if h.kind == "row":
            e = h.xb > h.xa
            rx, tx = ("WEST", "EAST") if e else ("EAST", "WEST")
            a, b = (h.xa + 1, h.xb) if e else (h.xb + 1, h.xa)
            for y0, y1 in runs([y for y, _ in h.rows]):
                o.append(f"  for (@range(u16, {y0}, {y1}, 1)) |y| {{ {put(h.xa, 'y', 'RAMP', tx)} {put(h.xb, 'y', rx, 'RAMP')} for (@range(u16, {a}, {b}, 1)) |x| {{ {put('x', 'y', rx, tx)} }} }}")
            return o
        down = h.rows[0][1] > h.rows[0][0]
        v_in, v_out = ("NORTH", "SOUTH") if down else ("SOUTH", "NORTH")
        for side in (0, 1):                                                                    # ways west and east of both stream columns, the nearest rows first
            ks = list(range(side, self.H, 2))
            out, back = ("WEST", "EAST") if side == 0 else ("EAST", "WEST")
            # runs of ways whose rows follow one another without a gap (the mid row is not a cell row)
            seq = [(k, *h.rows[h.near[k]]) for k in ks]
            part = [[seq[0]]]
            for q in seq[1:]: part[-1].append(q) if abs(q[1] - part[-1][-1][1]) == 2 else part.append([q])
            for g in part:
                k0, ya0, yb0 = g[0]
                sa = (1 if len(g) < 2 or g[1][1] > ya0 else -1)
                y = lambda base, s: f"{base} + 2 * m" if s > 0 else f"{base} - 2 * m"
                c0 = self.out_column(h, k0)
                c = f"{c0} - m" if side == 0 else f"{c0} + m"
                o.append(f"  for (@range(u16, {len(g)})) |m| {{ const ya = {y(ya0, sa)}; const yb = {y(yb0, -sa)}; const c = {c};")
                # out along the own row, back along the mirrored one: every PE between the stream column and the column over the border
                for yy, xs, rx0, tx0, rxm, txm in (("ya", h.xa, "RAMP", out, back, out), ("yb", h.xb, out, "RAMP", out, back)):
                    o.append(f"    {put(xs, yy, rx0, tx0)}")
                    lo, hi = ("c + 1", str(xs)) if side == 0 else (str(xs + 1), "c")
                    o.append(f"    for (@range(u16, {lo}, {hi}, 1)) |x| {{ {put('x', yy, rxm, txm)} }}")
                o.append(f"    {put('c', 'ya', back, v_out)} {put('c', 'yb', v_in, back)}")
                o.append(f"    for (@range(u16, {'ya + 1, yb' if down else 'yb + 1, ya'}, 1)) |y| {{ {put('c', 'y', v_in, v_out)} }}")
                o.append("  }")
        return o

    def header(self):
        """Constants of both kinds of regions; a constant they both have must be the same."""
        seen, o = {}, []
        for p in self.type.values():
            for line in "\n".join(p.header()).split("\n"):
                if not line.startswith("const "): o.append(line); continue
                n = line.split()[1].rstrip(":")
                if n in seen: assert seen[n] == line, f"constant {n} differs between the region kinds"
                else: seen[n] = line; o.append(line)
        return o

    def layout(self, csl_dir: str) -> str:
        p0 = self.regions[0]
        st, n = self.strip, len(self.regions)
        o = [f"// GENERATED by models/gemma4/gen/wafer.py: {n} regions, W {self.W} H {self.H}. Do not edit.", *self.header()]
        if st:
            o += st.header() + [f"const LANE_IN = [{p0.RH}]u16{{ " + ", ".join(map(str, st.first_colors(p0.RH, p0.cell_y))) + " };          // the first region's stream PEs: colors of the embedding's lanes"]
        o += p0.frame(self.width, self.height)
        o.append("  // ---------------- the regions: stream PEs one region after the other (their hand-offs differ), everything else by kind and orientation")
        for r, (p, at) in enumerate(zip(self.regions, self.at)):
            ho = dict(recv=r > 0 or bool(st), c_in=self.hand[r - 1].color if r else "LANE_IN[y]" if st else 0, send=r < n - 1 or bool(st), c_out=self.hand[r].color if r < n - 1 else st.lanes["l"][0] if st else 0)
            o += p.tiles(csl_dir, at, "stream", ho, head=bool(st) and r == n - 1)
        groups = {}
        for r, at in enumerate(self.at): groups.setdefault((self.path[r][2], at.flip), []).append(r)
        for (k, flip), rs in groups.items():
            xs, ys = [self.at[r].xy(0, 0)[0] for r in rs], [self.at[r].xy(0, 0)[1] for r in rs]
            arr = lambda v: f"[{len(v)}]u16{{ " + ", ".join(map(str, v)) + " }"
            o += [f"  // regions {', '.join(map(str, rs))}: {self.blocks[k]}{', mirrored' if flip else ''}", f"  for (@range(u16, {len(rs)})) |n| {{",
                  f"    const GXS = {arr(xs)}; const GYS = {arr(ys)}; const GX = GXS[n]; const GY = GYS[n];" + (f" const TAP = {csl_value(n - 1 in rs)}{f' and n == {rs.index(n - 1)}' if n - 1 in rs else ''};" if self.draft_par else ""), *self.type[k].tiles(csl_dir, InLoop(flip), "rest"), "  }"]
        o += self.idle(csl_dir)                                                                # (a PE's program comes before its routes)
        if st: o += st.body(csl_dir)
        for h in self.hand: o += self.hand_text(h)
        if self.draft_par: o += self.tap_text()
        names = {}
        for e, t in (*p0.EXPORTS, *(Strip.EXPORTS if st else ()), *(DrafterPlan.EXPORTS if self.draft_par else ())):
            assert names.setdefault(e, t) == t, f"symbol {e} has two types"
        return "\n".join(o + p0.tail(names.items())) + "\n"

    def idle(self, csl_dir):
        """PEs outside every region"""
        t = lambda: f"@set_tile_code(x, y, \"{csl_dir}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }});"
        o = ["  // PEs outside the regions"]
        boxes = [(sx * self.SW, sy * self.SH, self.SW, self.SH) for sx in range(self.cols) for sy in range(self.rows) if (sx, sy) not in self.slots]
        x1 = self.cols * self.SW + (self.strip.width if self.strip else 0)
        if self.width > x1: boxes.append((x1, 0, self.width - x1, self.height))
        if self.height > self.rows * self.SH: boxes.append((0, self.rows * self.SH, self.cols * self.SW, self.height - self.rows * self.SH))
        return o + [f"  for (@range(u16, {y}, {y + h}, 1)) |y| {{ for (@range(u16, {x}, {x + w}, 1)) |x| {{ {t()} }} }}" for x, y, w, h in boxes]

    def to_json(self):
        return dict(W=self.W, H=self.H, path=self.path, model=self.model, experts=self.experts, win=self.win, full=self.full, blocks=self.blocks, size=[self.width, self.height], strip=self.strip_par, draft=self.draft_par,
                    hand=[dict(a=h.a, kind=h.kind, color=h.color, hops=n) for h, n in zip(self.hand, self.longest)])


def region_colors(p: RegionPlan):
    """PE (local) -> colors in use, everything a region's generator routes"""
    used = {}
    take = lambda x, y, cs: used.setdefault((x, y), set()).update(cs)
    for l in p.lines.values():
        for (x, y), c, _ in l.routes(): take(x, y, (c,))
    for j, x in enumerate(p.cell_x): take(x, p.YC, (*p.ex, *((p.ga[p.side(j)[0]],) if p.side(j) else ())))
    for y in (p.YC - 1, p.YC): take(p.XC, y, (p.tg,))
    take(p.XC, p.YC, p.ga)
    if p.band:
        for x in p.cell_x:
            for y in range(p.YC, p.RH + 1): take(x, y, p.links)
        for q in (p.wpool, p.fpool):
            if not q: continue
            for l in q.lines.values():
                for (x, y), c, _ in l.routes(): take(x, y, (c,))
            for x in p.cell_x:
                if q.band_role(x)[0]:
                    for y in range(p.RH, q.yf + 1 if q is p.fpool else p.RH + 2): take(x, y, (q.ret,))
    return used


def plan_from_json(d) -> WaferPlan:
    return WaferPlan(d["W"], d["H"], [tuple(p) for p in d["path"]], d["model"], d["experts"], d["win"], d["full"], d["blocks"], tuple(d["size"]), d.get("strip") or 0, d.get("draft"))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--W", type=int, default=176); a.add_argument("--H", type=int, default=176); a.add_argument("--model", default="CS3", choices=["SIM", "CS3"])
    a.add_argument("--ex", type=int, default=128); a.add_argument("--win", default=""); a.add_argument("--full", default="")
    a.add_argument("--path", default="", help="slot column, slot row, kind of every region: 10w,00w,..")
    a.add_argument("--blocks", default="", help="blocks of the kinds, w=wm,f=wmfm"); a.add_argument("--strip", default=0, type=int, help="vocabulary strip: tokens per row"); a.add_argument("--draft", default="", help="the drafter's array: WEST:ROWS:SW:SF:Y0")
    a.add_argument("--out", required=True); a.add_argument("--compile", action="store_true"); a.add_argument("--channels", type=int, default=1)
    a = a.parse_args()
    ints = lambda s: tuple(int(v) for v in s.split(":")) if s else None
    path = [(int(p[0]), int(p[1]), p[2]) for p in a.path.split(",")] if a.path else PATH
    blocks = dict(b.split("=") for b in a.blocks.split(",")) if a.blocks else BLOCKS
    w = WaferPlan(a.W, a.H, path, a.model, a.ex, ints(a.win), ints(a.full), blocks, None if a.path else WAFER, a.strip, ints(a.draft))
    d = ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(w.layout(os.path.relpath(ROOT / "models/gemma4/csl", d)))
    (d / "plan.json").write_text(json.dumps(w.to_json(), indent=1) + "\n")
    print(json.dumps(dict(out=a.out, regions=len(w.regions), size=[w.width, w.height], slot=[w.SW, w.SH], hand=[(h.kind, h.color, n) for h, n in zip(w.hand, w.longest)], hops=sum(w.longest), **(dict(strip=dict(x0=w.strip.x0, rows=[w.strip.RE, w.strip.RH, w.strip.yd], lanes=w.strip.lanes, tokens=w.strip.tokens, **w.strip.check)) if w.strip else {}))))
    if a.compile:
        sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", *cslc_args(w.width, w.height, a.channels), "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
