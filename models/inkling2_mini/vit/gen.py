#!/usr/bin/env python3
"""The encoder region's layout (shape.py, docs/encoder.md).

    python3 -m models.inkling2_mini.vit.gen --out build/e1 [--compile]                 small and alone, for the simulator
    python3 -m models.inkling2_mini.vit.gen --shape INKLING --out hw/vit                full size and alone, for the CS-3

A wafer generator makes a Region at its place and puts tiles() and routes() into its layout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import Route, csl_route, csl_struct, csl_value   # noqa: E402
from framework.gen.emit import RouteMap                                         # noqa: E402
from models.inkling2_mini.vit import shape                                      # noqa: E402
from models.inkling2_mini.vit.shape import CTL, N, Shape                        # noqa: E402

# colors: d1, d2: sums down the columns (two in turn); u1, u2: north to the cells; x: along the rows; s: sums along the rows; n, nu: the norms; t: thirds of a head; v1, v2: between the root rows (two in turn)
C = dict(d1=(0, 1), d2=(2, 3), u1=4, u2=5, x=6, s=(7, 8), n=(9, 11), nu=12, t=(13, 14, 15), v1=(16, 17), v2=(18, 19))


class Region:
    """x0, y0: the first cell"""

    def __init__(self, s: Shape, x0=0, y0=0):
        self.s, self.x0, self.y0 = s, x0, y0
        self.map = RouteMap()
        H, W, (R0, R1, R2) = s.H, s.W, s.R
        add = lambda x, y, c, rx, *tx: self.map.add(x0 + x, y0 + y, c, Route(rx, tuple(tx)), "encoder")
        last = (H - 1) % 2
        for x in range(W):
            for y in range(H - 1):
                for d in ("d1", "d2"): add(x, y, C[d][y % 2], "RAMP", "SOUTH"); add(x, y + 1, C[d][y % 2], "NORTH", "RAMP")
            for d, a, n in (("d2", 0, R0), ("d1", R0, R1)):             # the column's sums to every root row of their kind
                add(x, H - 1, C[d][last], "RAMP", "SOUTH")
                for r in range(a + n): add(x, H + r, C[d][last], "NORTH", *(("RAMP",) if r >= a else ()), *(("SOUTH",) if r < a + n - 1 else ()))
            for u, r in (("u1", R0), ("u2", 0)):                        # north to all cells
                add(x, H + r, C[u], "RAMP", "NORTH")
                for y in range(1, H + r): add(x, y, C[u], "SOUTH", *(("RAMP",) if y < H else ()), "NORTH")
                add(x, 0, C[u], "SOUTH", "RAMP")
            for v, a, b in (("v1", R0 + 1, R0 + R1), ("v2", 1, sum(s.R))):
                for r in range(a, b): add(x, H + r, C[v][r % 2], "RAMP", "NORTH"); add(x, H + r - 1, C[v][r % 2], "SOUTH", "RAMP")
            for r in range(R0 + R1):
                t = x % N
                for k in range(N):
                    if k == t: add(x, H + r, C["t"][k], "RAMP", *(("WEST",) if t > 0 else ()), *(("EAST",) if t < N - 1 else ()))
                    elif k < t: add(x, H + r, C["t"][k], "WEST", "RAMP", *(("EAST",) if t < N - 1 else ()))
                    else: add(x, H + r, C["t"][k], "EAST", "RAMP", *(("WEST",) if t > 0 else ()))
        for y in range(H):
            add(W, y, C["x"], "RAMP", "WEST")
            for x in range(W): add(x, y, C["x"], "EAST", "RAMP", *(("WEST",) if x else ()))
            for x in range(W): add(x, y, C["s"][x % 2], "RAMP", "EAST"); add(x + 1, y, C["s"][x % 2], "WEST", "RAMP")
            add(W, y, C["n"][y % 2], "RAMP", "SOUTH"); add(W, y + 1, C["n"][y % 2], "NORTH", "RAMP")
            add(W, y, C["nu"], "SOUTH", "RAMP", *(("NORTH",) if y else ()))
        add(W, H, C["nu"], "RAMP", "NORTH")
        self._check()

    def _check(self):
        s, m, X, Y = self.s, self.map, self.x0, self.y0
        cells = [Y + y for y in range(s.H)]
        for x in (0, s.W - 1):
            assert [q[1] for q in m.trace(X + x, Y + s.H + s.R[0], C["u1"])] == cells == [q[1] for q in m.trace(X + x, Y + s.H, C["u2"])]
            assert m.trace(X + x, Y + s.H - 1, C["d1"][(s.H - 1) % 2]) == [(X + x, Y + s.H + s.R[0] + r) for r in range(s.R[1])]
            assert m.trace(X + x, Y + s.H - 1, C["d2"][(s.H - 1) % 2]) == [(X + x, Y + s.H + r) for r in range(s.R[0])]
        assert len(m.trace(X + s.W, Y, C["x"])) == s.W and len(m.trace(X + s.W, Y + s.H, C["nu"])) == s.H

    def tiles(self, d, rel="models/inkling2_mini/vit/csl"):
        """tile code; d: directory of vit/csl as the layout sees it"""
        s, X, Y = self.s, self.x0, self.y0
        H, W, (R0, R1, R2) = s.H, s.W, s.R
        base = dict(B=s.B)
        dims = dict(HD=s.hd, FF=s.ff, PIX=s.pix)

        def tile(prog, xs, ys, **kw):
            """xs, ys: (first, end, step)"""
            v = ", ".join(f".{k} = {csl_struct(q) if isinstance(q, dict) else repr(q) if isinstance(q, float) else csl_value(q)}" for k, q in kw.items())
            loop = lambda n, r, o: f"for (@range(u16, {r[0] + o}, {r[1] + o}, {r[2]})) |{n}| {{ "
            return f"  {loop('y', ys, Y)}{loop('x', xs, X)}@set_tile_code(x, y, \"{d}/{prog}.csl\", .{{ .memcpy_params = memcpy.get_params(x), {v} }}); }} }}" if xs[0] < xs[1] and ys[0] < ys[1] else ""
        o = [f"  // ---- the image encoder: {asdict(s)}"]
        cols = [((0, 1, 1), dict(FIRST=True, s_in=0, s_out=C["s"][0])), ((1, W, 2), dict(FIRST=False, s_in=C["s"][0], s_out=C["s"][1])), ((2, W, 2), dict(FIRST=False, s_in=C["s"][1], s_out=C["s"][0]))]
        rows = [((0, 1, 1), True, 0), ((1, H, 2), False, 1), ((2, H, 2), False, 0)]
        for ys, top, p in rows:
            for xs, q in cols:
                c = dict(x=C["x"], u1=C["u1"], u2=C["u2"], d1_in=C["d1"][1 - p], d1_out=C["d1"][p], d2_in=C["d2"][1 - p], d2_out=C["d2"][p], s_in=q["s_in"], s_out=q["s_out"])
                o.append(tile("cell", xs, ys, **dims, OUT=s.out, LAYERS=s.LAYERS, H=H, SLOTS=s.SLOTS, TOP=top, FIRST=q["FIRST"], c=c, **base))
            o.append(tile("stream", (W, W + 1, 1), ys, LAYERS=s.LAYERS, OUT=s.out, GRID=s.GRID, XB=s.XB, CTL=CTL, TOP=top, c=dict(x=C["x"], s_in=C["s"][(W - 1) % 2], n_in=C["n"][1 - p], n_out=C["n"][p], nu=C["nu"]), **base))
        o.append(tile("norm", (W, W + 1, 1), (H, H + 1, 1), B=s.B, INV=1.0 / s.D, EPS=s.EPS, c=dict(n_in=C["n"][(H - 1) % 2], nu=C["nu"])))
        last = (H - 1) % 2
        for t in range(N):
            a, b = [k for k in range(N) if k != t]
            ts = dict(t_out=C["t"][t], t_a=C["t"][a], t_b=C["t"][b])
            for r in range(R0):
                o.append(tile("mix", (t, W, N), (H + r, H + r + 1, 1), **dims, LAYERS=s.LAYERS, R=R0, T=t, c=dict(d2=C["d2"][last], u2_in=C["v2"][(r + 1) % 2], u2_out=C["v2"][r % 2] if r else C["u2"], **ts), **base))
            for k in range(R1):
                r = R0 + k
                o.append(tile("turn", (t, W, N), (H + r, H + r + 1, 1), **dims, LAYERS=s.LAYERS, H=H, R=R1, PAIRS=s.HD // 2, SCALE=float(math.log2(math.e) / math.sqrt(s.HD)), T=t, LAST=k == R1 - 1,
                              c=dict(d1=C["d1"][last], u1_in=C["v1"][(r + 1) % 2] if k < R1 - 1 else 0, u1_out=C["v1"][r % 2] if k else C["u1"], u2_in=C["v2"][(r + 1) % 2], u2_out=C["v2"][r % 2], **ts), **base))
        for k in range(R2):
            r = R0 + R1 + k
            o.append(tile("pixels", (0, W, 1), (H + r, H + r + 1, 1), PIX=s.pix, CAP=s.CAP, LAST=k == R2 - 1, c=dict(v_in=C["v2"][(r + 1) % 2], v_out=C["v2"][r % 2]), **base))
        return [t for t in o if t]

    def busy(self): return set(self.map.at) | {(self.x0 + x, self.y0 + y) for x in range(self.s.W) for y in range(self.s.rows)} | {(self.x0 + self.s.W, self.y0 + y) for y in range(self.s.H + 1)}

    def idle(self, d):
        """the corner under the stream column"""
        s, X, Y = self.s, self.x0, self.y0
        return [f"  for (@range(u16, {Y + s.H + 1}, {Y + s.rows}, 1)) |y| {{ @set_tile_code({X + s.W}, y, \"{d}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({X + s.W}) }}); }}"] if s.rows > s.H + 1 else []

    def routes(self):
        """@set_color_config lines: rectangles of equal routes with steps of 1, 2 or 3 columns or rows"""
        by = defaultdict(list)
        for (x, y), cs in self.map.at.items():
            for c, r in cs.items(): by[c, r].append((x, y))
        o = ["  // routes of the image encoder"]
        for (c, r), ps in sorted(by.items(), key=lambda q: (q[0][0], str(q[0][1]))):
            rows = defaultdict(list)
            for x, y in ps: rows[y].append(x)
            same = defaultdict(list)
            for y, xs in rows.items(): same[tuple(_steps(sorted(xs)))].append(y)
            for xss, ys in same.items():
                for xs in xss:
                    for ya, yb, yk in _steps(sorted(ys)):
                        o.append(f"  for (@range(u16, {ya}, {yb}, {yk})) |y| {{ for (@range(u16, {xs[0]}, {xs[1]}, {xs[2]})) |x| {{ @set_color_config(x, y, @get_color({c}), {csl_route(r)}); }} }}")
        return o


def _steps(v):
    """a sorted list as (first, end, step) pieces"""
    out, i = [], 0
    while i < len(v):
        j, k = i + 1, (v[i + 1] - v[i] if i + 1 < len(v) else 1)
        while j < len(v) and v[j] - v[j - 1] == k: j += 1
        if j - i == 2 and k > 1: j = i + 1; k = 1
        out.append((v[i], v[j - 1] + 1, k)); i = j
    return out


EXPORTS = (("weights", "[*]f16"), ("ctl", "[*]u32"), ("pic", "[*]u32"), ("place", "[*]u32"), ("x", "[*]f32"), ("lp", "[*]u16"), ("fix", "[*]f32"), ("places", "[*]f16"), ("fill", "[*]f32"), ("stats", "[*]u32"), ("px", "[*]u16"), ("bias", "[*]u16"), ("trig", "[*]f32"))


def alone(s: Shape, d: str, common: str) -> str:
    """the region and a column of idle PEs behind it: the last column's programs are smaller (memcpy), and the region's own have to fit elsewhere as well"""
    r, w = Region(s), s.W + 2
    o = [f"// GENERATED by models/inkling2_mini/vit/gen.py", f"const memcpy = @import_module(\"<memcpy/get_params>\", .{{ .width = {w}, .height = {s.rows} }});", "layout {", f"  @set_rectangle({w}, {s.rows});"]
    o += r.tiles(d) + r.idle(common) + r.routes() + [f"  for (@range(u16, {s.rows})) |y| {{ @set_tile_code({w - 1}, y, \"{common}/idle.csl\", .{{ .memcpy_params = memcpy.get_params({w - 1}) }}); }}"]
    o += [f"  @export_name(\"{n}\", {t}, true);" for n, t in EXPORTS] + ["  @export_name(\"f_init\", fn(i16)void);", "  @export_name(\"f_run\", fn()void);", "}"]
    return "\n".join(o) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", default="SMALL"); p.add_argument("--out", required=True); p.add_argument("--compile", action="store_true"); p.add_argument("--channels", type=int, default=1)
    a = p.parse_args()
    s, d = shape.named(a.shape), ROOT / a.out
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(alone(s, os.path.relpath(ROOT / "models/inkling2_mini/vit/csl", d), os.path.relpath(ROOT / "models/inkling2_mini/csl", d)))
    (d / "plan.json").write_text(json.dumps(dict(shape=a.shape)) + "\n")
    w, h = s.W + 2, s.rows
    print(json.dumps(dict(out=a.out, size=[w, h], colors=max(len(v) for v in Region(s).map.at.values()))))
    if a.compile: sys.exit(subprocess.run(["cslc", f"{a.out}/layout.csl", "--arch=wse3", f"--fabric-dims={w + 7},{h + 2}", "--fabric-offsets=4,1", "--memcpy", f"--channels={a.channels}", "-o", f"{a.out}/out"], cwd=ROOT).returncode)


if __name__ == "__main__": main()
