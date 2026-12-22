#!/usr/bin/env python3
"""Is a layout text whole? Executes its loops, as the compiler would, and checks
  * every PE of the rectangle has exactly one program, set before any of its routes, and no PE has two routes for a
    color,
  * every wire has two ends: what a router sends to a side, the neighbour takes from that side on that color, and
    nobody listens to a side from which nothing can come (switch positions count on both sides),
  * every color that is routed on a PE and is sent into its ramp, and nothing else, belongs to somebody: the number
    of sources (from a ramp) and sinks (into a ramp) per color is printed.
Nothing here knows the plan: it sees the text only, whatever generator wrote it.

    python3 models/qwen4/tests/check_layout.py hw/wafer/layout.csl
"""
import re
import sys
import time
from pathlib import Path

import numpy as np

DIRS = ("RAMP", "NORTH", "SOUTH", "EAST", "WEST")
BIT = {d: 1 << i for i, d in enumerate(DIRS)}
STEP = dict(NORTH=(0, -1), SOUTH=(0, 1), EAST=(1, 0), WEST=(-1, 0))
OPP = dict(NORTH="SOUTH", SOUTH="NORTH", EAST="WEST", WEST="EAST")


def arguments(s, i):
    """s[i] is an opening parenthesis: its arguments (split at commas outside any bracket) and the index behind it"""
    o, d, a, q = [], 0, i + 1, False
    for k in range(i, len(s)):
        c = s[k]
        if c == '"': q = not q
        elif q: continue
        elif c in "([{": d += 1
        elif c in ")]}":
            d -= 1
            if d == 0:
                o.append(s[a:k].strip())
                return o, k + 1
        elif c == "," and d == 1:
            o.append(s[a:k].strip())
            a = k + 1
    raise ValueError("no closing parenthesis")


def config(t, table={}):  # pylint: disable=dangerous-default-value
    if t not in table:
        rx = [BIT[d] for d in re.search(r"\.routes = \.\{ ?\.rx = \.\{ ?([A-Z, ]+?) ?\}", t)[1].split(", ")]
        tx = [BIT[d] for d in re.search(r"\.tx = \.\{ ?([A-Z, ]+?) ?\}", t)[1].split(", ")]
        more = re.findall(r"\.pos\d = \.\{ \.(rx|tx) = ([A-Z]+) \}", t)
        assert len(rx) == 1 and len(re.findall(r"\.pos\d", t)) == len(more), t
        table[t] = (sum(rx) | sum({BIT[d] for k, d in more if k == "rx"}),
            sum(tx) | sum({BIT[d] for k, d in more if k == "tx"}))
    return table[t]


def python(text):
    """the layout block as Python: put(x, y, color, rx, tx), tile(x, y)"""
    ifs = lambda e: re.sub(r"\(if \(([^()]*)\) ([^()]*?) else ([^()]*?)\)", r"((\2) if (\1) else (\3))", e)
    expr = lambda e: ifs(re.sub(r"@as\(\w+, ([^()]*)\)", r"(\1)",
        re.sub(r"\[[^\]]*\]u?[ib]?\w*\{([^}]*)\}", r"[\1]", e))).replace("/", "//").replace("true",
        "True").replace("false", "False")
    i = text.index("layout {")
    head = text[:i]
    src, ind, size = ["def run(put, tile):"], 1, None
    for n, e in re.findall(r"^const (\w+) = (\[[^\]]*\]u16\{[^}]*\});", head, re.M): src.append(f"  {n} = {expr(e)}")
    i += len("layout {")
    pat = re.compile(r"//[^\n]*|for \(|const (\w+) = ([^;]+);|@(set_tile_code|set_color_config|export_name|set_rectangle)(?=\()|\}")
    while True:
        m = pat.search(text, i)
        if not m: break
        assert not text[i:m.start()].strip(" \n;"), f"not understood: {text[i:m.start()][:80]!r}"
        pad = "  " * ind
        i = m.end()
        if m[0].startswith("//"): continue
        if m[0] == "for (":
            a, i = arguments(text, i - 1)
            r = re.match(r"@range\(u16, (.*)\)$", a[0] if len(a) == 1 else ", ".join(a), re.S)[1]
            v = re.compile(r"\s*\|(\w+)\| \{").match(text, i)
            i = v.end()
            src.append(f"{pad}for {v[1]} in range({expr(r)}):")
            ind += 1
            src.append("  " * ind + "pass")
        elif m[1]: src.append(f"{pad}{m[1]} = {expr(m[2])}")
        elif m[0] == "}":
            ind -= 1
            if ind == 0: break
        else:
            a, i = arguments(text, i)
            if m[3] == "set_rectangle": size = (int(a[0]), int(a[1]))
            elif m[3] == "set_tile_code": src.append(f"{pad}tile({expr(a[0])}, {expr(a[1])})")
            elif m[3] == "set_color_config":
                rx, tx = config(a[3])
                src.append(f"{pad}put({expr(a[0])}, {expr(a[1])}, {expr(re.match(r'@get_color[(](.*)[)]$', a[2])[1])}, {rx}, {tx})")
    return "\n".join(src), size


def execute(text, extra=()):
    """extra: [(x, y, color, Route)] set at run time (after every program, before any traffic)"""
    # pylint: disable=exec-used
    src, (w, h) = python(text)
    env = {}
    exec(src, env)
    rx, tx, tiles = bytearray(24 * w * h), bytearray(24 * w * h), bytearray(w * h)
    bad = []

    def put(x, y, c, r, t):
        k = (c * h + y) * w + x
        if not (0 <= x < w and 0 <= y < h and 0 <= c < 24):
            bad.append(f"color {c} on PE ({x}, {y}), outside")
            return
        if not tiles[y * w + x]:
            bad.append(f"a route of color {c} for PE ({x}, {y}) before its program (the compiler refuses it)")
        if rx[k]: bad.append(f"two routes for color {c} on PE ({x}, {y})")
        rx[k], tx[k] = r, t

    def tile(x, y):
        if not (0 <= x < w and 0 <= y < h):
            bad.append(f"a program for PE ({x}, {y}), outside")
            return
        if tiles[y * w + x]: bad.append(f"two programs for PE ({x}, {y})")
        tiles[y * w + x] = 1
    env["run"](put, tile)
    for x, y, c, r in extra: put(x, y, c, BIT[r.rx], sum(BIT[d] for d in r.tx))
    f = lambda b: np.frombuffer(b, np.uint8).reshape(24, h, w)
    t = np.frombuffer(tiles, np.uint8).reshape(h, w)
    if not t.all():
        y, x = np.argwhere(t == 0)[0]
        bad.append(f"{int((t == 0).sum())} PEs without a program, the first is ({x}, {y})")
    return f(rx), f(tx), bad


def wires(rx, tx):
    """both ends of every wire"""
    bad = []
    _, h, w = rx.shape
    for d, (dx, dy) in STEP.items():
        # on a PE; what it takes from side OPP[d] was sent by its neighbour to d
        sends, takes = (tx & BIT[d]) > 0, (rx & BIT[OPP[d]]) > 0
        there = np.zeros_like(takes)  # the neighbour on side d takes it
        ys, yd = (slice(0, h - dy) if dy > 0 else slice(-dy, h)), (slice(dy, h) if dy > 0 else slice(0, h + dy))
        xs, xd = (slice(0, w - dx) if dx > 0 else slice(-dx, w)), (slice(dx, w) if dx > 0 else slice(0, w + dx))
        there[:, ys, xs] = takes[:, yd, xd]
        from_ = np.zeros_like(sends)
        from_[:, yd, xd] = sends[:, ys, xs]
        for a, what in ((sends & ~there, f"sends to the {d}, where nobody takes it"),
                (takes & ~from_, f"listens to the {OPP[d]}, from where nothing comes")):
            n = int(a.sum())
            if n:
                c, y, x = np.argwhere(a)[0]
                bad.append(f"{n} routes: color {c} on PE ({x}, {y}) {what}")
    return bad


if __name__ == "__main__":
    t0 = time.time()
    extra = []
    if "--engine" in sys.argv:  # the whole wafer's routes that its cells set at run time
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from models.qwen4.gen.engine import Engine
        extra = Engine().runtime_routes()
        print(f"{len(extra):,} routes set at run time", flush=True)
    rx, tx, bad = execute(Path(sys.argv[1]).read_text(), extra)
    bad += wires(rx, tx)
    n = (rx > 0).sum(0)
    print(f"{rx.shape[2]} x {rx.shape[1]} PEs, {int((rx > 0).sum()):,} routes, at most {int(n.max())} colors on a PE, {time.time() - t0:.0f} s")
    print("per color, sources / sinks: " + ", ".join(f"{c}: {int((rx[c] & 1).sum()):,} / {int((tx[c] & 1).sum()):,}"
        for c in range(24) if rx[c].any()))
    print("\n".join(bad[:20]) if bad else "ALL WIRES HAVE TWO ENDS")
    sys.exit(bool(bad))
