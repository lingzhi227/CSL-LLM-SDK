"""The n-gram table (docs/ngram.md): where its PEs are, their routes and programs, its data. As a part of the engine
(gen/engine.py) or alone with a feeder of tokens:

    python3 models/qwen4/gen/ngram.py --w 6 --bh 2 --rows 5 --out build/ngram

Columns from x0: the collector with the trunk and the roots, then w table columns. Band h (bh PE rows) is y0 + bh h
.. , its root is the last of its collector PEs. The requests come from the hash PEs to one end of the trunk (`top`:
the northern one). The last root sends a token's 16 BW words along `out`, to the mid row of layer 1."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import Route                                                            # noqa: E402
from framework.gen.emit import RouteMap                                                                # noqa: E402
from models.qwen4.config import C                                                                      # noqa: E402
from models.qwen4.gen.strip import FLIGHT, Tree, arr, rect_text, struct                                       # noqa: E402
from models.qwen4.ref import ngram                                                                     # noqa: E402

HEADS = 16
OPP = dict(NORTH="SOUTH", SOUTH="NORTH", EAST="WEST", WEST="EAST")


class NgramTable:
    """hash_at: the hash PEs in their order, neighbours; way: corners from the last one to the trunk's end; out: corners
      from the last root; colors: req, ans, ch [2], hc [2], id, out; sizes: rows of the 16 heads; keep: tokens whose
      words a root can hold, more than are ever under way (gen/strip.py FLIGHT; csl/ngram/root.csl says why)"""

    def __init__(self, x0, y0, w, bh, rows, hash_at, way, colors, out, bw=8, top=False, sizes=None,
        keep=FLIGHT + 1):
        self.x0, self.y0, self.w, self.bh, self.rows, self.bw, self.H, self.PB = x0, y0, w, bh, rows, bw, HEADS * bh, w * bh
        self.hash_at, self.way, self.c, self.out, self.top, self.sizes = [tuple(p)
            for p in hash_at], way, colors, out, top, list(sizes or ngram.SIZES)
        self.keep = keep
        assert max(self.sizes) <= self.PB * rows, f"a band holds {self.PB * rows:,} rows, a head has {max(self.sizes):,}"
        assert HEADS * self.PB < 1 << 17 and rows <= 2048 and HEADS % len(self.hash_at) == 0
        self.root = [(x0, y0 + bh * (h + 1) - 1) for h in range(HEADS)]
        # PEs whose router takes the answers from two sides in turn: (side of position 0, of position 1, where to)
        self.sw = {}
        m = self.map = RouteMap()
        self._routes(m)

    def _routes(self, m):
        x0, y0, w, H, c = self.x0, self.y0, self.w, self.H, self.c
        xs, ys = range(x0 + 1, x0 + w + 1), range(y0, y0 + H)
        came, on = ("NORTH", "SOUTH") if self.top else ("SOUTH", "NORTH")
        end = y0 + H - 1 if self.top else y0
        for y in ys:
            m.add(x0, y, c["req"], Route(came, ("RAMP", "EAST", *(() if y == end else (on,)))), "requests")
            for x in xs: m.add(x, y, c["req"], Route("WEST", ("RAMP", *(("EAST",) if x < x0 + w else ()))), "requests")
            first, root = (y - y0) % self.bh == 0, (x0, y) in self.root
            to = "RAMP" if root else "SOUTH"
            m.add(x0, y, c["ans"], Route("EAST", (to,)), "answers")
            if not first: self.sw[x0, y] = ("NORTH", "EAST", to)
            for x in xs:
                m.add(x, y, c["ans"], Route("RAMP", ("WEST",)), "answers")
                if x < x0 + w: self.sw[x, y] = ("EAST", "RAMP", "WEST")
        for h in range(HEADS - 1):
            Tree(self.root[h]).path([self.root[h], self.root[h + 1]]).put(m, c["ch"][h % 2], "joined answers")
        hp = self.hash_at
        for k in range(len(hp) - 1): Tree(hp[k]).path([hp[k], hp[k + 1]]).put(m, c["hc"][k % 2], "hash PEs")
        # it goes on into the trunk
        tr = Tree(hp[-1]).path(self.way)
        last = tuple(self.way[-1])
        tr.tx[last].discard("RAMP")
        assert last == (x0, y0 - 1 if self.top else y0 + H)
        tr.tx[last].add(OPP[came])
        tr.put(m, c["req"], "requests")
        assert len(m.trace(*hp[-1], c["req"])) == (w + 1) * H, "a request must reach every PE of the table"
        Tree(self.root[-1]).path(self.out).put(m, c["out"], "words for region 1")
        assert m.trace(*self.root[-1], c["out"]) == [tuple(self.out[-1])]

    def text(self, csl):
        """Programs, then routes. csl: directory models/qwen4/csl/ngram, as the layout sees it"""
        x0, y0, w, H, c, q = self.x0, self.y0, self.w, self.H, self.c, "\""
        mem = lambda x: f".memcpy_params = memcpy.get_params({x})"
        b = lambda v: "true" if v else "false"
        o = [f"  // ---------------- the n-gram table: {w} x {H} PEs, {self.rows} rows of {self.bw} words each"]
        t = f".BW = {self.bw}, .ROWS = {self.rows}, .c_req = {c['req']}, .c_ans = {c['ans']}, .iq = 2, .oq = 2, .ut = 2"
        o.append(f"  for (@range(u16, {y0}, {y0 + H}, 1)) |y| {{ for (@range(u16, {x0 + 1}, {x0 + w}, 1)) |x| {{ @set_tile_code(x, y, {q}{csl}/table.csl{q}, .{{ {mem('x')}, .EDGE = false, {t} }}); }} "
            f"@set_tile_code({x0 + w}, y, {q}{csl}/table.csl{q}, .{{ {mem(x0 + w)}, .EDGE = true, {t} }}); }}")
        res = struct(dict(iq_ans=2, iq_in=3, oq=2, ut_ans=2, ut_in=3, ut_out=4, t_ans=10, t_in=11, t_out=12))

        def collector(y, h, first, root):
            out = c["out"] if h == HEADS - 1 else c["ch"][h % 2]
            cc = f".{{ .ans = {c['ans']}, .in = {c['ch'][(h + 1) % 2]}, .out = {out} }}"
            return f"@set_tile_code({x0}, {y}, {q}{csl}/root.csl{q}, .{{ {mem(x0)}, .H = {h}, .BW = {self.bw}, .KEEP = {self.keep}, .ROOT = {b(root)}, .W = {w}, .FIRST = {b(first)}, .c_req = {c['req']}, .iq_req = 4, .c = {cc}, .res = {res} }});"
        for h in range(HEADS): o.append("  " + collector(self.root[h][1], h, self.bh == 1, True))
        if self.bh > 1:
            o.append(f"  for (@range(u16, {HEADS})) |h| {{ {collector(f'{y0} + {self.bh} * h', 0, True, False)}"
                + (f" for (@range(u16, 1, {self.bh - 1}, 1)) |k| {{ {collector(f'{y0} + {self.bh} * h + k', 0, False, False)} }}"
                if self.bh > 2 else "") + " }")
        hp = self.hash_at
        n = HEADS // len(hp)
        L = [(m >> 16 * i) & 0xFFFF for m in ngram.MULT for i in range(3)]
        hr = struct(dict(iq_id=2, iq_in=3, oq=2, ut_id=2, ut_in=3, ut_out=4, t_id=10, t_in=11, t_out=12))
        for k, (x, y) in enumerate(hp):
            cc = f".{{ .id = {c['id']}, .in = {c['hc'][(k + 1) % 2]}, .out = {c['req'] if k == len(hp) - 1 else c['hc'][k % 2]} }}"
            o.append(f"  @set_tile_code({x}, {y}, {q}{csl}/hash.csl{q}, .{{ {mem(x)}, .M = {arr(L)}, .P = {arr(self.sizes).replace('u16', 'u32')}, .EOT = {C.eos}, .FROM = {k * n}, .TO = {(k + 1) * n}, .PB = {self.PB}, .ROWS = {self.rows}, .c = {cc}, .res = {hr} }});")
        o += rect_text({p: {k: r for k, r in v.items() if k != c["ans"] or p not in self.sw}
            for p, v in self.map.at.items()})
        o.append("  // the answers' switches: position 0 from the PEs farther away, 1 from this row or this PE")
        put = lambda x, y, p0, p1, to: f"@set_color_config({x}, {y}, @get_color({c['ans']}), .{{ .routes = .{{ .rx = .{{ {p0} }}, .tx = .{{ {to} }} }}, .switches = .{{ .pos1 = .{{ .rx = {p1} }} }} }});"
        o.append(f"  for (@range(u16, {y0}, {y0 + H}, 1)) |y| {{ for (@range(u16, {x0 + 1}, {x0 + w}, 1)) |x| {{ {put('x', 'y', 'EAST', 'RAMP', 'WEST')} }} }}")
        if self.bh > 1:
            o.append(f"  for (@range(u16, {HEADS})) |h| {{ {put(x0, f'{y0} + {self.bh} * h + {self.bh - 1}', 'NORTH', 'EAST', 'RAMP')}"
                + (f" for (@range(u16, 1, {self.bh - 1}, 1)) |k| {{ {put(x0, f'{y0} + {self.bh} * h + k', 'NORTH', 'EAST', 'SOUTH')} }}"
                if self.bh > 2 else "") + " }")
        return o

    EXPORTS = (("rows", "[*]u32"), ("me", "[*]u32"), ("cnt", "[*]u32"), ("row", "[*]u32"), ("stats", "[*]u32"))

    # ---- data ----
    def numbers(self):
        """me [H][w][2] and row [H][1][2]: what every PE must know about itself"""
        n = np.arange(self.H * self.w, dtype=np.uint32).reshape(self.H, self.w)
        h = np.repeat(np.arange(HEADS, dtype=np.uint32), self.bh)[:, None]
        return np.stack([n, h + 0 * n], -1), np.stack([n[:, :1], h], -1)

    def band(self, h, rows):
        """rows [n][bw] (u32) of head h -> [bh][w][ROWS bw] as they lie in the band"""
        o = np.zeros((self.PB * self.rows, self.bw), np.uint32)
        o[:len(rows)] = rows
        return o.reshape(self.bh, self.w, self.rows * self.bw)


def production(colors, out_row, y_hash=1072, x_hash=None):
    """The engine's: x 645 .. 754, rows 0 .. 1071; the hash PEs are in the head's side row under it, their requests
    enter from the south"""
    x0, H = 645, 67 * HEADS
    hp = [(x, y_hash) for x in (x_hash or (714, 713, 712, 711))]
    t = NgramTable(x0, 0, 109, 67, 1376, hp, [hp[-1], (x0, H)], colors,
        out=[(x0, H - 1), (x0, out_row), (x0 - 1, out_row)])
    # that PE is layer 1's, it has its own route for these words
    del t.map.at[x0 - 1, out_row]
    return t


def alone(w, bh, rows, K, csl, top=False, keep=FLIGHT + 1):
    """with a feeder of tokens, the hash PEs in a row of their own above or below the table, and a sink in the place of
    region 1 next to the last root (tests/ngram_feed.csl, ngram_sink.csl)"""
    H = HEADS * bh
    W, rowsall = max(w + 1, 6), H + 1 + top
    yh = 0 if top else H
    y0 = 1 if top else 0
    c = dict(req=3, ans=4, ch=(5, 6), hc=(7, 8), id=9, out=10)
    sink = (0, y0 + H)
    t = NgramTable(0, y0, w, bh, rows, [(x, yh) for x in (4, 3, 2, 1)], [(1, yh), (0, yh)], c, [(0, y0 + H - 1), sink],
        top=top, sizes=[w * bh * rows - h for h in range(HEADS)], keep=keep)
    t.sink = sink
    Tree((5, yh)).path([(5, yh), (1, yh)], [(x, yh) for x in (4, 3, 2)]).put(t.map, c["id"], "tokens")
    o = [f'const memcpy = @import_module("<memcpy/get_params>", .{{ .width = {W}, .height = {rowsall} }});', "layout {",
        f"  @set_rectangle({W}, {rowsall});"]
    busy = {(x, y) for x in range(w + 1) for y in range(y0, y0 + H)} | {(x, yh) for x in range(1, 6)} | {sink}
    for (x, y), name, more in (((5, yh), "feed", f".c = {c['id']}, .K = {K}"),
            (sink, "sink", f".c = {c['out']}, .N = {HEADS * t.bw}, .K = {K}")):
        o.append(f'  @set_tile_code({x}, {y}, "{csl}/../tests/ngram_{name}.csl", .{{ .memcpy_params = memcpy.get_params({x}), {more} }});')
    o += [f'  @set_tile_code({x}, {y}, "{csl}/ngram/idle.csl", .{{ .memcpy_params = memcpy.get_params({x}) }});'
        for x in range(W) for y in range(rowsall) if (x, y) not in busy]
    o += t.text(csl + "/ngram") + [f'  @export_name("{n}", [*]u32, true);'
        for n in (*(n for n, _ in t.EXPORTS), "tok", "go", "got", "taken", "hold")] + [
        '  @export_name("f_init", fn(i16)void);', '  @export_name("f_run", fn()void);', "}"]
    return t, "\n".join(o) + "\n", (W, rowsall)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in dict(w=6, bh=2, rows=5, k=40).items(): p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--keep", type=int, default=FLIGHT + 1, help="tokens whose words a root can hold")
    p.add_argument("--top", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--csl", default="../../models/qwen4/csl")
    a = p.parse_args()
    t, s, size = alone(a.w, a.bh, a.rows, a.k, a.csl, a.top, a.keep)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "layout.csl").write_text(s)
    print("rectangle", *size, "colors on a PE at most", t.map.max_colors())
