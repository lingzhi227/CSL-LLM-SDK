#!/usr/bin/env python3
"""The whole wafer: 40 layers and the drafting layer M in their slots, 11 pools, the n-gram table and the vocabulary
(plan/slots.json, docs/design.md sections 5 and 6), joined by streams that only cross routers.

    python3 models/qwen4/gen/engine.py                       places, streams, colors, the fullest PEs
    python3 models/qwen4/gen/engine.py --out hw/wafer        the layout (then: tests/check_layout.py
      hw/wafer/layout.csl)

Who draws what: the regions their own PEs (gen/region.py), the pools theirs (gen/qsa.py), the table its PEs, its hash
PEs and their requests (gen/ngram.py), the vocabulary its rectangles and every lane from end to end (gen/strip.py
`placed`); this file the hand-offs between regions and the links to the pools (with gen/wafer.py's helpers), and the
colors of everything that crosses foreign PEs.
Colors: `busy` is a bit mask per PE of what is taken; a group of streams (pairwise disjoint ways) gets the first
  color free on all its PEs. Order: regions, pools, links, hand-offs, the vocabulary's streams, the table.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import MEMCPY_COLORS, N_COLORS                          # noqa: E402
from framework.gen.emit import Place, runs                                              # noqa: E402
from models.qwen4.gen import ngram, strip                                               # noqa: E402
from models.qwen4.gen.qsa import EXPORTS as QSA_EXPORTS, QsaPlan, pools_body            # noqa: E402
from models.qwen4.gen.region import RegionPlan                                          # noqa: E402
from models.qwen4.gen.wafer import InLoop, WaferPlan, mirrored                          # noqa: E402

WX, WY, SW = 755, 1170, 129
N = 128
FREE = ((1 << N_COLORS) - 1) & ~sum(1 << c for c in MEMCPY_COLORS)
M = 40  # the drafting layer's number in the plan
# colors of the links to the pools: those of the nearer region, of the farther one (down, up each); free on the regions'
# cells
PASS = (4, 5, 6, 7)
# the production vocabulary (docs/vocab.md)
VOCAB = dict(nt=616, nb=4, bits=8, ent=4160, ebits=4, rows2=19, source="draft")
HAND = (8, 9, 12)  # preferred hand-off colors (13, 16, 17 are the lanes')


def kind(l): return "m" if l == M else "n" if l == 1 else "f" if l == 39 else "s" if l % 4 == 3 else "g"


class Engine:
    def __init__(self, V=8, SF=212, flip0=False, floorplan=ROOT / "models/qwen4/plan/slots.json"):
        F = json.loads(Path(floorplan).read_text())
        self.slots = [tuple(s) for s in F["slots"]]
        assert len(self.slots) == 41
        fl = dict(g={}, s=dict(sparse=True), n=dict(ngram=True), f=dict(sparse=True, final=True),
            m=dict(sparse=True, final=True, draft=True))
        # the cells set their own lines' routes at run time (not the n-gram region's: RegionPlan)
        self.region = {k: RegionPlan(N, V, 0, "CS3", True, 0, rtr=True, **f) for k, f in fl.items()}
        self.pool, self.pool_far = (QsaPlan(N, SF, 512, "band", "CS3", links=q, passing=PASS)
            for q in (PASS[:2], PASS[2:]))
        self.at = [Place(SW * c, strip.slot(c, r)[1], SW, f ^ flip0)
            for (c, r), f in zip(self.slots, mirrored(self.slots))]
        self.busy = np.zeros((WY, WX), np.uint32)
        self.owner = np.full((WY, WX), "", "U12")
        self.streams = []
        self._regions()
        self._pools({int(k): tuple(v) for k, v in F["pools"].items()})
        self._hand_offs()
        # the table's words for layer 1, up the collector column: their color first, the vocabulary's streams cross
        # there
        self.words = [(645, y) for y in range(self.at[1].xy(0, N // 2)[1], 67 * ngram.HEADS)]
        self.busy[[y for _, y in self.words], 645] |= np.uint32(1 << self.region["n"].ng_c)
        self._vocab()
        self._table()

    # ---- colors ----
    def take(self, pes, mask, who=""):
        x, y = pes
        assert not (self.busy[y, x] & mask).any(), f"{who}: a color is taken already"
        self.busy[y, x] |= mask

    def rect(self, x0, y0, masks, name):
        h, w = masks.shape
        a = self.owner[y0:y0 + h, x0:x0 + w]
        assert (a == "").all(), f"{name} lies on {set(a.ravel()) - {''}}"
        a[:] = name
        assert not (self.busy[y0:y0 + h, x0:x0 + w] & masks).any()
        self.busy[y0:y0 + h, x0:x0 + w] |= masks

    def free_on(self, pes):
        p = np.array(list(pes))
        return FREE & ~int(np.bitwise_or.reduce(self.busy[p[:, 1], p[:, 0]]))

    def place(self, name, ways, prefer=(), avoid=0):
        """one color for all ways (lists of PEs, pairwise disjoint)"""
        p = np.array([q for w in ways for q in w])
        x, y = p[:, 0], p[:, 1]
        k = y * WX + x
        assert len(np.unique(k)) == len(k), f"{name}: two ways meet"
        free = self.free_on(map(tuple, p)) & ~avoid
        cs = [c for c in (*prefer, *range(N_COLORS)) if free >> c & 1]
        assert cs, f"{name}: no free color; taken on its way: " + ", ".join(f"{o or 'foreign'} {sorted(c for c in range(20) if int(np.bitwise_or.reduce(self.busy[y, x][self.owner[y, x] == o])) >> c & 1)}"
            for o in np.unique(self.owner[y, x]))
        self.busy[y, x] |= np.uint32(1 << cs[0])
        self.streams.append((name, cs[0], len(ways), max(map(len, ways)) - 1, bin(free).count("1")))
        return cs[0]

    def mark(self, routes, name=None):
        """{(x, y): {color: Route}} of another generator: its colors busy on those PEs"""
        for (x, y), v in routes.items():
            m = np.uint32(sum(1 << c for c in v))
            assert not self.busy[y, x] & m, f"{name}: PE ({x}, {y}) colors {v.keys()} taken"
            self.busy[y, x] |= m

    # ---- parts ----
    def _regions(self):
        m = {}
        for k, p in self.region.items():
            a = np.zeros((SW, SW), np.uint32)
            for (x, y), cs in p.colors().items(): a[y, x] = sum(1 << c for c in cs)
            m[k] = a
        for l, at in enumerate(self.at):
            a = m[kind(l)]
            self.rect(at.x0, at.y0, a[::-1] if at.flip else a, f"layer {l}" if l < M else "M")

    def _pools(self, where):
        """In a pool slot: from the north the pools of the regions north of it, the nearest first; from the south those
        of the regions south of it (mirrored); a farther region's link runs through the nearer one and its pool"""
        self.pools = {}
        H = self.pool.H
        a = np.zeros((H, SW), np.uint32)
        # (the links are put below)
        for (x, y), cs in self.pool.routes.at.items(): a[y, x] = sum(1 << c for c in cs if c not in PASS)
        for s in sorted(set(where.values())):
            x0, y0 = strip.slot(*s)
            up = sorted((l for l, v in where.items() if v == s and self.slots[l][1] < s[1]),
                key=lambda l: -self.slots[l][1])
            dn = sorted((l for l, v in where.items() if v == s and self.slots[l][1] > s[1]),
                key=lambda l: self.slots[l][1])
            y1 = y0 + SW if s != (3, 3) else 459  # the embedding is under the pools of (3,3)
            for k, l in enumerate(up): self.pools[l] = Place(x0, y0 + k * H, H, False)
            # (4,7): the head's second part in the slot's last 21 rows
            for k, l in enumerate(dn): self.pools[l] = Place(x0, y1 - (k + 1) * H - (21 if s == (4, 7) else 0), H, True)
            for l in (*up, *dn):
                p = self.pools[l]
                self.rect(p.x0, p.y0, a[::-1] if p.flip else a, f"pool {l if l < M else 'M'}")
        self.far = {l: abs(self.slots[l][1] - where[l][1]) == 2 for l in where}
        xs = np.array(self.region["g"].cell_x)
        for l, p in self.pools.items():
            a, b = self.at[l].xy(0, N // 2)[1], p.xy(0, 0)[1]
            mask = sum(1 << c for c in self.link(l))
            y = np.arange(min(a, b), max(a, b) + 1)
            X, Y = np.meshgrid(xs + p.x0, y)
            self.take((X.ravel(), Y.ravel()), np.uint32(mask), f"link of {l}")
            # row 1 sends the answers through row 0
            y2 = p.xy(0, 1)[1]
            self.take((xs + p.x0, y2 + 0 * xs), np.uint32(1 << self.link(l)[1]), "link up")

    def link(self, l): return PASS[2:] if self.far[l] else PASS[:2]
    def groups(self):
        """(kind, mirrored, layers): the regions placed by one loop of the layout"""
        for k, f in ((k, f) for k in self.region for f in (False, True)):
            ls = [l for l in range(M + 1) if kind(l) == k and self.at[l].flip == f]
            if ls: yield k, f, ls

    def _hand_offs(self):
        w = self.wp = WaferPlan.__new__(WaferPlan)
        w.region, w.N, w.slots, w.at, w.lanes = self.region["g"], N, self.slots, self.at, ()
        self.hand = []
        for k in range(M):
            h = WaferPlan._hand_off(w, k)
            ways = WaferPlan.paths(w, h)
            lanes = sum(1 << c for c in (13, 16, 17))
            # the lanes' colors only where nothing else is free
            h.color = self.place(f"{k} -> {k + 1 if k < 39 else 'M'}", ways, prefer=HAND, avoid=lanes
                if self.free_on(q for w_ in ways for q in w_) & ~lanes & FREE else 0)
            self.hand.append(h)

    def _vocab(self):
        """the vocabulary's streams outside its rectangles get colors here (groups that meet on a PE need different
        ones), then it is placed with them"""
        flip = (self.at[0].flip, self.at[39].flip, self.at[M].flip)
        v0 = strip.placed(VOCAB, flip=flip, colors=None)
        meets = {}
        for a, b in v0.meets:
            meets.setdefault(a, set()).add(b)
            meets.setdefault(b, set()).add(a)
        inside = set()
        for q in (*v0.heads, v0.embed):
            X, Y, w, h = q.at.rect(0, 0, q.w, q.h)
            inside |= {(x, y) for x in range(X, X + w) for y in range(Y, Y + h)}
        pes = {n: {p for w in ways for p in w} - inside for n, ways in v0.groups.items()}
        ex = strip.COLORS
        c = {}
        def example(n):
            for key in ("xm", "em", "x", "e"):
                if n[:len(key)] == key and n[len(key):].isdigit():
                    v = ex[key]
                    return v[int(n[len(key):])] if isinstance(v, list) else v
            return ex["res2"][int(n[5:])] if n.startswith("res2.") else ex.get(n)
        room = {n: bin(self.free_on(pes[n]) if pes[n] else FREE).count("1") for n in pes}
        for n in sorted(pes, key=lambda n: (room[n], -len(pes[n]))):  # the fewest free colors first
            free = (self.free_on(pes[n]) if pes[n] else FREE) & ~sum(1 << c[m] for m in meets.get(n, ()) if m in c)
            cs = [q for q in ((example(n),) if example(n) is not None else ()) + tuple(range(N_COLORS))
                if free >> q & 1]
            assert cs, f"vocabulary stream {n}: no free color"
            c[n] = cs[0]
            self.streams.append((f"vocab {n}", c[n], len(v0.groups[n]), max(map(len, v0.groups[n])) - 1,
                bin(free).count("1")))
            if pes[n]:
                p = np.array(sorted(pes[n]))
                self.busy[p[:, 1], p[:, 0]] |= np.uint32(1 << c[n])
        colors = dict(id=c["id"], bus=c["bus"], e=[c[f"e{k}"] for k in range(4)], em=[c[f"em{k}"] for k in range(4)],
            x=[c[f"x{k}"] for k in range(4)], xm=[c[f"xm{k}"] for k in range(4)],
            res2=[c[n] for n in sorted(k for k in c if k.startswith("res2."))], req=c["req"])
        v = self.vocab = strip.placed(VOCAB, flip=flip, colors=colors)
        self.vcolors = colors
        v.limit = self.pool.SF * self.pool.W * 4  # the driver's context: what the pools hold (109,392 positions)
        for q in (*v.heads, v.embed):
            X, Y, w, h = q.at.rect(0, 0, q.w, q.h)
            a = np.zeros((h, w), np.uint32)
            for (x, y), r in v.map.at.items():
                if X <= x < X + w and Y <= y < Y + h: a[y - Y, x - X] = sum(1 << k for k in r)
            # (refused if a route inside uses a color of a stream from outside, e.g. a pool's link)
            self.rect(X, Y, a, q.name)
        # the ways outside: their colors are marked already, check that the routes are where the plan was
        for (x, y), r in v.map.at.items():
            if (x, y) not in inside: assert all(self.busy[y, x] >> k & 1 for k in r), (x, y, r)
        self.lane = {key: [v.lane(key, i) for i in range(N)] for key in ("e", "em", "x", "xm")}

    def _table(self):
        """The n-gram table: requests on the vocabulary's `req` along the head's side row, ids from the vocabulary's id
        stream; its own colors are those free on all its PEs; the words for layer 1 on that region's color"""
        # the hash PEs on the id stream, the last one sends the requests
        v = self.vocab
        d = v.ways["more"][0]
        hp = [tuple(p) for p in (*d[1], d[0][-1])]
        hp = sorted(hp, key=lambda p: -p[0])
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(hp, hp[1:])), hp
        req = [tuple(p) for p in v.ways["req"]]
        assert set(hp) <= set(req)
        x0, H = 645, 67 * ngram.HEADS
        rect = [(x, y) for x in range(x0, x0 + 110) for y in range(H)]
        own = [q for q in range(N_COLORS) if FREE >> q & 1
            and q not in (self.region["n"].ng_c, self.vcolors["req"], self.vcolors["id"])
            and self.free_on(rect) >> q & 1]
        hc = [q for q in own[4:] + own[:4] if all(self.free_on(hp[k:k + 2]) >> q & 1 for k in range(3))][:2]
        c = dict(out=self.region["n"].ng_c, id=self.vcolors["id"], req=self.vcolors["req"], ans=own[0],
            ch=tuple(own[1:3]), hc=tuple(hc))
        out_row = self.at[1].xy(0, N // 2)[1]
        t = self.ngram = ngram.NgramTable(x0, 0, 109, 67, 1376, hp, [hp[-1], (x0, H)], c,
            out=[(x0, H - 1), (x0, out_row), (x0 - 1, out_row)])
        del t.map.at[x0 - 1, out_row]  # layer 1's own PE: its route for these words is its own
        a = np.zeros((t.H, t.w + 1), np.uint32)
        for (x, y), r in t.map.at.items():
            if x >= x0 and y < H: a[y, x - x0] = sum(1 << q for q in r)
            else: self.mark({(x, y): {q: v for q, v in r.items() if q != c["req"]}}, "hash PEs")  # the hash chain in the side row; `req` there is held free by the vocabulary
        for x, y in self.words: a[y, x - x0] &= ~np.uint32(1 << c["out"])  # (marked before the vocabulary)
        self.rect(x0, 0, a, "table")

    # ---- layout ----
    def ho(self, l):
        """the stream PEs' hand-offs and lanes (csl/stream.csl `ho`); lanes by stream PE: arrays over the region's local
        rows"""
        h = self.hand
        o = dict(recv=True)
        if l == 0: o.update(c_embed="LANE_E[y]")
        elif l == M: o.update(c_embed="LANE_EM[y]", c_ring=h[39].color)
        else: o.update(c_in=h[l - 1].color)
        o.update(send=l < M, c_out=h[l].color if l < M else 0)
        if l == 39: o.update(c_head="LANE_X[y]")
        if l == M: o.update(c_head="LANE_XM[y]")
        return o

    def lane_arrays(self):
        # stream PE i sits on local row cell_y[i]
        p = self.region["g"]
        ys = p.cell_y
        def arr(key):
            v = [0] * (N + 1)
            for i, y in enumerate(ys): v[y] = self.lane[key][i]
            return f"[{N + 1}]u16{{ " + ", ".join(map(str, v)) + " }"
        return [f"const LANE_{n} = {arr(k)};" for n, k in (("E", "e"), ("EM", "em"), ("X", "x"), ("XM", "xm"))]

    def exports(self):
        out = {}
        lists = [RegionPlan.EXPORTS, (("lk", "[*]u32"), ("ctl", "[*]u32"), ("hs", "[*]u32"), ("tm", "[*]u32"),
            ("mring", "[*]f32"), ("rtw", "[*]u32")), QSA_EXPORTS, ngram.NgramTable.EXPORTS, strip.Vocab.EXPORTS]
        for n, t in (e for l in lists for e in l):
            assert out.setdefault(n, t) == t, f"symbol {n} exported as {out[n]} and as {t}"
        return out

    def text(self, csl):
        """csl: directory models/qwen4/csl as the layout sees it"""
        o = [f"// GENERATED by models/qwen4/gen/engine.py. Do not edit.",
            *(l for q in self.region.values() for l in q.header()), *self.lane_arrays(),
            "const LOOP: bool = true; const HOST: bool = false; const FILL: bool = false;          // the pools' production build (gen/qsa.py --production)",
            *self.pool.header(), *self.vocab.header()]
        # link colors per region of a group, in the order of its loop (a header array, indexed by the loop variable)
        for k, f, ls in self.groups():
            if k in "sfm":
                o += [f"const L{n}_{k}{int(f)} = [{len(ls)}]u16{{ " + ", ".join(str(self.link(l)[i]) for l in ls)
                    + " };" for i, n in enumerate("DU")]
        o += RegionPlan.frame(WX,
            WY) + ["  // ---------------- the regions: the stream PEs one region after the other (their hand-offs differ), everything else by kind and orientation"]
        for l, at in enumerate(self.at):
            o += [f"  // layer {l}"] + self.region[kind(l)].tiles(csl, at, self.ho(l), "stream")
        arr = lambda v: f"[{len(v)}]u16{{ " + ", ".join(map(str, v)) + " }"
        for k, f, ls in self.groups():
            g = [self.at[l].xy(0, 0) for l in ls]
            o += [f"  // layers {', '.join(map(str, ls))}{', mirrored' if f else ''}",
                f"  for (@range(u16, {len(ls)})) |n| {{",
                f"    const GXS = {arr([x for x, _ in g])}; const GYS = {arr([y for _, y in g])}; const GX = GXS[n]; const GY = GYS[n];"]
            o += [*self.region[k].tiles(csl, InLoop(f), part="rest", link=(f"LD_{k}{int(f)}[n]", f"LU_{k}{int(f)}[n]")
                if k in "sfm" else None), "  }"]
        for q in self.hand: o += WaferPlan.hand_text(self.wp, q)
        o.append("  // ---------------- the pools (one statement per program for all of them) and their links")
        o += pools_body([(self.pool_far if self.far[l] else self.pool, (p.x0, p.y0), p.flip, ())
            for l, p in self.pools.items()], csl + "/qsa")
        for l, p in self.pools.items():
            a, b = self.at[l].xy(0, N // 2)[1], p.xy(0, 0)[1]
            o.append(f"  // link of layer {l}")
            o += self.region[kind(l)].link_text(self.at[l], b > a, self.link(l), (a + 1, b) if b > a else (b + 1, a))
        o += self.ngram.text(csl + "/ngram")
        o += self.vocab.body(csl + "/vocab")
        o += ["  // ---------------- PEs without work"] + self.idle(csl)
        return o + [f"  @export_name(\"{n}\", {t}, true);"
            for n, t in self.exports().items()] + ["  @export_name(\"f_init\", fn(i16)void);",
            "  @export_name(\"f_run\", fn()void);", "}"]

    def idle(self, csl):
        """everything that nobody owns, as few rectangles"""
        e = self.owner == ""
        hp = set(self.ngram.hash_at)
        done = {}
        for y in range(WY):
            for a, b in runs([int(x) for x in np.flatnonzero(e[y]) if (int(x), y) not in hp]):
                done.setdefault((a, b), []).append(y)
        o = []
        for (a, b), ys in done.items():
            for c, d in runs(ys):
                o.append(f"  for (@range(u16, {c}, {d}, 1)) |y| {{ for (@range(u16, {a}, {b}, 1)) |x| {{ @set_tile_code(x, y, \"{csl}/idle.csl\", .{{ .memcpy_params = memcpy.get_params(x) }}); }} }}")
        return o

    def runtime_routes(self):
        """[(x, y, color, Route)] on the wafer: the routes that the cells set themselves in f_init (gen/region.py rtr;
        host/region.py writes their words); tests/check_layout.py --engine adds them"""
        o = []
        for l, at in enumerate(self.at):
            p = self.region[kind(l)]
            if p.rtr: o += [(*at.xy(x, y), c, rt) for (x, y), v in p._cell_routes(at).items() for c, rt in v]
        return o

    def report(self):
        for s in self.streams:
            print(f"{s[0]:24} color {s[1]:2}  {s[2]:4} ways, longest {s[3]:4}, {s[4]} colors were free")
        n = np.array([bin(v).count("1") for v in range(1 << 16)], np.uint8)
        cnt = n[self.busy & 0xFFFF] + n[self.busy >> 16]
        for o in sorted(set(self.owner.ravel())):
            q = cnt[self.owner == o]
            print(f"{o or 'nothing':10} {q.size:7,} PEs, at most {q.max()} colors")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args()
    e = Engine()
    if not a.quiet: e.report()
    if a.out:
        import os
        from models.qwen4.gen.order import tiles_first
        d = ROOT / a.out
        d.mkdir(parents=True, exist_ok=True)
        t = tiles_first("\n".join(e.text(os.path.relpath(ROOT / "models/qwen4/csl", d))) + "\n")
        (d / "layout.csl").write_text(t)
        (d / "plan.json").write_text(json.dumps(dict(vocab=VOCAB, vcolors=e.vcolors, hand=[h.color for h in e.hand],
            pools={l: [p.x0, p.y0, int(p.flip)] for l, p in e.pools.items()}, size=[WX, WY]), indent=1) + "\n")
        print(t.count("\n"), "lines")


if __name__ == "__main__": main()
