"""The drafter's layout text executed and compared with its plan, and every stream followed through the routers: production shape, small shape.   python3 models/muse/tests/check_draft_routes.py

 * every PE of the block has one program, the routes of the text are those of the plan's lines, tree, lanes and bus, and none is set twice;
 * in a small wafer (gen/wafer.py) the streams between the target and the drafter arrive where they should;
 * a multicast, the command, an attention packet reach exactly the PEs that receive them; a reduce's streams end where the next PE adds them (framework verify, here once more on the text's routes)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen.collectives import Route, reduction_feeds                              # noqa: E402
from framework.gen.emit import RouteMap                                                   # noqa: E402
from models.muse.gen.draft import BUS, COLORS, SMALL, Alone, DraftPlan               # noqa: E402
from models.muse.gen.draft_shape import PROD, PROD_PLACES, DraftShape, places             # noqa: E402
from models.muse.gen.shape import Shape                                                   # noqa: E402
from models.muse.gen.wafer import LANE, WaferPlan                                         # noqa: E402

TOKEN = re.compile(r"for \(@range\(u16, (?P<a>.+?)(?:, (?P<b>.+?), (?P<s>\d+))?\)\) \|(?P<v>\w)\| \{"
                   r"|@set_color_config\((?P<cx>.+?), (?P<cy>.+?), @get_color\((?P<c>\d+)\), \.\{ \.routes = \.\{ \.rx = \.\{(?P<rx>\w+)\}, \.tx = \.\{(?P<tx>[\w, ]+)\} \} \}\);"
                   r"|@set_tile_code\((?P<tx0>.+?), (?P<ty0>.+?), \"(?P<file>[^\"]+)\".*?\}\);|const (?P<name>\w+)(?:: u16)? = (?P<value>[^;]+);|(?P<open>\{)|(?P<close>\})", re.S)


def execute(text):
    """(routes, programs) of a layout block: {(x, y): {color: Route}}, {(x, y): file}"""
    text = re.sub(r"//[^\n]*", "", text)
    root = []
    stack = [root]
    py = lambda e: compile(e.strip().replace("/", "//"), "", "eval")
    for m in TOKEN.finditer(text):
        g = m.groupdict()
        if g["v"]: stack[-1].append(("for", g["v"], py(g["a"] if g["b"] else "0"), py(g["b"] or g["a"]), int(g["s"] or 1), [])); stack.append(stack[-1][-1][5])
        elif g["c"]: stack[-1].append(("color", py(f"({g['cx']}, {g['cy']})"), int(g["c"]), Route(g["rx"], tuple(g["tx"].split(", ")))))
        elif g["file"]: stack[-1].append(("tile", py(f"({g['tx0']}, {g['ty0']})"), g["file"].split("/")[-1][:-4]))
        elif g["name"]: stack[-1].append(("const", g["name"], py(g["value"])))
        elif g["open"]: stack[-1].append(("block", [])); stack.append(stack[-1][-1][1])
        elif len(stack) > 1: stack.pop()
    routes, tiles = RouteMap(), {}

    def run(block, v):
        for s in block:
            if s[0] == "for":
                for k in range(eval(s[2], {}, v), eval(s[3], {}, v), s[4]): run(s[5], {**v, s[1]: k})
            elif s[0] == "block": run(s[1], dict(v))
            elif s[0] == "const": v[s[1]] = eval(s[2], {}, v)
            elif s[0] == "color": routes.add(*eval(s[1], {}, v), s[2], s[3], "text")
            else:
                xy = eval(s[1], {}, v)
                assert xy not in tiles, (xy, tiles[xy], s[2])
                tiles[xy] = s[2]
    run(root, {})
    return routes, tiles


def check(plan: DraftPlan, name):
    s, top = plan.s, Alone(plan)
    text = top.layout("csl").split("\nlayout {", 1)[1]
    routes, tiles = execute(text)
    assert set(tiles) == {(x, y) for x in range(top.W) for y in range(top.H)}, "PEs without a program"
    at = top.at
    want = {}
    for xy, c, r in plan.all_routes(): want.setdefault(at.xy(*xy), {})[c] = r
    att = set(COLORS["ao"] + COLORS["ai.seg"])
    for xy, cs in want.items():
        here = {c: r for c, r in routes.at.get(xy, {}).items() if c in cs}
        assert here == cs, (xy, here, cs)
    extra = {(tiles[xy], c) for xy, cs in routes.at.items() for c in cs if c not in want.get(xy, {})}
    n = 0
    xyl = lambda x, y: at.xy(x, y)
    rows = set(plan.row_y)
    # multicasts
    for nm, root, dst in (("cm", lambda q: (q, plan.YM), lambda q: {(q, y) for y in rows}), ("rm", lambda q: (s.XR, q), lambda q: {(x, q) for x in plan.cell_x}),
                          ("ao", lambda q: (s.XR, q), lambda q: {(x, q) for x in range(s.XA, s.width)})):
        for q in plan.lines[nm].ortho:
            assert set(routes.trace(*xyl(*root(q)), COLORS[nm][0])) == {xyl(*p) for p in dst(q)}, (nm, q)
            n += 1
    got = set(routes.trace(*xyl(s.XR, plan.YM), COLORS["tr"][0]))
    assert got == {xyl(x, y) for x in (0, s.XR) for y in rows} | {xyl(x, plan.YM) for x in plan.cell_x}, "command"
    # reduces: every sender's stream ends at the PE that the plan says (along one line of each kind; all lines of a kind are equal)
    for nm in ("cr", "xr", "rr", "nr", "ai"):
        c = plan.lines[nm].coll
        feeds = {src: o for o, f in reduction_feeds(c).items() for src in f.values()}
        for q in (plan.lines[nm].ortho[0], plan.lines[nm].ortho[-1]):
            xy = (lambda o: xyl(q, c.region.y0 + o)) if c.axis == "y" else (lambda o: xyl(c.region.x0 + o, q))
            for o, dst in feeds.items(): assert routes.trace(*xy(o), c.positions[o].cfg["c_out"]) == [xy(dst)], (nm, q, o); n += 1
    # bus: row i to row i + 1 of strip 1
    for i in range(s.H - 1): assert routes.trace(*xyl(0, plan.where.y(1, i)), BUS[(i + 1) % 2]) == [xyl(0, plan.where.y(1, i + 1))]
    most = max(len(v) for v in routes.at.values())
    print(f"{name}: {len(tiles)} PEs, {sum(map(len, routes.at.values()))} routes in {text.count(chr(10))} lines, {n} streams followed, at most {most} colors on a PE; beside the plan's: {sorted(extra)}")


def check_wafer(regions, emb, spec, s, rows=None, PG=0, name="wafer"):
    """The drafter in a small wafer: every PE has one program, no color is set twice, and the streams between the target and the drafter arrive"""
    w = WaferPlan(s, [1] * regions, [4000] * regions, 40, emb, (3, 64), rows, PG or 377, "SIM", draft=dict(kind="dflash", **spec))
    routes, tiles = execute(w.layout("csl").split("\nlayout {", 1)[1])
    assert set(tiles) == {(x, y) for x in range(w.width) for y in range(w.height)}, "PEs without a program, or programs outside"
    one = lambda src, c: routes.trace(*src, c)
    drv, centre = w.fat().xy(w.front.XD, w.front.YC), w.drafter.centre
    assert tiles[drv] == "driver" and tiles[centre] == "dctl"
    assert one(drv, w.c_draft[0]) == [centre] and one(centre, w.c_draft[1]) == [drv]
    d = w.drafter
    for r, (p, at) in enumerate(zip(w.regions, w.at)):
        for i, y in enumerate(p.cell_y):
            end = at.xy(w.XS, y)
            assert one(at.xy(p.XC, y), LANE) == [end], (r, i)
            assert tiles[end] == ("dlane" if r else "emb_root")
            if r: assert end == d.at.xy(0, d.plan.where.y(r, i)), (r, i)                  # stream row i of the region is row i of the strip
    chain = [w.at[0].xy(w.XS, y) for y in reversed(w.regions[0].cell_y)] + [d.at.xy(0, d.plan.where.y(1, i)) for i in range(s.H)]
    n = s.H
    for k in range(len(chain) - 1):                                                        # the bus: root PE i sends on BUS[i % 2] towards the seam, lane PE i on BUS[(i + 1) % 2] away from it
        i = n - 1 - k if k < n else k - n
        assert one(chain[k], BUS[i % 2 if k < n else (i + 1) % 2]) == [chain[k + 1]], (k, chain[k])
    print(f"{name}: {w.width} x {w.height} PEs, {regions} regions: one program each, no color twice; commands, drafts, {regions * s.H} lanes and the bus arrive; at most {max(len(v) for v in routes.at.values())} colors on a PE")


if __name__ == "__main__":
    check(DraftPlan(DraftShape(**SMALL), places(DraftShape(**SMALL), [2]), "SIM", 5), "small")
    t = DraftShape(**{**SMALL, "strips": 3, "H": 16, "period": 8})
    check(DraftPlan(t, places(t, [3, 0]), "SIM", 5), "three strips")
    check(DraftPlan(PROD, PROD_PLACES), "production")
    spec = dict(period=4, hr=2, group=2, A=11, NL=1, va=1, vi=1, mid=2, slots=5)
    check_wafer(3, (13, 30), spec, Shape(H=8, W=16, nh=1, ns=2, spare=0), name="small wafer without pools")
    check_wafer(3, (13, 30), {**spec, "A": 13}, Shape(H=8, W=44, nh=4, ns=2, spare=1), rows=[2, 2, 2], PG=32, name="small wafer with pools")
