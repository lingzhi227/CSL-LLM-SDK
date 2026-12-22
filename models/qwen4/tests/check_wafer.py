#!/usr/bin/env python3
"""Are the hand-offs of the generated layout text the ways that gen/wafer.py planned? Executes the text's loops,
compares every route, and follows every stream PE's words from router to router.

    python3 models/qwen4/tests/check_wafer.py --dir build/chain
"""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.gen.collectives import Route                               # noqa: E402
from framework.gen.emit import RouteMap                                   # noqa: E402
from models.qwen4.gen.wafer import plan_from_json                         # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
text = (Path(a.dir) / "layout.csl").read_text().split("\n")


def execute(lines, m):
    """hand-off text (loops, constants, @set_color_config) -> routes in m, which refuses a second one for a color on a
    PE"""
    src, ind = ["def run(put):", "  pass"], 1
    for rng, var, cn, ce, x, y, c, cfg, _ in re.findall(r"for \(@range\(u16, ([^|]*?)\)\) \|(\w+)\| \{|const (\w+) = ([^;]+);|@set_color_config\(([^,]+), ([^,]+), @get_color\((\d+)\), (.*?)\);|(\})",
            re.sub(r"//.*", "", "\n".join(lines))):
        pad = "  " * ind
        if var:
            src.append(f"{pad}for {var} in range({rng}):")
            ind += 1
            src.append("  " * ind + "pass")
        elif cn: src.append(f"{pad}{cn} = {ce}")
        elif c:
            rx, tx = (re.search(k + r" = \.\{ ?(\w+)", cfg)[1] for k in (r"\.rx", r"\.tx"))
            src.append(f"{pad}put({x}, {y}, {c}, '{rx}', '{tx}')")
        else: ind -= 1
    # pylint: disable=exec-used
    env = {}
    exec("\n".join(src), env)
    env["run"](lambda x, y, c, rx, tx: m.add(x, y, c, Route(rx, (tx,)), "text"))


m, n, want = RouteMap(), 0, {}
hands = [h for h in w.hand if h is not None]          # (no hand-off from a missing source, none into a missing sink)
for h in hands:
    i = next(j for j, l in enumerate(text) if l.startswith(f"  // hand-off {h.a} ->"))
    e = next(j for j in range(i + 1, len(text)) if text[j].startswith(("  // ", "  @export_name")))
    execute(text[i:e], m)
    for way in w.paths(h):
        for q, r in w.routes(way).items(): want[(*q, h.color)] = r
got = {(*q, c): r for q, d in m.at.items() for c, r in d.items()}
assert got == want, f"{len(set(got) ^ set(want))} routes are only in the text or only in the plan"
for l in w.links.values():  # the links: text, against the plan, from the mid PE to the pool's PE and back
    i = next(j for j, t in enumerate(text) if t.startswith(f"  // link of region {l.k}"))
    e = next(j for j in range(i + 1, len(text)) if text[j].startswith(("  // ", "  @export_name")))
    execute(text[i:e], m)
    (d, u), a = l.colors, w.at[l.k]
    for x in w.region.cell_x:
        q, e = a.xy(x, w.region.YC), (a.xy(x, 0)[0], l.y)
        side = "NORTH" if l.south else "SOUTH"
        m.add(*e, d, Route(side, ("RAMP",)))
        m.add(*e, u, Route("RAMP", (side,)))
        assert m.trace(*q, d) == [e] and m.trace(*e, u) == [q]
        n += 2
own = {c: p.colors() for c, p in w.type.items()}
for k, at in list(enumerate(w.at))[1:-1]:
    for (x, y), cs in own[w.kinds[k]].items():
        assert not cs & set(m.at.get(at.xy(x, y),
            {})), f"PE {at.xy(x, y)}: a hand-off or a link uses a color of the region"
for h in w.lanes:
    i = next(j for j, l in enumerate(text) if l.startswith(f"  // head lane {h.a} ->"))
    e = next(j for j in range(i + 1, len(text)) if text[j].startswith(("  // ", "  @export_name")))
    execute(text[i:e], m)
    for way in w.paths(h):
        for q, r in w.routes(way).items(): want[(*q, h.color)] = r
for name, k, c, ways in w.east:
    i = next(j for j, l in enumerate(text) if l.startswith(f"  // east lane {name} of region {k}"))
    e = next(j for j in range(i + 1, len(text)) if text[j].startswith(("  // ", "  @export_name")))
    execute(text[i:e], m)
    for way in ways:
        for q, r in w.routes(way).items(): want[(*q, c)] = r
        assert m.trace(*way[0], c) == [way[-1]]
        n += 1
for h in hands + w.lanes:
    for way in w.paths(h):
        assert m.trace(*way[0], h.color) == [way[-1]]
        n += 1
print(f"{len(hands)} hand-offs, {len(w.lanes) + len(w.east)} test lanes, {len(w.links)} links, {n} streams end where they should, {len(got)} routes as planned; at most {w.check['max_colors']} of {w.check['of']} colors on a PE")
