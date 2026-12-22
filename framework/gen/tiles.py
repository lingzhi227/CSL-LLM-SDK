"""A block of PEs described one by one -> CSL layout text with loops over equal PEs.

Generators that compose several lines per PE (trees with different roots in every row, trunks that cross them) can describe each PE by itself: its program text
and its routes. Writing that out PE by PE makes a layout of hundreds of MB; most PEs are equal, in regular patterns. `emit` groups equal PEs and writes each group as few
loops with literal bounds, which framework/tools/mini_link.py and route_check.py can read.

    cells: {(x, y): Tile(code, routes)};  code contains {x} and {y} where the coordinate expressions go
"""
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class Tile:
    code: str                                  # "@set_tile_code({x}, {y}, ...);"
    routes: Tuple[str, ...] = ()               # "@set_color_config({x}, {y}, ...);"


def progressions(v: Iterable[int]) -> List[Tuple[int, int, int]]:
    """A set of integers as arithmetic progressions (start, step, count), few of them. Greedy: from the smallest element the step that covers most."""
    left = sorted(set(v))
    out = []
    while left:
        a, have = left[0], set(left)
        best = (1, 1)                          # (count, step)
        for b in left[1:17]:                   # the step is one of the next differences
            s, n = b - a, 1
            while a + s * n in have:
                n += 1
            if n > best[0] or (n == best[0] and s < best[1]):
                best = (n, s)
        n, s = best
        out.append((a, s, n))
        gone = {a + s * i for i in range(n)}
        left = [x for x in left if x not in gone]
    return out


def _loop(var: str, p: Tuple[int, int, int]) -> str:
    a, s, n = p
    return f"for (@range(u16, {a}, {a + s * (n - 1) + 1}, {s})) |{var}| {{"


def emit(cells: Dict[Tuple[int, int], Tile], ex: Callable[[str], str] = str, ey: Callable[[str], str] = str, indent: str = "  ") -> List[str]:
    """Lines of the layout block. ex, ey: expression of the wafer coordinate from the block coordinate (a loop variable)."""
    by: Dict[Tile, Dict[int, set]] = defaultdict(lambda: defaultdict(set))
    for (x, y), t in cells.items():
        by[t][y].add(x)
    out: List[str] = []
    for t, rows in by.items():
        same: Dict[FrozenSet[int], List[int]] = defaultdict(list)
        for y, xs in rows.items():
            same[frozenset(xs)].append(y)
        for xs, ys in same.items():
            px = progressions(xs)
            for p in progressions(ys):
                out.append(indent + _loop("y", p))
                for q in px:
                    body = " ".join(s.replace("{x}", ex("x")).replace("{y}", ey("y")) for s in (t.code, *t.routes))
                    out.append(f"{indent}  {_loop('x', q)} {body} }}")
                out.append(indent + "}")
    return out


def expand(cells: Dict[Tuple[int, int], Tile]) -> Dict[str, int]:
    """Sizes of a block: PEs, distinct tiles (an upper bound of the number of ELF files is the number of distinct ones)."""
    return dict(tiles=len(cells), classes=len(set(cells.values())))


def check_cover(cells: Dict[Tuple[int, int], Tile], lines: Sequence[str]) -> None:
    """The loops of `emit` (identity coordinates) give every PE its own tile exactly once: they are executed here and compared with the cells."""
    loop = re.compile(r"\s*for \(@range\(u16, (\d+), (\d+), (\d+)\)\) \|(\w)\| \{ ?(.*?)( \})?$")
    got: Dict[Tuple[int, int], str] = {}
    ys = range(0)
    for ln in lines:
        m = loop.match(ln)
        if not m:
            continue
        r = range(int(m[1]), int(m[2]), int(m[3]))
        if m[4] == "y":
            ys = r
            continue
        for y in ys:
            for x in r:
                assert (x, y) not in got, f"PE ({x}, {y}) is set twice"
                got[(x, y)] = m[5]
    assert got == {k: " ".join(s.replace("{x}", "x").replace("{y}", "y") for s in (t.code, *t.routes)) for k, t in cells.items()}, "the loops do not give every PE its tile"
