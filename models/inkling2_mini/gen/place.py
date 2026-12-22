"""Where a block of PEs lies: local coordinates (x, y) -> wafer coordinates, moved, mirrored and turned; and line collectives emitted there.

framework/gen/emit.py's Place can only mirror north-south, and its texts put x before y one by one, so it cannot turn a block. `Lay` gives whole coordinate pairs; `Line` is emit.Placed with routes emitted through it.
"""
from dataclasses import dataclass
from typing import Tuple

from framework.gen.collectives import Route, csl_route
from framework.gen.emit import Placed, runs

DIRS = {"EAST": (1, 0), "WEST": (-1, 0), "SOUTH": (0, 1), "NORTH": (0, -1)}
NAME = {v: k for k, v in DIRS.items()}


@dataclass(frozen=True)
class Lay:
    """wafer = origin + u * x + v * y;  u, v: unit steps of local x and local y on the wafer, at right angles
    sx, sy: names of layout constants to add to the origin, for a block that is placed in a loop over several places (`pe` and `rect` then know only the rest)"""
    x0: int = 0
    y0: int = 0
    u: Tuple[int, int] = (1, 0)
    v: Tuple[int, int] = (0, 1)
    sx: str = ""
    sy: str = ""

    def __post_init__(self): assert abs(self.u[0] * self.v[0] + self.u[1] * self.v[1]) == 0 and abs(self.u[0]) + abs(self.u[1]) == 1 == abs(self.v[0]) + abs(self.v[1])

    def pe(self, x: int, y: int) -> Tuple[int, int]: return self.x0 + self.u[0] * x + self.v[0] * y, self.y0 + self.u[1] * x + self.v[1] * y

    def _text(self, k, x, y) -> str:
        o, n = [], (self.x0, self.y0)[k]
        for s, e in ((self.u[k], x), (self.v[k], y)):
            if not s: continue
            if isinstance(e, int): n += s * e
            else: o.append((s, e))
        sym = (self.sx, self.sy)[k]
        num = f" + {n}" if n > 0 else f" - {-n}" if n else ""
        if not o: return f"{sym}{num}" if sym else str(n)
        (s, e), = o                                       # (one coordinate depends on one of the two)
        if sym: return f"{sym} - ({e}){num}" if s < 0 and n < 0 else f"{sym}{num} - ({e})" if s < 0 else f"{sym} + ({e}){num}"          # (unsigned: what is taken away comes last)
        e = e if e.isidentifier() else f"({e})"
        return f"{n} - {e}" if s < 0 else e if n == 0 else f"{n} + {e}" if n > 0 else f"{e} - {-n}"

    def wx(self, x, y) -> str: return self._text(0, x, y)
    def xy(self, x, y) -> str:
        """the pair as layout text; x, y: numbers or expressions of layout variables"""
        return f"{self._text(0, x, y)}, {self._text(1, x, y)}"

    def dir(self, d: str) -> str:
        if d == "RAMP": return d
        a, b = DIRS[d]
        return NAME[self.u[0] * a + self.v[0] * b, self.u[1] * a + self.v[1] * b]

    def route(self, r: Route) -> Route: return Route(self.dir(r.rx), tuple(self.dir(d) for d in r.tx))

    def rect(self, x, y, w, h) -> Tuple[int, int, int, int]:
        """a local rectangle's wafer rectangle (x, y, width, height)"""
        (a, b), (c, d) = self.pe(x, y), self.pe(x + w - 1, y + h - 1)
        return min(a, c), min(b, d), abs(a - c) + 1, abs(b - d) + 1


HERE = Lay()


@dataclass(frozen=True)
class Either:
    """One of two places, chosen by a layout constant (bool): tile code only, so that equal PEs of mirrored blocks are placed by one statement and share their images"""
    flag: str
    a: Lay
    b: Lay

    def _text(self, k, x, y):
        s, t = self.a._text(k, x, y), self.b._text(k, x, y)
        return s if s == t else f"(if ({self.flag}) {s} else {t})"
    wx, xy = Lay.wx, Lay.xy


class Line(Placed):
    """emit.Placed whose route loops go through a Lay"""

    def route_loops(self, ind="  ", at: Lay = HERE) -> str:
        c, r = self.coll, self.coll.region
        along, across = ("x", "y") if c.axis == "x" else ("y", "x")
        base = r.x0 if c.axis == "x" else r.y0
        out = [f"{ind}// {self.name}: {c.kind} along {c.axis}, colors {list(c.colors)}"]
        for a, b in runs(self.ortho):
            out.append(f"{ind}for (@range(u16, {a}, {b}, 1)) |{across}| {{")
            for o, p in enumerate(c.positions):
                for col, rt in sorted(p.routes.items()):
                    xy = at.xy(base + o, "y") if c.axis == "x" else at.xy("x", base + o)
                    out.append(f"{ind}  @set_color_config({xy}, @get_color({col}), {csl_route(at.route(rt))});")
            out.append(f"{ind}}}")
        return "\n".join(out)
