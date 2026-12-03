"""CSL layout text from line collectives (framework/gen/collectives.py), O(width + height) lines for any region size.

A `Placed` is a LineCollective together with the orthogonal coordinates its lines run on (some lines of the region's
rectangle may be left out, e.g. column lines skip the stream column). From it come
  * the route loops,
  * per-offset arrays and the struct text `cfg("x")` (array lookups by a loop variable) for the collectives.csl cfg of a PE:
    literal structs, so that tools/mini_link.py and elf_model.py can tell the program classes apart,
  * the route map that `check_routes` uses to reject a PE that holds a color twice.
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from framework.gen.collectives import LineCollective, ResourceError, Route, csl_route, csl_struct, csl_value, verify

CFG_BOOL, CFG_INT = ("acc", "fwd", "out"), ("c_acc", "c_fwd", "c_out")


@dataclass(frozen=True)
class Place:
    """Where a block of PEs (local coordinates x, y, height `height`) sits: origin (x0, y0), mirrored north-south if flip."""
    x0: int = 0
    y0: int = 0
    height: int = 0
    flip: bool = False

    def x(self, e) -> str:
        return str(self.x0 + e) if isinstance(e, int) else (f"{self.x0} + {e}" if self.x0 else str(e))

    def y(self, e) -> str:
        if self.flip:
            base = self.y0 + self.height - 1
            return str(base - e) if isinstance(e, int) else f"{base} - ({e})"
        return str(self.y0 + e) if isinstance(e, int) else (f"{self.y0} + {e}" if self.y0 else str(e))

    def route(self, r: Route) -> Route:
        if not self.flip:
            return r
        m = {"NORTH": "SOUTH", "SOUTH": "NORTH"}
        return Route(m.get(r.rx, r.rx), tuple(m.get(d, d) for d in r.tx))

    def xy(self, x: int, y: int) -> Tuple[int, int]:
        """Wafer coordinates of a local PE."""
        return self.x0 + x, (self.y0 + self.height - 1 - y) if self.flip else self.y0 + y


HERE = Place()


def runs(coords: Sequence[int]) -> List[Tuple[int, int]]:
    """Maximal runs [a, b) of a sorted coordinate list."""
    out = []
    for c in sorted(coords):
        if out and out[-1][1] == c:
            out[-1][1] = c + 1
        else:
            out.append([c, c + 1])
    return [tuple(r) for r in out]


@dataclass
class Placed:
    name: str                      # CSL identifier prefix
    coll: LineCollective
    ortho: Tuple[int, ...]         # coordinates across the lines
    var_n: bool = True

    def __post_init__(self):
        verify(self.coll)

    # ---- routes ----
    def route_loops(self, ind="  ", at: Place = HERE) -> str:
        c, r = self.coll, self.coll.region
        along, across = ("x", "y") if c.axis == "x" else ("y", "x")
        base = r.x0 if c.axis == "x" else r.y0
        out = [f"{ind}// {self.name}: {c.kind} along {c.axis}, colors {list(c.colors)}"]
        for a, b in runs(self.ortho):
            out.append(f"{ind}for (@range(u16, {a}, {b}, 1)) |{across}| {{")
            for o, p in enumerate(c.positions):
                for col, rt in sorted(p.routes.items()):
                    xy = f"{at.x(base + o)}, {at.y('y')}" if c.axis == "x" else f"{at.x('x')}, {at.y(base + o)}"
                    out.append(f"{ind}  @set_color_config({xy}, @get_color({col}), {csl_route(at.route(rt))});")
            out.append(f"{ind}}}")
        return "\n".join(out)

    def routes(self):
        """((x, y), color, route) of every PE of the lines."""
        c, r = self.coll, self.coll.region
        for q in self.ortho:
            for o, p in enumerate(c.positions):
                xy = (r.x0 + o, q) if c.axis == "x" else (q, r.y0 + o)
                for col, rt in p.routes.items():
                    yield xy, col, rt

    # ---- cfg structs ----
    def cfg_arrays(self) -> str:
        """Reduce: const arrays over the offset (see cfg). Multicast: <name>_recv and <name>_send constants."""
        c = self.coll
        N = c.length
        var = ", .var_n = true" if self.var_n else ""
        if c.kind == "mcast":
            n, col = c.info["n_words"], c.colors[0]
            s = [f"const {self.name}_{k} = .{{ .is_reduce = false, .n = {n}, .send = {csl_value(k == 'send')}, "
                 f".recv = {csl_value(k == 'recv')}, .c = {col}{var} }};" for k in ("send", "recv")]
            return "\n".join(s)
        out = []
        for f in CFG_BOOL + CFG_INT:
            ty = "bool" if f in CFG_BOOL else "u16"
            vals = ", ".join(csl_value(p.cfg[f]) for p in c.positions)
            out.append(f"const {self.name}_{f} = [{N}]{ty}{{ {vals} }};")
        return "\n".join(out)

    def cfg(self, o: str) -> str:
        """Reduce: the cfg struct of the PE at offset `o` (a loop variable or constant of the layout)."""
        c = self.coll
        fields = ", ".join(f".{f} = {self.name}_{f}[{o}]" for f in CFG_BOOL + CFG_INT)
        var = ", .var_n = true" if self.var_n else ""
        return f".{{ .is_reduce = true, .n = {c.info['n']}, {fields}{var} }}"

    def root_cfg(self) -> str:
        """Reduce: the root's cfg (it may hold no partial of its own)."""
        c = self.coll
        d = {k: v for k, v in c.positions[c.root].cfg.items()}
        if self.var_n:
            d["var_n"] = True
        return csl_struct(d)


def check_routes(placed: Sequence[Placed]) -> Dict[str, int]:
    """Every PE holds a color at most once, over all lines. Returns counts (PEs, routes, most colors on a PE)."""
    seen: Dict[Tuple[int, int], Dict[int, Tuple[str, Route]]] = {}
    n = 0
    for p in placed:
        for xy, col, rt in p.routes():
            here = seen.setdefault(xy, {})
            if col in here:
                raise ResourceError(f"PE {xy}: color {col} of {p.name} is already used by {here[col][0]}")
            here[col] = (p.name, rt)
            n += 1
    return dict(pes=len(seen), routes=n, max_colors=max(len(v) for v in seen.values()))


# ----------------------------------------------------------------------------
# Free-form routes: a map (x, y) -> {color: Route}
# ----------------------------------------------------------------------------

STEP = {"NORTH": (0, -1), "SOUTH": (0, 1), "EAST": (1, 0), "WEST": (-1, 0)}


class RouteMap:
    """Routes of a block of PEs. `add` rejects a second, different route for a color on a PE; `trace` follows a stream."""

    def __init__(self):
        self.at: Dict[Tuple[int, int], Dict[int, Route]] = {}

    def add(self, x: int, y: int, color: int, route: Route, who: str = ""):
        here = self.at.setdefault((x, y), {})
        if color in here:
            raise ResourceError(f"{who}: PE ({x}, {y}) color {color} already routed {here[color]}")
        here[color] = route

    def trace(self, x: int, y: int, color: int) -> List[Tuple[int, int]]:
        """PEs that receive (tx RAMP) what PE (x, y) injects on `color`. Raises if a copy is dropped, loops or arrives
        from a side the next router does not listen to."""
        opposite = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}
        r0 = self.at.get((x, y), {}).get(color)
        if r0 is None or r0.rx != "RAMP":
            raise ResourceError(f"({x}, {y}) does not inject color {color}")
        sinks, todo, seen = [], [((x, y), r0)], {(x, y)}
        while todo:
            p, r = todo.pop()
            for d in r.tx:
                if d == "RAMP":
                    sinks.append(p)
                    continue
                q = (p[0] + STEP[d][0], p[1] + STEP[d][1])
                r2 = self.at.get(q, {}).get(color)
                if r2 is None or r2.rx != opposite[d]:
                    raise ResourceError(f"color {color} from ({x}, {y}) is dropped at {q}: {r2}")
                if q in seen:
                    raise ResourceError(f"color {color} from ({x}, {y}) loops at {q}")
                seen.add(q)
                todo.append((q, r2))
        return sorted(sinks)

    def max_colors(self) -> int:
        return max(len(v) for v in self.at.values())
