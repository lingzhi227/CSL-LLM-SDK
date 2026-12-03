"""Route and parameter generators for the spatial engine's collectives (WSE-3, SDK 2.10.1).

A *phase* of the engine is a matrix-vector product over a rectangular region:

* orientation A: column heads multicast down their columns (`column_multicast`),
  partial vectors are summed along each row to the east end (`row_reduce`);
* orientation B: row ends multicast west along their rows (`row_multicast`),
  partial vectors are summed along each column to the head (`column_reduce`).

Each function returns a `LineCollective`: the same 1-D pattern replicated over
every row (axis "x") or every column (axis "y") of the region. For any PE it
gives the router configuration (rx/tx per color) and the `cfg` struct that the
PE passes to `csl/lib/collectives.csl`. Colors come from a shared
`ColorRegistry`; queues, microthreads and local task IDs of a PE program come
from `PEResources`. Nothing here imports numpy, so any generator can use it.

Reduction structure (line of N PEs, distance u from the root, u = 0 at the root):

* chain: every PE runs one receive-add-forward stage (`@fadds(out, y, in)`);
  two colors alternate by the parity of u (checkerboard), because a router
  cannot both inject and receive one color.
* two-level tree with segment length S: leaders sit at u = 0, S, 2S, ...; the
  PEs u = kS+1 .. kS+S-1 chain-reduce into leader k (segment colors), then the
  leaders chain-reduce to the root on two more colors that the non-leaders pass
  through their routers without touching the CE.

Latency model (cycles; constants in `CostModel`, fitted in docs/collectives.md):

    chain(N, n)   = (N-1)·stage + n·elem + fixed_chain
    tree(N, n, S) ≈ (S-1)·stage + (N/S - 1)·(lead + S·hop) + 2·n·elem + fixed_tree
                  = S·(stage - hop) + (N/S)·lead + N·hop + 2·n·elem + const

    dT/dS = 0  =>  S* = sqrt(N · lead / (stage - hop))

`stage - hop` and `lead` are both the CE latency of one receive-add-forward, so
S* ≈ sqrt(N) and tree ≈ N·hop + 2·sqrt(N)·lead + 2·n·elem. `best_segment`
evaluates the exact discrete recursion (partial far segment included) for every
S and returns the argmin; `segment_closed_form` is the formula above.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------------
# WSE-3 resources
# ----------------------------------------------------------------------------

N_COLORS = 24                                   # routable colors 0..23
MEMCPY_COLORS = frozenset({20, 21, 22, 23})     # SDK 2.10 memcpy (ctx, D2H, cmd, H2D)
# Colors whose routers support switch positions (SDK 2.10 memcpy/sys_params.csl).
SWITCH_CAPABLE = frozenset({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 20, 21})

DIRS = ("RAMP", "NORTH", "SOUTH", "EAST", "WEST")
OPPOSITE = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}


class ResourceError(RuntimeError):
    """A color, queue, microthread or task ID pool is exhausted or double-booked."""


class ColorRegistry:
    """Hands out routable colors by name so generators can share a layout without collisions.

    One registry per program. Static-route collectives take non-switch-capable colors
    first, leaving the switch-capable ones for generators that need switches.

    Scoped allocations: a color is router state, so two users whose routes live on
    disjoint PE sets can hold the same color. `alloc(..., scope=S)` (S a `Scope`, a union
    of rectangles) reuses a color already held only by scopes disjoint from S before it
    takes a fresh one; an unscoped allocation owns its colors on every PE. The
    registry checks scope disjointness. The generator that applies the routes must keep
    every route of a scoped user inside its scope; `verify()` keeps a line's streams on
    the line, and `Scope.contains_region` checks the line against the scope.
    """

    def __init__(self, reserved: Sequence[int] = tuple(MEMCPY_COLORS)):
        self._holders: Dict[int, List[Tuple[str, Optional["Scope"]]]] = {c: [("memcpy", None)] for c in reserved}
        self._by_name: Dict[str, Tuple[int, ...]] = {}
        self._scope_of: Dict[str, Optional["Scope"]] = {}

    def _usable(self, c: int, scope: Optional["Scope"]) -> bool:
        hs = self._holders.get(c, [])
        return all(scope is not None and s is not None and not s.intersects(scope) for _, s in hs)

    def alloc(self, name: str, count: int = 1, switchable: bool = False,
              scope: Optional["Scope"] = None) -> Tuple[int, ...]:
        if name in self._by_name:
            raise ResourceError(f"color name {name!r} already allocated: {self._by_name[name]}")
        cand = [c for c in range(N_COLORS) if self._usable(c, scope)]
        if switchable:
            cand = [c for c in cand if c in SWITCH_CAPABLE]
        # reuse colors held by disjoint scopes first, then fresh non-switch-capable ones
        cand.sort(key=lambda c: (not self._holders.get(c), c in SWITCH_CAPABLE, c))
        if len(cand) < count:
            raise ResourceError(f"{name!r} needs {count} colors, {len(cand)} usable"
                                f"{' in scope ' + scope.name if scope else ''}; table: {self.table()}")
        got = tuple(sorted(cand[:count]))
        for c in got:
            self._holders.setdefault(c, []).append((name, scope))
        self._by_name[name] = got
        self._scope_of[name] = scope
        return got

    def reserve(self, name: str, colors: Sequence[int]) -> Tuple[int, ...]:
        """Claim specific colors everywhere (e.g. ones fixed by an external library)."""
        clash = {c: [n for n, _ in self._holders[c]] for c in colors if self._holders.get(c)}
        if clash:
            raise ResourceError(f"{name!r}: colors already owned: {clash}")
        got = tuple(colors)
        for c in got:
            self._holders[c] = [(name, None)]
        self._by_name[name] = got
        self._scope_of[name] = None
        return got

    def hold(self, name: str, colors: Sequence[int], scope: "Scope") -> Tuple[int, ...]:
        """Claim specific colors on the PEs of `scope` only (e.g. routes another program owns there); later
        allocations whose scopes are disjoint may still use them."""
        got = tuple(colors)
        for c in got:
            self._holders.setdefault(c, []).append((name, scope))
        self._by_name[name] = got
        self._scope_of[name] = scope
        return got

    def __getitem__(self, name: str) -> Tuple[int, ...]:
        return self._by_name[name]

    def scope(self, name: str) -> Optional["Scope"]:
        return self._scope_of[name]

    def free(self) -> List[int]:
        return [c for c in range(N_COLORS) if not self._holders.get(c)]

    def used(self) -> List[int]:
        """Colors held by anything but memcpy."""
        return sorted(c for c, hs in self._holders.items() if any(n != "memcpy" for n, _ in hs))

    def table(self) -> Dict[str, Tuple[int, ...]]:
        return dict(self._by_name)

    def scopes(self) -> Dict[str, str]:
        return {n: (s.name if s else "all") for n, s in self._scope_of.items()}


class PEResources:
    """Per-PE-program allocator for queues, microthreads and local task IDs.

    WSE-3 with SDK 2.10 memcpy: input/output queues 0-1 and their microthreads
    belong to memcpy; local task IDs 21 (its D2H data color, memcpyd2h.csl f_send_data), 24, 27, 28, 30
    are memcpy's, 29 is the teardown task, 31 is NOP. Data task IDs equal input queue IDs.
    """

    QUEUES = tuple(range(2, 8))
    UTS = tuple(range(2, 8))
    LOCAL_TASKS = tuple(range(8, 21)) + (22, 23, 25, 26)

    def __init__(self):
        self._iq: Dict[str, int] = {}
        self._oq: Dict[str, int] = {}
        self._ut: Dict[str, int] = {}
        self._task: Dict[str, int] = {}

    @staticmethod
    def _take(pool: Sequence[int], used: Dict[str, int], name: str, kind: str) -> int:
        if name in used:
            return used[name]
        for v in pool:
            if v not in used.values():
                used[name] = v
                return v
        raise ResourceError(f"no free {kind} for {name!r}; used: {used}")

    def iq(self, name: str) -> int:
        return self._take(self.QUEUES, self._iq, name, "input queue")

    def oq(self, name: str) -> int:
        return self._take(self.QUEUES, self._oq, name, "output queue")

    def ut(self, name: str) -> int:
        return self._take(self.UTS, self._ut, name, "microthread")

    def task(self, name: str) -> int:
        return self._take(self.LOCAL_TASKS, self._task, name, "local task ID")

    def table(self) -> Dict[str, Dict[str, int]]:
        return {"iq": dict(self._iq), "oq": dict(self._oq), "ut": dict(self._ut), "task": dict(self._task)}


def reduce_resources(res: PEResources, name: str, acc: bool = True, fwd: bool = True,
                     out: bool = True) -> Dict[str, int]:
    """The `res` struct a reduce instance of collectives.csl needs (one ut; up to two inputs, one
    output). Pass the roles the program family needs to leave unneeded queues unallocated
    (collectives.csl only reads the fields of the roles a PE has)."""
    d = {}
    if acc:
        d["iq_acc"] = res.iq(f"{name}.acc")
    if fwd:
        d["iq_fwd"] = res.iq(f"{name}.fwd")
    if out:
        d["oq"] = res.oq(f"{name}.out")
    d.update(ut=res.ut(name), done=res.task(f"{name}.done"))
    if acc:
        d["step"] = res.task(f"{name}.step")
    return d


def multicast_resources(res: PEResources, name: str, send: bool = True, recv: bool = True) -> Dict[str, int]:
    """The `res` struct a multicast instance needs (the root uses oq, receivers iq)."""
    d = {}
    if recv:
        d["iq"] = res.iq(f"{name}.in")
    if send:
        d["oq"] = res.oq(f"{name}.out")
    d.update(ut=res.ut(name), done=res.task(f"{name}.done"))
    return d


# ----------------------------------------------------------------------------
# Geometry and per-PE plans
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Region:
    """Rectangle of PEs in layout coordinates (y grows southward; the head row is y0)."""
    x0: int
    y0: int
    width: int
    height: int

    def intersects(self, o: "Region") -> bool:
        return (self.x0 < o.x0 + o.width and o.x0 < self.x0 + self.width and
                self.y0 < o.y0 + o.height and o.y0 < self.y0 + self.height)

    def contains(self, o: "Region") -> bool:
        return (self.x0 <= o.x0 and o.x0 + o.width <= self.x0 + self.width and
                self.y0 <= o.y0 and o.y0 + o.height <= self.y0 + self.height)


@dataclass(frozen=True)
class Scope:
    """A named set of PEs (union of rectangles) for scoped color allocations."""
    name: str
    rects: Tuple[Region, ...]

    def __post_init__(self):
        object.__setattr__(self, "rects", tuple(r for r in self.rects if r.width > 0 and r.height > 0))

    def intersects(self, other: "Scope") -> bool:
        return any(a.intersects(b) for a in self.rects for b in other.rects)

    def contains_region(self, r: Region) -> bool:
        """Every PE of r is in the scope (r split by the scope's rectangles, PE by PE if needed)."""
        if any(s.contains(r) for s in self.rects):
            return True
        return all(any(s.contains(Region(x, y, 1, 1)) for s in self.rects)
                   for y in range(r.y0, r.y0 + r.height) for x in range(r.x0, r.x0 + r.width))


@dataclass(frozen=True)
class Route:
    rx: str                  # exactly one direction on WSE-3
    tx: Tuple[str, ...]

    def __post_init__(self):
        assert self.rx in DIRS and all(d in DIRS for d in self.tx) and self.tx, self


@dataclass
class PEPlan:
    routes: Dict[int, Route] = field(default_factory=dict)   # color -> route
    cfg: Dict[str, object] = field(default_factory=dict)     # collectives.csl cfg struct
    role: str = ""                                           # human-readable role


@dataclass
class LineCollective:
    """One collective pattern replicated over every row (axis "x") or column (axis "y")."""
    name: str
    kind: str                      # "mcast" | "reduce"
    axis: str                      # "x": a line is a row; "y": a line is a column
    region: Region
    colors: Tuple[int, ...]
    positions: List[PEPlan]        # indexed by the offset along the axis
    root: int                      # root offset along the axis
    info: Dict[str, object] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.positions)

    def offset(self, x: int, y: int) -> int:
        return x - self.region.x0 if self.axis == "x" else y - self.region.y0

    def pe(self, x: int, y: int) -> PEPlan:
        return self.positions[self.offset(x, y)]

    def coords(self) -> Iterator[Tuple[int, int]]:
        r = self.region
        for y in range(r.y0, r.y0 + r.height):
            for x in range(r.x0, r.x0 + r.width):
                yield x, y

    def root_coords(self) -> List[Tuple[int, int]]:
        r = self.region
        if self.axis == "x":
            return [(r.x0 + self.root, y) for y in range(r.y0, r.y0 + r.height)]
        return [(x, r.y0 + self.root) for x in range(r.x0, r.x0 + r.width)]


def _axis_dirs(axis: str) -> Tuple[str, str]:
    """(direction of decreasing offset, direction of increasing offset)."""
    return ("WEST", "EAST") if axis == "x" else ("NORTH", "SOUTH")


def _line_region_len(region: Region, axis: str) -> int:
    return region.width if axis == "x" else region.height


# ----------------------------------------------------------------------------
# Multicast
# ----------------------------------------------------------------------------

def multicast_routes(N: int, root: int, axis: str, loopback: bool = False) -> List[Route]:
    """Single-color multicast from offset `root` to both ends of a line (one rx per PE).
    loopback: the root's router also returns the stream to its own CE (tx includes RAMP)."""
    lo, hi = _axis_dirs(axis)
    out = []
    for o in range(N):
        if o == root:
            tx = tuple(d for d, ok in (("RAMP", loopback), (lo, root > 0), (hi, root < N - 1)) if ok)
            out.append(Route("RAMP", tx) if tx else None)    # None: a line of one PE, no route
        elif o < root:                       # data travels toward lower offsets
            out.append(Route(hi, ("RAMP", lo) if o > 0 else ("RAMP",)))
        else:
            out.append(Route(lo, ("RAMP", hi) if o < N - 1 else ("RAMP",)))
    return out


def unicast_routes(N: int, src: int, dst: int, axis: str) -> Dict[int, Route]:
    """Pass-through path for one stream from offset src to offset dst (keys = offsets on the path)."""
    lo, hi = _axis_dirs(axis)
    step = 1 if dst > src else -1
    fwd, back = (hi, lo) if step > 0 else (lo, hi)
    out = {}
    for o in range(src, dst + step, step):
        rx = "RAMP" if o == src else back
        tx = ("RAMP",) if o == dst else (fwd,)
        out[o] = Route(rx, tx)
    return out


def _multicast(name: str, region: Region, axis: str, registry: ColorRegistry, n_words: int,
               root: int, model: "CostModel", loopback: bool = False,
               scope: Optional["Scope"] = None) -> LineCollective:
    N = _line_region_len(region, axis)
    assert 0 <= root < N
    (c,) = registry.alloc(name, 1, scope=scope)
    routes = multicast_routes(N, root, axis, loopback)
    positions = []
    for o in range(N):
        is_root = o == root
        positions.append(PEPlan(
            routes={c: routes[o]} if routes[o] else {},
            cfg={"is_reduce": False, "n": n_words, "send": is_root, "recv": (not is_root) or loopback, "c": c},
            role="root" if is_root else "recv"))
    far = max(root, N - 1 - root)
    return LineCollective(name, "mcast", axis, region, (c,), positions, root,
                          info={"n_words": n_words, "far_distance": far, "loopback": loopback,
                                "predicted_cycles": model.multicast(far, n_words)})


def expand_skips(coll: LineCollective, skip: Sequence[int], region: Region) -> LineCollective:
    """Insert pass-through PEs into a line built over its participants only.

    `coll` covers the participants in order; `skip` lists physical offsets (inside the
    line) whose PEs take no part: their routers forward every stream that crosses them
    (rx from one neighbour participant's side, tx to the other's) and their CE does
    nothing. The result is indexed by physical offset; skipped PEs have role "pass"."""
    if not skip:
        return coll
    skip = sorted(set(skip))
    n_phys = coll.length + len(skip)
    phys = [o for o in range(n_phys) if o not in skip]
    assert len(phys) == coll.length and all(0 < s < n_phys - 1 for s in skip), "skips must be interior"
    lo, hi = _axis_dirs(coll.axis)
    positions: List[Optional[PEPlan]] = [None] * n_phys
    for k, o in enumerate(phys):
        positions[o] = coll.positions[k]
    for s in skip:
        a = max(o for o in phys if o < s)
        b = min(o for o in phys if o > s)
        routes: Dict[int, Route] = {}
        for col, r in positions[a].routes.items():
            if hi in r.tx:
                routes[col] = Route(lo, (hi,))
        for col, r in positions[b].routes.items():
            if lo in r.tx:
                if col in routes:
                    raise ResourceError(f"{coll.name}: color {col} crosses offset {s} both ways")
                routes[col] = Route(hi, (lo,))
        if coll.kind == "reduce":
            cfg = {"is_reduce": True, "n": coll.info["n"], "acc": False, "c_acc": 0, "fwd": False, "c_fwd": 0,
                   "out": False, "c_out": 0}
        else:
            cfg = {"is_reduce": False, "n": coll.info["n_words"], "send": False, "recv": False, "c": coll.colors[0]}
        positions[s] = PEPlan(routes=routes, cfg=cfg, role="pass")
    return LineCollective(coll.name, coll.kind, coll.axis, region, coll.colors, positions, phys[coll.root],
                          info=dict(coll.info, skip=skip))


def _compact(region: Region, axis: str, skip: Sequence[int]) -> Tuple[Region, List[int]]:
    """The region of the participants only, and participant index -> physical offset."""
    n = _line_region_len(region, axis)
    phys = [o for o in range(n) if o not in set(skip)]
    if axis == "x":
        return Region(region.x0, region.y0, len(phys), region.height), phys
    return Region(region.x0, region.y0, region.width, len(phys)), phys


def column_multicast(region: Region, registry: ColorRegistry, n_words: int, name: str = "col_mcast",
                     root: int = 0, model: Optional["CostModel"] = None, loopback: bool = False,
                     scope: Optional["Scope"] = None) -> LineCollective:
    """(a) Column head (row offset `root`, default the top row) multicasts n_words down its column.

    root=0 is the top-row head; root=height//2 gives (b) the centre-rooted
    multicast (one color, the head transmits NORTH and SOUTH). loopback: the root
    receives its own stream too. scope: scoped color allocation (ColorRegistry).
    """
    return _multicast(name, region, "y", registry, n_words, root, model or SIM, loopback, scope)


def centre_column_multicast(region: Region, registry: ColorRegistry, n_words: int,
                            name: str = "col_mcast_c", model: Optional["CostModel"] = None) -> LineCollective:
    """(b) Centre-rooted column multicast: head at the middle row, two directions, one color."""
    return _multicast(name, region, "y", registry, n_words, region.height // 2, model or SIM)


def row_multicast(region: Region, registry: ColorRegistry, n_words: int, name: str = "row_mcast",
                  root: Optional[int] = None, model: Optional["CostModel"] = None, loopback: bool = False,
                  scope: Optional["Scope"] = None, skip: Sequence[int] = ()) -> LineCollective:
    """(e) Row end (east column by default) multicasts n_words west along its row.
    skip: interior offsets whose PEs only pass the stream through (expand_skips)."""
    r = region.width - 1 if root is None else root
    if skip:
        cr, phys = _compact(region, "x", skip)
        c = _multicast(name, cr, "x", registry, n_words, phys.index(r), model or SIM, loopback, scope)
        return expand_skips(c, skip, region)
    return _multicast(name, region, "x", registry, n_words, r, model or SIM, loopback, scope)


# ----------------------------------------------------------------------------
# Reduction (chain and two-level tree)
# ----------------------------------------------------------------------------

def _arm_plan(L: int, S: int, base: int) -> Tuple[List[bool], List[int]]:
    """Leaders of one arm with PEs u = base..L (u = distance from the root).

    base = 0: the root is part of the arm (edge root): leaders at u = 0, S, 2S, ...
    base = 1: the root sits between two arms and takes one stream per arm:
              leaders at u = 1, 1+S, 1+2S, ...
    Returns (is_leader[u], leader_index[u]) for u in 0..L (index 0 is the root slot).
    """
    is_leader = [False] * (L + 1)
    k_of = [0] * (L + 1)
    for u in range(base, L + 1):
        is_leader[u] = (u - base) % S == 0
        k_of[u] = (u - base) // S + base       # leader index of u's segment (root = 0)
    return is_leader, k_of


def _reduce(name: str, region: Region, axis: str, registry: ColorRegistry, n: int,
            segment: Optional[int], root: int, model: "CostModel",
            root_owns: bool = True, scope: Optional["Scope"] = None) -> LineCollective:
    N = _line_region_len(region, axis)
    assert 0 <= root < N and n >= 1
    lo, hi = _axis_dirs(axis)
    arms = [a for a in (("lo", root), ("hi", N - 1 - root)) if a[1] > 0]   # (side, length)
    two_arms = len(arms) == 2
    S = segment if segment else 0
    longest = max([L for _, L in arms] or [0])
    tree = bool(S) and S < longest + (0 if two_arms else 1)
    seg_c = registry.alloc(f"{name}.seg", 2, scope=scope)
    lead_c = registry.alloc(f"{name}.lead", 2, scope=scope) if tree else ()

    positions = [PEPlan() for _ in range(N)]
    root_inputs: List[Tuple[int, str]] = []          # (color, rx dir) of streams into the root
    root_seg_in: Optional[Tuple[int, str]] = None
    n_leaders = 1
    for arm_i, (side, L) in enumerate(arms):
        # direction data travels toward the root, and the side it arrives from
        down, up = (hi, lo) if side == "lo" else (lo, hi)
        off = (lambda u, s=side: root - u if s == "lo" else root + u)
        flip = arm_i if two_arms else 0       # second arm swaps parities so the root's rx colors differ
        if tree:
            is_leader, k_of = _arm_plan(L, S, 1 if two_arms else 0)
        else:                                 # plain chain: the root is the only leader
            is_leader, k_of = [True] + [False] * L, [0] * (L + 1)
        n_leaders += sum(is_leader[1:])
        sc = lambda u: seg_c[(u + flip) % 2]          # color PE u sends its segment stream on
        lc = lambda k: lead_c[(k + flip) % 2]         # color leader k sends on
        for u in range(1, L + 1):
            p = positions[off(u)]
            nxt_leader = u + 1 <= L and is_leader[u + 1]
            has_seg_in = u + 1 <= L and not nxt_leader
            if is_leader[u]:
                k = k_of[u]
                has_lead_in = any(is_leader[v] for v in range(u + 1, L + 1))
                if has_seg_in:
                    p.routes[sc(u + 1)] = Route(up, ("RAMP",))
                if has_lead_in:
                    p.routes[lc(k + 1)] = Route(up, ("RAMP",))
                p.routes[lc(k)] = Route("RAMP", (down,))
                p.cfg = {"acc": has_seg_in, "c_acc": sc(u + 1) if has_seg_in else 0,
                         "fwd": has_lead_in, "c_fwd": lc(k + 1) if has_lead_in else 0,
                         "out": True, "c_out": lc(k)}
                p.role = "leader"
            else:
                k = k_of[u]
                if has_seg_in:
                    p.routes[sc(u + 1)] = Route(up, ("RAMP",))
                p.routes[sc(u)] = Route("RAMP", (down,))
                if tree and any(is_leader[v] for v in range(u + 1, L + 1)):
                    p.routes[lc(k + 1)] = Route(up, (down,))      # pass leader traffic through
                p.cfg = {"acc": False, "c_acc": 0, "fwd": has_seg_in,
                         "c_fwd": sc(u + 1) if has_seg_in else 0, "out": True, "c_out": sc(u)}
                p.role = "seg" if has_seg_in else "seg_first"
        # what this arm delivers to the root
        if L >= 1:
            if two_arms:
                root_inputs.append((lc(1) if tree else sc(1), up))
            else:
                if is_leader[1]:                      # S == 1: no segment at the root
                    root_inputs.append((lc(1), up))
                else:
                    root_seg_in = (sc(1), up)
                    if tree and L >= S:
                        root_inputs.append((lc(1), up))

    pr = positions[root]
    if two_arms:
        (ca, ra), (cf, rf) = root_inputs
        acc, fwd = (ca, ra), (cf, rf)
    elif root_seg_in and root_inputs:                # edge tree root: segment then leaders
        acc, fwd = root_seg_in, root_inputs[0]
    elif root_seg_in:                                # edge chain root
        acc, fwd = None, root_seg_in
    else:
        acc, fwd = None, (root_inputs[0] if root_inputs else None)
    for inp in (acc, fwd):
        if inp:
            pr.routes[inp[0]] = Route(inp[1], ("RAMP",))
    pr.cfg = {"acc": acc is not None, "c_acc": acc[0] if acc else 0,
              "fwd": fwd is not None, "c_fwd": fwd[0] if fwd else 0, "out": False, "c_out": 0}
    if not root_owns:
        pr.cfg["own"] = False             # the root holds no partial: its first input is moved into y
    pr.role = "root"
    for p in positions:
        p.cfg = {"is_reduce": True, "n": n, **p.cfg}

    far = max(L for _, L in arms) if arms else 0
    if two_arms:
        pred = model.centre(N, n, S if tree else None) if root == N // 2 else None
    else:
        pred = model.tree(N, n, S) if tree else model.chain(N, n)
    colors = seg_c + lead_c
    return LineCollective(name, "reduce", axis, region, colors, positions, root,
                          info={"n": n, "segment": S if tree else None, "tree": tree, "leaders": n_leaders,
                                "two_arms": two_arms, "far_distance": far, "predicted_cycles": pred})


def row_reduce(region: Region, registry: ColorRegistry, n: int, segment: Optional[int] = None,
               name: str = "row_reduce", root: Optional[int] = None,
               model: Optional["CostModel"] = None, root_owns: bool = True,
               scope: Optional["Scope"] = None, skip: Sequence[int] = ()) -> LineCollective:
    """(c) Sum an n-element f32 vector along each row to the row end (east column by default).

    segment=None (or >= row length) gives the plain 2-color chain; otherwise a
    two-level tree with that segment length (4 colors). segment="auto" picks
    `best_segment`. A root inside the row gives two arms (root takes one stream each).
    root_owns=False: the root contributes no partial of its own (e.g. a row end
    that only collects), so y = sum of the other PEs.
    """
    m = model or SIM
    N = region.width
    r = N - 1 if root is None else root
    if skip:                                  # build over the participants, then insert pass-throughs
        cr, phys = _compact(region, "x", skip)
        rc = phys.index(r)
        if segment == "auto":
            segment = best_segment(max(rc, len(phys) - 1 - rc) + 1, n, m)
        c = _reduce(name, cr, "x", registry, n, segment, rc, m, root_owns, scope)
        return expand_skips(c, skip, region)
    if segment == "auto":
        segment = best_segment(max(r, N - 1 - r) + 1, n, m)
    return _reduce(name, region, "x", registry, n, segment, r, m, root_owns, scope)


def column_reduce(region: Region, registry: ColorRegistry, n: int, segment: Optional[int] = None,
                  name: str = "col_reduce", root: int = 0,
                  model: Optional["CostModel"] = None, root_owns: bool = True,
                  scope: Optional["Scope"] = None) -> LineCollective:
    """(d) Sum an n-element f32 vector along each column to the column head (top row by default)."""
    m = model or SIM
    N = region.height
    if segment == "auto":
        segment = best_segment(max(root, N - 1 - root) + 1, n, m)
    return _reduce(name, region, "y", registry, n, segment, root, m, root_owns, scope)


# ----------------------------------------------------------------------------
# Cost model and segment choice
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    """Latency model in cycles, from the last PE's start to the root holding the result.

    SIM is fitted to the SDK 2.10.1 simulator (tests/collectives/fit_costs.py,
    docs/collectives.md); CS3 projects it onto CS-3 hardware constants.
    """
    hop: float = 2.0          # router hop
    stage: float = 9.0        # chain receive-add-forward stage incl. its one hop
    lead: float = 7.0         # leader stage, CE part only (its S hops are added separately)
    elem: float = 1.0         # per streamed f32 element of a reduction
    word: float = 1.25        # per u32 word of a multicast (async @mov32 receive)
    fixed_chain: float = 40.5
    fixed_tree: float = 52.1
    fixed_mcast: float = 37.3

    def chain(self, N: int, n: int) -> float:
        return (N - 1) * self.stage + n * self.elem + self.fixed_chain

    def tree(self, N: int, n: int, S: Optional[int]) -> float:
        """Edge root; exact recursion over leaders (the far segment may be partial)."""
        if not S or S >= N:
            return self.chain(N, n)
        K = math.ceil(N / S)                            # leaders incl. the root
        seg_len = [S] * (K - 1) + [N - (K - 1) * S]     # leader 0 is the root
        t1 = [(L - 1) * self.stage + n * self.elem for L in seg_len]   # segment sum in y
        out = t1[K - 1]                                 # farthest leader starts emitting
        for k in range(K - 2, -1, -1):
            out = max(t1[k], out + S * self.hop) + self.lead
        return out + n * self.elem + self.fixed_tree

    def _arm_emit(self, L: int, n: int, S: Optional[int]) -> float:
        """Two-armed root: when the arm PE next to the root (u = 1) emits its first element."""
        if not S:
            return (L - 1) * self.stage                 # chain arm
        K = math.ceil(L / S)
        t1 = [(l - 1) * self.stage + n * self.elem for l in [S] * (K - 1) + [L - (K - 1) * S]]
        out = t1[-1]
        for j in range(K - 2, -1, -1):
            out = max(t1[j], out + S * self.hop) + self.lead
        return out

    def centre(self, N: int, n: int, S: Optional[int]) -> float:
        """Root at offset N//2 taking one stream per arm: low arm into y, then high arm."""
        arms = [L for L in (N // 2, N - 1 - N // 2) if L > 0]
        if len(arms) < 2:
            return self.tree(N, n, S)
        S = S if S and S < max(arms) else None
        ce = self.lead if S else self.stage - self.hop
        arr = [self._arm_emit(L, n, S) + self.hop for L in arms]
        done1 = arr[0] + ce + n * self.elem
        return max(done1, arr[1] + ce) + n * self.elem + (self.fixed_tree if S else self.fixed_chain)

    def multicast(self, distance: int, n_words: int) -> float:
        return distance * self.hop + n_words * self.word + self.fixed_mcast


SIM = CostModel()
# CS-3 projection: hop 2.33 (long-row average), stage 12.35 from the hardware chain probe
# (per-PE slope 14.69 = go hop 2.33 + stage; cerebras-wse3-probes/routing-001), the leader
# CE part = stage - hop as in the simulator fit (sim: lead 7.0 = stage 9.0 - hop 2.0), streams at
# 1.125 cycles/wavelet. Fixed parts: simulator values (not measured on hardware).
CS3 = CostModel(hop=2.33, stage=12.35, lead=10.02, elem=1.125, word=1.25 * 1.125)


def segment_closed_form(N: int, model: CostModel = SIM) -> float:
    """S* = sqrt(N · lead / (stage − hop)) — the continuous optimum of the tree model."""
    return math.sqrt(N * model.lead / (model.stage - model.hop))


def best_segment(N: int, n: int = 16, model: CostModel = SIM, centre: bool = False) -> int:
    """Segment length minimizing the model (exhaustive over S = 1..N; ties -> larger S).
    Returns N when the plain chain is fastest. centre=True: root at N//2 (two arms)."""
    f = model.centre if centre else model.tree
    return min(range(1, N + 1), key=lambda S: (f(N, n, S), -S))


# ----------------------------------------------------------------------------
# Checks and CSL emission
# ----------------------------------------------------------------------------

def _step(o: int, d: str, axis: str) -> int:
    lo, hi = _axis_dirs(axis)
    if d == lo:
        return o - 1
    if d == hi:
        return o + 1
    raise ResourceError(f"direction {d} leaves a line along {axis}")


def trace(coll: LineCollective, src: int, color: int) -> List[int]:
    """Follow `color` injected at offset `src` through the routers; return offsets whose tx has RAMP."""
    r0 = coll.positions[src].routes.get(color)
    if r0 is None or r0.rx != "RAMP":
        raise ResourceError(f"{coll.name}: offset {src} does not inject color {color}")
    sinks, frontier, seen = [], [(src, r0)], set()
    while frontier:
        o, r = frontier.pop()
        for d in r.tx:
            if d == "RAMP":
                if o != src or r.rx == "RAMP":       # the source itself only on loopback
                    sinks.append(o)
                continue
            o2 = _step(o, d, coll.axis)
            if not 0 <= o2 < coll.length:
                raise ResourceError(f"{coll.name}: color {color} leaves the line at offset {o}")
            r2 = coll.positions[o2].routes.get(color)
            if r2 is None or r2.rx != OPPOSITE[d]:
                raise ResourceError(f"{coll.name}: color {color} from {o} dropped at {o2} (route {r2})")
            if (o2, color) in seen:
                raise ResourceError(f"{coll.name}: color {color} loops at {o2}")
            seen.add((o2, color))
            frontier.append((o2, r2))
    return sorted(sinks)


def reduction_feeds(coll: LineCollective) -> Dict[int, Dict[str, int]]:
    """Reduce graph from the routes: {receiver offset: {"acc": sender, "fwd": sender}}.
    The root evaluates (own y) + acc then + fwd; every other PE emits (y + acc) + fwd."""
    feeds: Dict[int, Dict[str, int]] = {o: {} for o in range(coll.length)}
    for o, p in enumerate(coll.positions):
        if not p.cfg["out"]:
            continue
        sinks = trace(coll, o, p.cfg["c_out"])
        if len(sinks) != 1:
            raise ResourceError(f"{coll.name}: output of {o} reaches {sinks}")
        dst = coll.positions[sinks[0]].cfg
        c = p.cfg["c_out"]
        role = ("acc" if dst["acc"] and dst["c_acc"] == c else
                "fwd" if dst["fwd"] and dst["c_fwd"] == c else None)
        if role is None or role in feeds[sinks[0]]:
            raise ResourceError(f"{coll.name}: {o} -> {sinks[0]} on color {c} not expected")
        feeds[sinks[0]][role] = o
    return feeds


def verify(coll: LineCollective) -> Dict[str, object]:
    """Static check of a line: every stream lands where a CE expects it, and (reduce) every PE's
    vector reaches the root exactly once; (mcast) every non-root PE receives exactly once."""
    N = coll.length
    if coll.kind == "mcast":
        want = [o for o in range(N) if (o != coll.root or coll.info.get("loopback"))
                and coll.positions[o].role != "pass"]
        sinks = trace(coll, coll.root, coll.colors[0]) if want else []
        if sinks != want:
            raise ResourceError(f"{coll.name}: multicast reaches {len(sinks)} of {len(want)} PEs")
        return {"receivers": len(sinks)}
    feeds = reduction_feeds(coll)
    for o, p in enumerate(coll.positions):
        want = [k for k in ("acc", "fwd") if p.cfg[k]]
        if sorted(feeds[o]) != sorted(want):
            raise ResourceError(f"{coll.name}: offset {o} expects inputs {want}, gets {feeds[o]}")

    def members(o: int, depth: int = 0) -> List[int]:
        if depth > N:
            raise ResourceError(f"{coll.name}: reduction graph has a cycle")
        return [o] + [m for s in feeds[o].values() for m in members(s, depth + 1)]
    got = sorted(members(coll.root))
    want = [o for o in range(N) if coll.positions[o].role != "pass"]
    if got != want:
        raise ResourceError(f"{coll.name}: root sums {len(got)} contributions, expected {len(want)}")
    return {"contributions": len(got), "ce_inputs": sum(len(v) for v in feeds.values())}


def merge_routes(*plans: Dict[int, Route]) -> Dict[int, Route]:
    """Union of color->route maps for one PE; a color may appear once (one rx per color)."""
    out: Dict[int, Route] = {}
    for p in plans:
        for c, r in p.items():
            if c in out and out[c] != r:
                raise ResourceError(f"color {c} configured twice on one PE: {out[c]} vs {r}")
            out[c] = r
    return out


def csl_route(route: Route) -> str:
    return (".{ .routes = .{ .rx = .{" + route.rx + "}, .tx = .{" + ", ".join(route.tx) + "} } }")


def csl_value(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, dict):
        return csl_struct(v)
    if isinstance(v, str):
        return v                      # raw CSL expression
    raise TypeError(v)


def csl_struct(d: Dict[str, object]) -> str:
    return ".{ " + ", ".join(f".{k} = {csl_value(v)}" for k, v in d.items()) + " }"


def csl_color_configs(x: int, y: int, routes: Dict[int, Route], indent: str = "  ") -> List[str]:
    return [f"{indent}@set_color_config({x}, {y}, @get_color({c}), {csl_route(r)});"
            for c, r in sorted(routes.items())]


def csl_routes_loop(coll: LineCollective, indent: str = "  ") -> str:
    """Route emission for a full region: the pattern depends only on the offset along the axis,
    so emit one loop over the orthogonal axis (W or H blocks of a few lines each)."""
    r = coll.region
    lines = [f"{indent}// {coll.name}: {coll.kind} along {coll.axis}, colors {list(coll.colors)}"]
    if coll.axis == "x":
        lines.append(f"{indent}for (@range(u16, {r.y0}, {r.y0 + r.height}, 1)) |y| {{")
        for o, p in enumerate(coll.positions):
            for c, rt in sorted(p.routes.items()):
                lines.append(f"{indent}  @set_color_config({r.x0 + o}, y, @get_color({c}), {csl_route(rt)});")
    else:
        lines.append(f"{indent}for (@range(u16, {r.x0}, {r.x0 + r.width}, 1)) |x| {{")
        for o, p in enumerate(coll.positions):
            for c, rt in sorted(p.routes.items()):
                lines.append(f"{indent}  @set_color_config(x, {r.y0 + o}, @get_color({c}), {csl_route(rt)});")
    lines.append(f"{indent}}}")
    return "\n".join(lines)


def describe(coll: LineCollective) -> str:
    roles: Dict[str, int] = {}
    for p in coll.positions:
        roles[p.role] = roles.get(p.role, 0) + 1
    return (f"{coll.name}: {coll.kind} axis={coll.axis} N={coll.length} root={coll.root} "
            f"colors={list(coll.colors)} roles={roles} info={coll.info}")


if __name__ == "__main__":
    # Production geometry summary: 320 x 544 region, orientation A and B.
    reg = ColorRegistry()
    R = Region(0, 0, 320, 544)
    for coll in (column_multicast(R, reg, 9, "A.mcast"),
                 row_reduce(R, reg, 64, "auto", "A.reduce"),
                 row_multicast(R, reg, 17, "B.mcast"),
                 column_reduce(R, reg, 16, "auto", "B.reduce")):
        print(describe(coll), verify(coll))
    print("colors:", reg.table(), "free:", reg.free())
    for N in (320, 544):
        print(N, "S* closed form", round(segment_closed_form(N), 1), "best", best_segment(N, 16))
