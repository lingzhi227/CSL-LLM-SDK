"""Two-level tree reduces whose segments grow toward the root: the routes, colors, queues and PE programs of framework/gen/collectives.py `_reduce`, with other leaders.

In a tree of equal segments all segment sums are ready at the same time, but the leaders' chain reaches the leaders near the root last: those wait for it with their sums in hand. A segment may be as long as the chain needs to
come by. The words then pass fewer adders: on an arm of 312 PEs 13 leaders and 2 + 13 adders on the way instead of 20 + 16; about 165 cycles less on the CS-3, on an arm of 104 PEs 65.

    row_reduce_tapered(region, registry, n, name, root, model, root_owns, scope),  column_reduce_tapered(..)          a root inside the line (two arms)
    leaders(L, model)            distances from the root, ascending; the first is 1
    python3 models/muse/gen/taper.py L ..          the plan of arms of L PEs, against equal segments

Segment lengths are even, so that a leader's place in the checkerboard of the segment colors does not vary and the number of PE classes stays what it was. The order of the additions differs from that of equal segments: the
last bits of f32 sums do too.
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.gen import collectives as fc                                     # noqa: E402


def arrival(u: Tuple[int, ...], L: int, m: fc.CostModel) -> float:
    """cycles from the PEs' common start to the first word at the root, streams joined by FIFOs (csl/lib/reduce_stream.csl)"""
    ce, t = m.stage - m.hop, None
    for a, b in reversed(list(zip(u, u[1:] + (L + 1,)))):
        own = (b - 1 - a) * m.stage
        t = (own if t is None else max(own, t + (b - a) * m.hop)) + ce
    return t + m.hop


def leaders(L: int, m: fc.CostModel) -> Tuple[int, ...]:
    ce = m.stage - m.hop

    @lru_cache(None)
    def best(a):                                                                # a leader at distance a: (when its first word leaves, the leaders behind it)
        r = ((L - a) * m.stage + ce, ())
        for b in range(a + 2, L + 1, 2):
            t, rest = best(b)
            r = min(r, (max((b - 1 - a) * m.stage, t + (b - a) * m.hop) + ce, (b,) + rest), key=lambda v: (v[0], len(v[1])))
        return r
    for a in range(L, 0, -1): best(a)                                           # (from the far end, or the recursion gets deep)
    return (1,) + best(1)[1]


def _tapered(name, region, axis, registry, n, root, model, root_owns, scope) -> fc.LineCollective:
    N = region.width if axis == "x" else region.height
    assert 0 < root < N - 1, "a root inside the line"
    plans = {L: leaders(L, model) for L in {root, N - 1 - root}}

    def arm_plan(L, S, base):                                                   # in the place of collectives._arm_plan: equal segments of S
        assert base == 1
        at = plans[L]
        is_leader = [u in at for u in range(L + 1)]
        k_of = [sum(v <= u for v in at) for u in range(L + 1)]
        return is_leader, k_of
    equal = fc._arm_plan
    fc._arm_plan = arm_plan
    try: c = fc._reduce(name, region, axis, registry, n, 2, root, model, root_owns, scope)
    finally: fc._arm_plan = equal
    c.info.update(segment={side: list(plans[L]) for side, L in (("lo", root), ("hi", N - 1 - root))}, predicted_cycles=None)
    return c


def row_reduce_tapered(region: fc.Region, registry, n: int, name: str, root: int, model: fc.CostModel, root_owns: bool = True, scope: Optional[fc.Scope] = None) -> fc.LineCollective:
    return _tapered(name, region, "x", registry, n, root, model, root_owns, scope)


def column_reduce_tapered(region: fc.Region, registry, n: int, name: str, root: int, model: fc.CostModel, root_owns: bool = True, scope: Optional[fc.Scope] = None) -> fc.LineCollective:
    return _tapered(name, region, "y", registry, n, root, model, root_owns, scope)


if __name__ == "__main__":
    for L in map(int, sys.argv[1:]):
        u = leaders(L, fc.CS3)
        S = min(range(1, L + 1), key=lambda S: arrival(tuple(range(1, L + 1, S)), L, fc.CS3))
        eq = tuple(range(1, L + 1, S))
        print(f"{L}: {len(u)} leaders, segments {[b - a for a, b in zip(u, u[1:] + (L + 1,))]}: {arrival(u, L, fc.CS3):.0f} cycles;  the best equal segments, {S}: {arrival(eq, L, fc.CS3):.0f};  a chain {arrival((1,), L, fc.CS3):.0f}")
