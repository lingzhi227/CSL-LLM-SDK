"""Declared run-time reconfigurations: every CSL module that rebinds a queue or changes a route while the program
runs, the protocol that keeps it safe, and a check of that protocol against a generated program's plan.

A run-time rebind is safe only if nothing of the next flow can already be waiting on the old color when it
happens (simfab stops with "Attempt to remap input queue .., but the router is holding wavelets"; CS-3 delivers the
held words to the new binding: docs/pipeline.md §2). Each entry says how many positions (or tokens, or blocks) can
be in flight when the module rebinds and which protocol bounds that:
  lock-step   one item on the wafer at a time (the unpipelined token loop, host-driven passes), or an order inside
              one PE / one region that makes the next item impossible before the rebind;
  credit      region pipelining's credits (gen/handoff.py credit routes, csl/lib/handoff.csl credit(), the corner's
              gate on `taken`): one token in the embedding, one position per hand-off lane;
  MQ          a head with its own hand-off queue never rebinds it (the merge input uses the norm queue; a folded
              head, which has none, a free input queue, or its quantize-scale queue from its last scale to its next max);
  load-time   once, before the first pass;
  test-only   bench and probe programs, never in a wafer program.
tools/protocol_check.py finds the modules a layout's programs reach, flags every reconfiguration in a module not
declared here, and runs the declared protocol's check on the layout's plan.json. The table is docs/pipeline.md
§3a; keep the two together.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass(frozen=True)
class Protocol:
    reconfigures: str                     # which queue / route, by whom, when
    in_flight: str                        # what may be on its way when it happens
    protocol: str                         # lock-step | credit | MQ | load-time | test-only (and combinations)
    check: Callable[[dict], List[str]]    # plan.json -> problems (empty: the protocol holds for this program)


def _wafer(plan: dict) -> dict:
    return plan.get("wafer") or {}


def pipelined(plan: dict) -> bool:
    """A region-pipelined program (gen/wafer.py --pipeline): more than one position on the wafer at once."""
    return bool(((_wafer(plan).get("head") or {}).get("loop") or {}).get("pipeline"))


def _credit(plan: dict) -> dict:
    return (_wafer(plan).get("handoff") or {}).get("credit") or {}


def _corner_credit(plan: dict) -> List[str]:
    """The embedding sees one token at a time: unpipelined (lock-step) or the corner credit."""
    if not pipelined(plan):
        return []
    c = _credit(plan)
    return [] if (c.get("head") or c.get("root")) and c.get("color") else ["pipelined, but no region 0 -> corner credit"]


def _handoff(plan: dict) -> List[str]:
    """Shared queues rebind right after a receive (one position per lane: the gates), heads with their own queue
    never rebind it (MQ); unpipelined: one position on the wafer."""
    if not pipelined(plan):
        return []
    c, nr = _credit(plan), int(_wafer(plan).get("NR", 1))
    out = _corner_credit(plan)
    if len(c.get("boundaries", [])) != nr - 1:
        out.append(f"pipelined, {len(c.get('boundaries', []))} boundary gates for {nr} regions")
    if "merge_on_norm_queue" not in c:
        out.append("pipelined, no MQ roles (merge_on_norm_queue)")
    mq = {tuple(h) for k in ("merge_on_norm_queue", "merge_on_free_queue", "merge_on_scale_queue") for h in c.get(k, [])}
    for h in c.get("merge_own_queue", []):
        if tuple(h) not in mq:
            out.append(f"pipelined, head {h} forwards a merge on its own queue without MQ (norm, free or scale queue)")
    loop = (_wafer(plan).get("head") or {}).get("loop") or {}
    group = int(loop.get("group", int(loop.get("verify", 0)) + 1))
    if loop.get("verify") and group > 1:              # P-groups: region 0 rebinds its shared queue once per row
        rows = (_wafer(plan).get("handoff") or {}).get("rows") or {}
        n0 = len(((_wafer(plan).get("handoff") or {}).get("embed") or {}).get("lane_of", []) or
                 (_wafer(plan).get("embed") or {}).get("heads", []))     # the table's lanes, or the cell holders'
        if rows.get("rounds") != group or len(rows.get("heads", [])) != n0 or n0 == 0:
            out.append(f"verify: region 0's {n0} embedding receivers need {group} receive rounds "
                       f"(one row per credit), the plan has {rows or 'none'}")
    return out


def _none(plan: dict) -> List[str]:
    return []


def _q_share(plan: dict) -> List[str]:
    """The quantize-queue share holds only with one position per pass (the next job's max does not wait otherwise)."""
    return ["--head-q-share with P > 1"] if plan.get("q_share") and int(plan.get("P", 1)) > 1 else []


def _test_only(plan: dict) -> List[str]:
    return ["a test / bench module in a wafer program"] if _wafer(plan) else []


# Signals: run-time conditions carried in data rather than by a reconfiguration (no rebind, nothing for
# protocol_check to find in the code); listed so the design of record has every one (docs/integrated-build.md §6).
SIGNALS: Dict[str, str] = {
    "KV-only steps send no y": (
        "an MTP step whose tag has bit 31 (prefill: KV only) gets a negative last norm factor from the MTP norm root "
        "(csl/mlp/normroot.csl KVO, csl/lib/headnorm.csl neg; rsqrt is always > 0, so the sign is unambiguous); the "
        "MTP heads skip their hand-off when the factor is negative (csl/mlp/head.csl KVO). Block 2's values of such a "
        "step are unused; its k / v went to the pool in block 1 (docs/mtp.md §7.6)"),
}

PROTOCOLS: Dict[str, Protocol] = {
    "csl/lib/handoff.csl": Protocol(
        "a head's hand-off input queue (shared with the norm factor: -> arrival color at the pass end, back after the "
        "receive; -> merge-input color at the last norm, back after the forwards), the MQ norm queue, a folded head's "
        "MQ quantize-scale queue (-> merge-input color after its last quantize, back after the forwards)",
        "one position per lane; the merge input of this pass only",
        "lock-step (unpipelined) | credit + gates + MQ (--pipeline) | + per-row credit (--verify: region 0 takes "
        "a pass's rows one per round, the queue back to the norm after each)", _handoff),
    "csl/embed/table.csl": Protocol(
        "a table PE's data queue -> the color of the child that holds the token's row, per token",
        "one token whose words a child may still be sending", "lock-step | corner credit", _corner_credit),
    "csl/lib/embed_holder.csl": Protocol(
        "a holder's one queue: token color -> a child's color -> token color per token; its routes and output queues "
        "once at start() from the tab (run-time routes)",
        "one token in the holder tree", "lock-step | corner credit; routes: load-time", _corner_credit),
    "csl/lib/embed_decode.csl": Protocol(
        "region 0's head queue -> the lane color (shared: the norm queue), at its pass end",
        "one row in the lane", "lock-step | corner credit", _corner_credit),
    "csl/mlp/head.csl": Protocol(
        "Q_SHARE (gen/mlp.py --head-q-share, P = 1, exact norm): (1) a middle head's one quantize queue: max -> scale "
        "color when its max op is done (got_max), back when the scale is in, before its A send; (2) a group end "
        "without a free queue (q_nq): the norm factor queue -> its Q color (first head: scale; last: max) when the "
        "factor is in (norm_ready), back to the factor when the Q word is in, before its A send, or at a pass's last "
        "job on to the hand-off merge color (prepare_send); (3) on region 0 that queue is also the shared row receive "
        "(csl/lib/handoff.csl): lane color at the pass end, factor when the row is in",
        "none, every switch causal: one factor, one max and one scale word per block; a Q word only after this head's "
        "factor (the root's max needs this head's max, sent after it); the next factor, the west neighbour's next max "
        "and the upstream merge words only after this head's A input (the next block's h, and the upstream heads' "
        "pass end, need every head's A input); the next row only after this head's pass end",
        "lock-step inside one PE", _q_share),
    "csl/mlp/rowend.csl": Protocol(
        "the band-reply queue: GDN reply color <-> attention reply color (SHARE_UP, folded norm), before each mixer "
        "block's sums leave", "one mixer block of one position (region-internal)", "lock-step", _none),
    "csl/lib/cellload.csl": Protocol(
        "the load color's route (reset_routes), once after the cell's load", "nothing (before the first pass)",
        "load-time", _none),
    "csl/embed/probe/holder.csl": Protocol("test program", "-", "test-only", _test_only),
    "csl/bench/colload/head.csl": Protocol("bench program", "-", "test-only", _test_only),
}
