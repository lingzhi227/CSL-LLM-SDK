"""The corner's verify log of a turn with MTP drafts, per pass (csl/lmhead/corner.csl VERIFY with the MTP's draft chain,
docs/integrated-build.md §4.2): the one derivation of the session record's acceptance fields (host/session.py) and of
the draft checks (tests/test_region_gdn.py mtp_checks, tools/mtp_draft_check.py).

The log (host/closed_loop run_verify / stream_verify `entries`): one entry per issued position, in issue order,
[input id, tag, output id, TSC], tag = [slot:4 | pass:8 | draft:1 | fill:1 | prompt:1 | p:17] (ref/verdict.py). A
turn issues its prompt ids, then pass after pass: the certain token at the pass's first position, then its drafts by
depth (a draft enters region 0 as soon as the MTP makes it; once the next pass's certain token is issued the corner
drops the older pass's MTP outputs, so the log is grouped by pass). A pass accepts its leading drafts that equal the
outputs before them, emits accepted + 1 tokens (fewer when the turn's limit ends it) and leaves the positions after
the rejection stale (they run again in the next pass).

    acc = turn_acceptance(entries, p0, n_prompt, emitted, K)
    acc["passes"]   # [{pass, first_position, certain, drafts, outputs, accepted, emitted, stale}] (the session record's format)
    acc["hist"], acc["tokens_per_pass"], acc["E"], acc["emitted_ids"], acc["last_verified"]
    seq = issue_order(prompt_ids, p0, acc["passes"])   # [(input id, position, kind)] kind: prompt / certain / draft
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

P_BITS = 17
P_MASK = (1 << P_BITS) - 1
PROMPT_BIT = 1 << P_BITS            # csl/lmhead/corner.csl PROMPT_BIT
FILL_BIT = 1 << (P_BITS + 1)        # FILL_BIT (P-groups only)
DRAFT_BIT = 1 << (P_BITS + 2)       # ref/verdict.py DRAFT_BIT
PASS_SHIFT = 20                     # [slot:4 | pass:8] above: the corner compares tag & 0xFFF00000


def kind(tag: int) -> str:
    return "prompt" if tag & PROMPT_BIT else "fill" if tag & FILL_BIT else "draft" if tag & DRAFT_BIT else "certain"


def turn_acceptance(entries: Sequence[Sequence[int]], p0: int, n_prompt: int, emitted: int, K: int) -> Dict[str, object]:
    """Per pass of one turn and the turn's acceptance (module docstring). entries: the turn's log in issue order; p0:
    its first prompt position; emitted: the corner's emitted count (the prompt's last output included); K: drafts
    per pass."""
    last_at: Dict[int, int] = {}
    for i, e in enumerate(entries):                 # the last pass at a position is the one that stands
        last_at[e[1] & P_MASK] = i
    last_pp = p0 + n_prompt - 1
    emit = [int(entries[last_at[last_pp + k]][2]) for k in range(emitted) if last_pp + k in last_at]
    passes: List[Dict[str, object]] = []
    for e in entries:
        tg, k_ = int(e[1]), kind(int(e[1]))
        if k_ == "certain":
            passes.append(dict(pass_=tg >> PASS_SHIFT, first_position=tg & P_MASK, certain=int(e[0]), drafts=[],
                               outputs=[int(e[2])]))
        elif k_ == "draft":
            ps = passes[-1]
            assert tg >> PASS_SHIFT == ps["pass_"] and (tg & P_MASK) == ps["first_position"] + len(ps["drafts"]) + 1, \
                f"a draft out of its pass's order: {e}"
            ps["drafts"].append(int(e[0]))
            ps["outputs"].append(int(e[2]))
    out = []
    for ps in passes:
        a = 0
        while a < len(ps["drafts"]) and ps["drafts"][a] == ps["outputs"][a]:
            a += 1
        q0 = ps["first_position"]
        em = [emit[q - last_pp] for q in range(q0, q0 + a + 1) if 0 <= q - last_pp < len(emit)]
        out.append({"pass": ps["pass_"], "first_position": q0, "certain": ps["certain"], "drafts": ps["drafts"],
                    "outputs": ps["outputs"], "accepted": a, "emitted": em,
                    "stale": [q0 + j for j in range(a + 1, len(ps["drafts"]) + 1)]})
    hist = [0] * (K + 1)
    for ps in out:
        hist[min(ps["accepted"], K)] += 1
    tokens = [len(ps["emitted"]) for ps in out]
    return dict(passes=out, hist=hist, tokens_per_pass=tokens, E=round(sum(tokens) / max(1, len(out)), 3),
                emitted_ids=emit, last_verified=last_pp + len(emit) - 1)


def issue_order(prompt_ids: Sequence[int], p0: int, passes: Sequence[Dict[str, object]]) -> List[Tuple[int, int, str]]:
    """The turn's issued tokens in the corner's order, (input id, position, kind): the prompt, then each pass's
    certain token and its drafts by depth (every token is one MTP step, in this order; docs/integrated-build.md §4.2)."""
    seq = [(int(t), p0 + k, "prompt") for k, t in enumerate(prompt_ids)]
    for ps in passes:
        q0 = int(ps["first_position"])
        seq.append((int(ps["certain"]), q0, "certain"))
        seq += [(int(d), q0 + j + 1, "draft") for j, d in enumerate(ps["drafts"])]
    return seq
