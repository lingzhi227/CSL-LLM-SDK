"""The head corner's verdict in streamed MTP verify (docs/mtp.md §4.1, §4.6, §7.5): which argmaxes become tokens,
where a pass ends, which drafts enter region 0. Pure control logic over the 32-bit position tag
[slot:4 | pass:8 | draft:1 | spare:2 | p:17] (csl/lib/postag.csl); csl/lmhead/verdict.csl is its CSL twin.

Events, in the corner's arrival order:
  start(n, x)      decode starts after the prompt: x = x_{n+1}, the main argmax at the last prompt position n
                   (already emitted: the first generated token)
  draft(tag, d)    the MTP's argmax d_j of the current chain: tag.p = n + 1 + j, the position it is admitted at
  main(tag, t)     the main argmax of the token issued at position tag.p (region 3's output, through the head)
Actions (the corner's outputs):
  ("issue", tag, token)  token into region 0 at position tag.p (tag.draft: 1 for a draft)
  ("mtp", tag, token)    the MTP's next input: token with the head's normalized hidden of position tag.p - 1
                         (pass start: x_{n+1} with n_n; then each admitted d_j with m_j), its output for tag.p;
                         after d_k it is the chain's fill step (its KV slot; an argmax beyond k is dropped)
  ("emit", token)        a verified token
  ("end", pass)          the pass ends (its last emitted token is the next pass's x_{n+1})
  ("stop",)              EOS among the emitted tokens, or the token budget reached: nothing more is issued

Rules (docs/mtp.md §4.6): a draft of the current pass enters at the next free position while fewer than k are
in; a main output of an old pass (stale: after a rejected draft) is dropped; a main output at p is emitted, and
the pass goes on only if position p + 1 holds a draft equal to it, else it ends there (a mismatch, or the bonus
after the last admitted draft) and the next pass starts at p with that token.

    python3 ref/verdict.py      # replays the recorded streamed loops (tests/result-streamed-loop*.json)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

P_BITS = 17
P_MASK = (1 << P_BITS) - 1
DRAFT_BIT = 1 << (P_BITS + 2)                  # [slot:4 | pass:8 | draft:1 | spare:2 | p:17]
PASS_SHIFT = P_BITS + 3


def tag(p: int, pass_id: int = 0, draft: bool = False, slot: int = 0) -> int:
    assert 0 <= p <= P_MASK
    return (slot & 0xF) << 28 | (pass_id & 0xFF) << PASS_SHIFT | (DRAFT_BIT if draft else 0) | p


def tag_p(t: int) -> int:
    return t & P_MASK


def tag_pass(t: int) -> int:
    return (t >> PASS_SHIFT) & 0xFF


class Verdict:
    """The corner's state: pass id, last verified position n, the drafts admitted in this pass (at most k)."""

    def __init__(self, k: int, eos: Sequence[int] = (), max_new: Optional[int] = None):
        self.k, self.eos, self.max_new = k, set(int(e) for e in eos), max_new
        self.P, self.n, self.drafts, self.emitted, self.stopped = 0, -1, [], 0, False

    def start(self, n: int, x: int) -> List[tuple]:
        self.P, self.n, self.drafts, self.emitted = 0, n, [], 1
        if int(x) in self.eos or (self.max_new is not None and self.max_new <= 1):
            self.stopped = True
            return [("stop",)]
        return self._open(x)

    def _open(self, x: int) -> List[tuple]:
        """A pass starts at n with x_{n+1}: issue it, start the MTP chain."""
        acts = [("issue", tag(self.n + 1, self.P), int(x))]
        if self.k:
            acts.append(("mtp", tag(self.n + 2, self.P, True), int(x)))
        return acts

    def draft(self, tg: int, d: int) -> List[tuple]:
        a = len(self.drafts)
        if self.stopped or tag_pass(tg) != self.P or tag_p(tg) != self.n + 2 + a or a == self.k:
            return []                                           # an old chain's, or beyond k: dropped
        self.drafts.append(int(d))
        return [("issue", tag(self.n + 2 + a, self.P, True), int(d)),
                ("mtp", tag(self.n + 3 + a, self.P, True), int(d))]     # the next depth (after d_k: the fill)

    def main(self, tg: int, t: int) -> List[tuple]:
        if self.stopped or tag_pass(tg) != self.P:
            return []                                           # stale: a position after a rejected draft
        p = tag_p(tg)
        j = p - (self.n + 1)
        assert 0 <= j <= len(self.drafts), (p, self.n, self.drafts)
        acts = [("emit", int(t))]
        self.emitted += 1
        if int(t) in self.eos or (self.max_new is not None and self.emitted >= self.max_new):
            self.stopped = True
            return acts + [("end", self.P), ("stop",)]
        if j < len(self.drafts) and int(t) == self.drafts[j]:
            return acts                                         # p + 1 holds the right token: go on
        acts.append(("end", self.P))
        self.P, self.n, self.drafts = (self.P + 1) & 0xFF, p, []
        return acts + self._open(t)


def streamed_events(record: dict, k: int, seed: int = 1, late: float = 0.0) -> Tuple[int, int, list]:
    """The corner's events of a recorded streamed loop (host/loop.generate_streamed: passes with start, drafts,
    accepted, and generated_ids), in a wafer order: every pass's k drafts, then its verified main outputs, then
    its stale positions' outputs (random tokens: an old pass id drops them). late > 0: that share of a pass's
    stale outputs arrives after the next pass's first events. Returns (n0, x, events)."""
    rng = random.Random(seed)
    gen = [int(t) for t in record["generated_ids"]]
    passes = record["passes"]
    n0 = passes[0]["start"]
    events, carry, g, P = [], [], 1, 0
    for ps in passes:
        n, drafts, acc = ps["start"], ps["drafts"], ps["accepted"]
        here = [("draft", tag(n + 2 + j, P, True), int(d)) for j, d in enumerate(drafts[:k])]
        here[1:1] = carry                                       # an earlier pass's late stale outputs
        carry = []
        for j in range(acc + 1):
            if g < len(gen):
                here.append(("main", tag(n + 1 + j, P, j > 0), gen[g]))
                g += 1
        stale = [("main", tag(n + 1 + j, P, True), rng.randrange(1 << 17)) for j in range(acc + 1, len(drafts) + 1)]
        cut = len(stale) - int(round(late * len(stale)))
        here += stale[:cut]
        carry = stale[cut:]
        events += here
        P = (P + 1) & 0xFF
    return n0, gen[0], events + carry


def replay(n0: int, x: int, events: list, k: int, eos=(), max_new=None) -> Tuple[List[int], List[int], list]:
    """Run the verdict over events: (emitted tokens incl. x, accepted drafts per pass, every action)."""
    v = Verdict(k, eos, max_new)
    acts = v.start(n0, x)
    for kind, tg, val in events:
        acts += v.draft(tg, val) if kind == "draft" else v.main(tg, val)
    emitted = [x] + [a[1] for a in acts if a[0] == "emit"]
    accepted, cur = [], 0
    for a in acts:
        if a[0] == "emit":
            cur += 1
        elif a[0] == "end":
            accepted.append(cur - 1)
            cur = 0
    return emitted, accepted, acts


def _check():
    root = Path(__file__).resolve().parents[1] / "tests"
    ok = True
    for f in sorted(root.glob("result-streamed-loop*.json")):
        d = json.loads(f.read_text())
        if "generated_ids" not in d:                            # older records: no ids
            continue
        for name, run in d["runs"].items():
            rec = dict(run, generated_ids=d["generated_ids"])
            for late in (0.0, 0.5, 1.0):
                n0, x, ev = streamed_events(rec, d["k"], late=late)
                emitted, accepted, _ = replay(n0, x, ev, d["k"], max_new=len(d["generated_ids"]))
                good = emitted == [int(t) for t in d["generated_ids"]] and accepted == [p["accepted"] for p in run["passes"]]
                ok &= good
                print(f"{f.name} {name} late {late}: {len(ev)} events, {len(run['passes'])} passes, "
                      f"ids {'==' if emitted == d['generated_ids'] else '!='} generated, accepted "
                      f"{'==' if accepted == [p['accepted'] for p in run['passes']] else '!='} recorded")
    print("PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(_check())
