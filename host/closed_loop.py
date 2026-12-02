"""The closed token loop's host protocol (csl/lmhead/corner.csl LOOP, docs/lmhead.md §7 item 5).

The corner holds two symbols:
  wt   = [n_prompt, n_pass, turn id, R, M, (W,) EOS ids (EOS_MAX; unused: NO_TOKEN), prompt ring (id k at k mod R)]
  lrec = [passes of the turn, then [token, TSC] of pass p at 1 + 2 (p mod M)]
W is there only in a region-pipelined program (gen/wafer.py --pipeline, plan wafer.head.loop.pipeline; docs/
pipeline.md): the turn's window, the most prompt passes in flight at once (1: one at a time, the unpipelined
protocol). `loop_window()` gives it: the device's `window_override` (tests, A/B runs on one program), else the
build's default. The protocol below is the same either way: the corner logs the passes in order.
A turn: its counts, EOS ids and the prompt's first ring of ids go to wt, then ONE f_run; the passes run on
their own data (csl/lib/runctl.csl), and the host reads the log until the wafer stops (a generated EOS, or
the budget n_pass). A prompt longer than the ring is streamed: ids are written ahead and the budget raised
to cover them, and an f_run resumes a held send. The budget may also be lowered during a turn: the corner
sends no token once the passes started reach it (`stream_closed(stop=...)`).

`ClosedLoop` is a mixin for any device with that corner: host/wafer_device.WaferDevice (the CS-3 or
simulator program) and host/corner_model.CornerModel (a host model of the corner, for the stub session and
the session tests). The device provides h2d / d2h of (x, y) rectangles, corner(), rt.launch / rt.task_wait,
log, stall_report(), and the attributes head (plan wafer.head, for its "loop" sizes), embed, used, turn,
next_position, kv_capacity and ring_override.
"""
from __future__ import annotations

import time
from typing import List, Callable, Iterator, Optional, Sequence, Tuple

import numpy as np


def cycles_by_position(tsc, width: int = 1024) -> list:
    """Per position band of `width`: the median and max of the corner's pass-to-pass cycles (pass p's
    token time minus pass p - 1's, i.e. the pass at position p; 32-bit TSC differences)."""
    d = (np.diff(np.asarray(tsc, np.int64)) % (1 << 32)).astype(np.int64)
    out = []
    for p0 in range(1, len(tsc), width):
        v = d[p0 - 1:p0 - 1 + width]
        out.append(dict(positions=[p0, p0 + len(v) - 1], median=float(np.median(v)), max=int(v.max())))
    return out



class VerifyReplay:
    """The host's view of a verify turn (csl/lmhead/corner.csl VERIFY / MTPT, docs/pipeline.md §7): the corner logs one
    entry [input id, tag, output id, TSC] per region output, in issue order; replaying the corner's own verdict
    (ref/verdict.Verdict) on those entries gives the emitted ids and one record per verify pass. Drafts (ring or MTP)
    are the entries with the draft bit: each is admitted into its pass when it is seen, before the output of the
    position just before it is judged (so `feed` judges an entry once the next one is in; `finish` judges the last).

    Per pass: {pass, first_position, certain, drafts: [ids by depth], outputs: [ids from first_position on, judged in
    this pass], accepted, emitted: [ids], stale} (accepted: drafts that matched, = len(emitted) - 1 unless the turn
    stopped inside the pass: then its leading drafts equal to its outputs, those after the stop too, as
    host/mtp_log.turn_acceptance counts them; stale: this pass's outputs that came after its end)."""

    PROMPT_BIT, FILL_BIT = 1 << 17, 1 << 18

    def __init__(self, k: int, n_prompt: int, p0: int, limit: Optional[int] = None, eos: Sequence[int] = ()):
        from ref import verdict as V
        self.V = V
        self.vd = V.Verdict(k, eos=eos, max_new=limit)
        self.last_pp = p0 + n_prompt - 1             # the prompt's last position: its output starts decode
        self.passes: List[dict] = []
        self.emitted: List[Tuple[int, int, int]] = []   # (position of the output, id, corner TSC)
        self.last_verified: Optional[int] = None
        self.stopped = False
        self._pending = None
        self._cur: Optional[dict] = None

    def _open(self, tag: int, certain: int):
        V = self.V
        self._cur = dict(pass_id=V.tag_pass(tag), first_position=V.tag_p(tag), certain=int(certain), drafts=[],
                         outputs=[], emitted=[], accepted=0, stale=0, closed=False, stopped=False, rest=[])
        self.passes.append(self._cur)

    def _judge(self, e) -> List[Tuple[int, int, int]]:
        V, new = self.V, []
        tin, tag, out, ts = (int(v) for v in e)
        acts = self.vd.main(tag, out)
        if not acts:                                  # stale: a position after its pass ended (or after a stop)
            for r in reversed(self.passes):
                if r["pass_id"] == V.tag_pass(tag):
                    r["stale"] += 1
                    r["rest"].append(out)
                    break
            return new
        cur = self._cur
        cur["outputs"].append(out)
        for a in acts:
            if a[0] == "emit":
                new.append((V.tag_p(tag), int(a[1]), ts))
                cur["emitted"].append(int(a[1]))
                self.last_verified = V.tag_p(tag)
            elif a[0] == "end":
                cur["closed"] = True
                cur["accepted"] = len(cur["emitted"]) - 1
            elif a[0] == "stop":
                self.stopped = cur["stopped"] = True
            elif a[0] == "issue" and not a[1] & V.DRAFT_BIT:
                self._open(a[1], a[2])
        return new

    def feed(self, e) -> List[Tuple[int, int, int]]:
        """One more log entry; the emitted tokens it makes final, as (position, id, TSC)."""
        V, new = self.V, []
        tin, tag, out, ts = (int(v) for v in e)
        if tag & (self.PROMPT_BIT | self.FILL_BIT):
            if tag & self.PROMPT_BIT and V.tag_p(tag) == self.last_pp:   # the first generated token
                new.append((self.last_pp, out, ts))
                self.last_verified = self.last_pp
                acts = self.vd.start(self.last_pp, out)
                if any(a[0] == "stop" for a in acts):
                    self.stopped = True
                for a in acts:
                    if a[0] == "issue" and not a[1] & V.DRAFT_BIT:
                        self._open(a[1], a[2])
            self.emitted += new
            return new
        if tag & V.DRAFT_BIT:                         # a draft the corner issued: listed in its pass (stale ones too)
            if self._cur is not None and V.tag_pass(tag) == self._cur["pass_id"] and not self._cur["closed"]:
                self.vd.draft(tag, tin)               # admitted before the position before it is judged
            for r in reversed(self.passes):
                if r["pass_id"] == V.tag_pass(tag):
                    r["drafts"].append(tin)
                    break
        if self._pending is not None:
            new += self._judge(self._pending)
        self._pending = e
        self.emitted += new
        return new

    def finish(self) -> List[Tuple[int, int, int]]:
        new = self._judge(self._pending) if self._pending is not None else []
        self._pending = None
        self.emitted += new
        return new

    def records(self) -> List[dict]:
        def matched(r):                              # a stopped pass: its leading drafts equal to its outputs
            outs, a = r["outputs"] + r["rest"], 0
            while a < min(len(r["drafts"]), len(outs)) and r["drafts"][a] == outs[a]:
                a += 1
            return a
        return [dict(pass_id=r["pass_id"], first_position=r["first_position"], certain=r["certain"],
                     drafts=list(r["drafts"]), outputs=list(r["outputs"]),
                     accepted=matched(r) if r["stopped"] else r["accepted"],
                     emitted=list(r["emitted"]), stale=r["stale"]) for r in self.passes]


class ClosedLoop:
    NO_TOKEN = 0xFFFFFFFF                              # an unused EOS slot or prompt-ring slot

    def loop_sizes(self) -> Tuple[int, int, int]:
        """The corner's (prompt ring, log ring, EOS slots) of the next turn: `ring_override` (tests), else the
        build's maxima (plan wafer.head.loop, gen/wafer.py --loop-ring); the corner takes them at run time."""
        from gen.lmhead import LOOP_EOS_MAX, LOOP_MAXP, LOOP_PROMPT_MAX
        lp = (self.head or {}).get("loop") or {}
        R, M = lp.get("prompt_max", LOOP_PROMPT_MAX), lp.get("maxp", LOOP_MAXP)
        if self.ring_override:
            R, M = min(R, self.ring_override[0]), min(M, self.ring_override[1])
        return R, M, lp.get("eos_max", LOOP_EOS_MAX)

    def loop_window(self) -> Optional[int]:
        """The next turn's window (prompt passes in flight at most, >= 1) of a region-pipelined program
        (csl/lmhead/corner.csl PIPE): `window_override` (tests, A/B runs), else the build's default; None for an
        unpipelined program (its wt has no window word and it runs one pass at a time)."""
        lp = (self.head or {}).get("loop") or {}
        if not lp.get("pipeline"):
            return None
        w = getattr(self, "window_override", None)
        return max(1, int(lp.get("window", 1) if w is None else w))

    def _write_wt(self, n_prompt: int, n_pass: int, prompt_ids: Sequence[int], eos_ids: Sequence[int], upto: int):
        """The corner's wt from word 0: [n_prompt, n_pass, turn, R, M, (W,) EOS ids, the prompt ring with ids
        0 .. upto - 1 (id k at k mod R; memcpy writes from a symbol's start, so the ring is rewritten whole: the
        slots the corner has yet to read keep their values; with W > 1 the corner reads up to W - 1 ids ahead of
        the passes made, which the refill rule below leaves alone: it rewrites only slots of ids < made)]."""
        R, _, E = self.loop_sizes()
        assert len(eos_ids) <= E, f"{len(eos_ids)} EOS ids > the corner's {E}"
        ring = np.full(min(R, upto), self.NO_TOKEN, np.uint32)
        for k in range(max(0, upto - R), upto):
            ring[k % R] = prompt_ids[k]
        M, W = self.loop_sizes()[1], self.loop_window()
        words = np.concatenate([np.asarray([n_prompt, n_pass, self.turn, R, M] + ([] if W is None else [W]) +
                                           list(eos_ids) + [self.NO_TOKEN] * (E - len(eos_ids)), np.uint32), ring])
        cx, cy = self.corner()
        self.h2d("wt", words[None, None], cx, cy, 1, 1, len(words))

    def _write_budget(self, n_prompt: int, n_pass: int):
        """wt's first 2 words only: the counts (a raised or lowered budget)."""
        cx, cy = self.corner()
        self.h2d("wt", np.asarray([n_prompt, n_pass], np.uint32)[None, None], cx, cy, 1, 1, 2)

    def loop_budget(self, n_prompt: int, n_pass: int, prompt_ids: Optional[Sequence[int]] = None,
                    eos_ids: Sequence[int] = ()):
        """The corner's wt: with prompt_ids (at most the prompt ring), a new turn: its counts, EOS ids and
        prompt; without, the 2 counts only (a raised budget; tests: one pass at a time)."""
        if prompt_ids is not None:
            assert len(prompt_ids) == n_prompt <= self.loop_sizes()[0], "a longer prompt is streamed (run_closed)"
            self.turn += 1
            self._write_wt(n_prompt, n_pass, prompt_ids, eos_ids, n_prompt)
        else:
            self._write_budget(n_prompt, n_pass)

    def loop_log(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Tokens and the corner's TSC of the turn's first n passes (n at most the log ring)."""
        M = self.loop_sizes()[1]
        assert n <= M, f"{n} passes > the corner's log ring of {M} (run_closed reads it as it goes)"
        cx, cy = self.corner()
        log = self.d2h("lrec", cx, cy, 1, 1, 1 + 2 * n)[0, 0][1:].reshape(n, 2)
        return log[:, 0].astype(np.int64), log[:, 1].astype(np.int64)

    def stream_closed(self, prompt_ids: Sequence[int], n_pass: int, eos_ids: Sequence[int] = (),
                      poll_s: float = 0.002, report_s: float = 10.0, stall_s: float = 120.0,
                      stop: Optional[Callable[[], bool]] = None, drain_s: float = 0.05
                      ) -> Iterator[Tuple[int, int, int]]:
        """One turn of up to n_pass passes (see the module docstring), as a generator of (q, token, TSC) for
        every pass in order, as the corner logs it (the log is read every poll_s; each read takes the passes
        logged since the last one, and the log ring holds the last M).
        stop: polled once the first generated token is logged (pass len(prompt) - 1); when it returns True
        the budget is lowered to the pass in flight + 1, and the turn ends once no pass has been logged for
        drain_s (the passes already started finish and are yielded).
        Logs its progress every report_s; raises with the corner's state if no pass is logged for stall_s.
        At the end (also on an exception) self.last_stream = dict(passes, host_s, launch_s, polls, refills,
        stop, window) with stop "eos" | "budget" | "stopped", and next_position has advanced by the passes run.
        A region-pipelined program (loop_window) runs the prompt passes up to W at a time; the refill rule
        (the ring rewritten up to made + R) only rewrites slots of ids below made, which the corner has read.
        The consumer must run the generator to its end: the wafer runs the budgeted passes either way.
        A later call is the next turn of the same conversation: the regions' state carries on, so its prompt
        starts with the last turn's last token (the EOS the wafer stopped at was not fed back)."""
        assert self.embed and (self.turn > 0 or not self.used), \
            "a closed-loop turn needs a gen/wafer.py --embed program not driven otherwise"
        assert self.kv_capacity is None or self.next_position + n_pass <= self.kv_capacity, \
            f"positions {self.next_position} + {n_pass} > the KV cache's {self.kv_capacity}"
        self.used = True
        R, M, _ = self.loop_sizes()
        n_prompt, eos = len(prompt_ids), {int(t) for t in eos_ids}
        cx, cy = self.corner()
        self.turn += 1
        written = min(n_prompt, R)
        budget = n_pass if written == n_prompt else written
        self.h2d("lrec", np.zeros((1, 1, 1), np.uint32), cx, cy, 1, 1, 1)    # the turn's pass count
        self._write_wt(n_prompt, budget, prompt_ids, eos_ids, written)
        t0 = time.monotonic()
        W = self.loop_window()
        self.log(f"turn {self.turn}: {n_prompt} prompt ids, up to {n_pass} passes, rings {R} / {M}"
                 f"{'' if W is None else f', window {W}'}; first f_run")
        self.rt.launch("f_run", nonblock=False)
        t_launch = time.monotonic() - t0
        self.log(f"turn {self.turn}: first f_run returned in {t_launch:.3f} s")
        polls, seen, tasks, reason, stopping = 0, 0, [], None, False
        t_report = t_seen = time.monotonic()
        try:
            while reason is None:
                log = self.d2h("lrec", cx, cy, 1, 1, 1 + 2 * M)[0, 0]
                polls += 1
                made = int(log[0])
                now = time.monotonic()
                if made != seen:
                    t_seen = now
                if now - t_report >= report_s:
                    self.log(f"turn {self.turn}: {made} / {n_pass} passes, {polls} reads, {len(tasks)} refills, "
                             f"budget {budget}, prompt written {written}")
                    t_report = now
                if now - t_seen >= stall_s:
                    head = self.d2h("wt", cx, cy, 1, 1, 5)[0, 0]
                    self.log(f"turn {self.turn}: stalled; where each part's last pass is: {self.stall_report()}")
                    raise RuntimeError(f"turn {self.turn}: no pass logged for {stall_s:.0f} s at {made} / {n_pass} "
                                       f"(corner wt head = {[int(v) for v in head]}, "
                                       f"budget {budget}, written {written}, refills {len(tasks)})")
                assert made - seen <= M, f"the corner's log ring ({M}) overran: passes {seen} .. {made}"
                for q in range(seen, made):
                    tok, ts = int(log[1 + 2 * (q % M)]), int(log[2 + 2 * (q % M)])
                    seen = q + 1
                    yield q, tok, ts
                    if q >= n_prompt - 1 and tok in eos:
                        reason = "eos"
                if reason is not None:
                    break
                if stopping:
                    if now - t_seen >= drain_s:
                        reason = "stopped"
                elif seen >= n_pass:
                    reason = "budget"
                elif stop is not None and seen >= n_prompt and stop():
                    stopping, budget = True, min(budget, made + 1)
                    self._write_budget(n_prompt, budget)
                    self.log(f"turn {self.turn}: stop at {made} passes, budget lowered to {budget}")
                    t_seen = time.monotonic()
                elif written < n_prompt and made + R - written >= max(1, R // 4):
                    written = min(n_prompt, made + R)
                    budget = n_pass if written == n_prompt else written
                    self._write_wt(n_prompt, budget, prompt_ids, eos_ids, written)
                    tasks.append(self.rt.launch("f_run", nonblock=True))
                if reason is None:
                    time.sleep(poll_s)
        finally:
            wall = time.monotonic() - t0
            for t in tasks:
                if t is not None:
                    self.rt.task_wait(t)
            self.next_position += seen
            self.last_stream = dict(passes=seen, host_s=wall, launch_s=t_launch, polls=polls, refills=len(tasks),
                                    stop=reason, window=W)

    def run_verify(self, prompt_ids: Sequence[int], p0: int, limit: int, drafts: Optional[Sequence[int]] = None,
                   mode: int = 0, eos_ids: Sequence[int] = (), poll_s: float = 0.002, stall_s: float = 120.0) -> dict:
        """One turn of MTP verify, step 1 (csl/lmhead/corner.csl VERIFY, docs/pipeline.md §7): the prompt (at most
        the prompt ring) at positions p0 .., then decode with VK drafts per pass from `drafts` (the draft ring: the
        token at position q at q mod len(drafts)) in draft mode `mode` (0 all right, 1 cycling, 2 all wrong),
        until `limit` tokens are emitted (the first included) or an EOS. One f_run; the host reads the log until
        the corner has stopped and every issued position's output is in. Returns dict(entries = [[input id, tag,
        output id, TSC] per output in order], emitted, issued, host_s) plus the host replay of the verdict
        (VerifyReplay): emitted_ids, passes (one record per verify pass) and last_verified.
        drafts None: a program whose drafts come from the MTP region (plan.json wafer.mtp; the corner's MTPT): no draft
        ring is fed (mode is unused)."""
        out = dict(entries=[])
        for _ in self.stream_verify(prompt_ids, p0, limit, drafts, mode, eos_ids, poll_s, stall_s, keep=out):
            pass
        return out

    def stream_verify(self, prompt_ids: Sequence[int], p0: int, limit: int, drafts: Optional[Sequence[int]] = None,
                      mode: int = 0, eos_ids: Sequence[int] = (), poll_s: float = 0.002, stall_s: float = 120.0,
                      keep: Optional[dict] = None) -> Iterator[Tuple[int, int, int]]:
        """run_verify as a generator of the emitted tokens, (position of the output, id, corner TSC) in order, as the
        log shows them (each entry is judged once the next one is in). At the end self.last_stream (and `keep`, if
        given) hold the run_verify record, and next_position is the position after the last verified one."""
        lp = (self.head or {}).get("loop") or {}
        assert lp.get("verify"), "a gen/wafer.py --verify program"
        R, M, E = self.loop_sizes()
        DR = int(lp["draft_max"])
        from gen.lmhead import LOOP_PROMPT_MAX
        PM = int(lp.get("prompt_max", LOOP_PROMPT_MAX))      # the corner's wt: the draft ring at WT_P + PM
        drafts = [] if drafts is None else list(drafts)      # None: the MTP drafts (no ring)
        assert len(drafts) <= DR and len(eos_ids) <= E
        self.turn += 1
        W = self.loop_window() or 1
        n_prompt = len(prompt_ids)
        dring = np.zeros(DR, np.uint32)
        dring[:len(drafts)] = drafts

        def write_wt(upto):
            """wt with the prompt ids < upto in the ring (id k at k mod R) and the budget raised to them: a prompt
            longer than the ring is streamed as in stream_closed (the corner has read every slot of an id < made)."""
            ring = np.full(PM, self.NO_TOKEN, np.uint32)     # the build's ring words (the draft ring follows them),
            for k_ in range(max(0, upto - R), upto):          # R of them in use this turn
                ring[k_ % R] = prompt_ids[k_]
            words = np.concatenate([np.asarray([n_prompt, upto, self.turn, R, M, W, p0, limit, mode, len(drafts)]
                                               + list(eos_ids) + [self.NO_TOKEN] * (E - len(eos_ids)), np.uint32),
                                    ring, dring])
            self.h2d("wt", words[None, None], cx, cy, 1, 1, len(words))

        cx, cy = self.corner()
        written = min(n_prompt, R)
        self.h2d("lrec", np.zeros((1, 1, 4), np.uint32), cx, cy, 1, 1, 4)
        write_wt(written)
        t0 = time.monotonic()
        self.log(f"verify turn {self.turn}: {len(prompt_ids)} prompt ids at {p0}, limit {limit}, draft mode {mode}, "
                 f"window {W}; one f_run")
        self.rt.launch("f_run", nonblock=False)
        entries, seen, tasks = [], 0, []
        replay = VerifyReplay(int(lp["verify"]), n_prompt, p0, limit, eos_ids)
        t_seen = time.monotonic()
        while True:
            log = self.d2h("lrec", cx, cy, 1, 1, 4 + 4 * M)[0, 0]
            made, issued, emitted, stopped = (int(v) for v in log[:4])
            assert made - seen <= M, f"the corner's log ring ({M}) overran: outputs {seen} .. {made}"
            for q in range(seen, made):
                entries.append([int(v) for v in log[4 + 4 * (q % M):8 + 4 * (q % M)]])
                for tok in replay.feed(entries[-1]):
                    yield tok
            now = time.monotonic()
            if made != seen:
                seen, t_seen = made, now
            if stopped and made == issued:
                break
            if written < n_prompt and made + R - written >= max(1, R // 4):   # refill: ids up to made + R
                written = min(n_prompt, made + R)
                write_wt(written)
                tasks.append(self.rt.launch("f_run", nonblock=True))       # resumes a send held by the budget
            if now - t_seen >= stall_s:
                self.log(f"verify turn {self.turn}: stalled; {self.stall_report()}")
                raise RuntimeError(f"verify turn {self.turn}: no output for {stall_s:.0f} s at {made} / {issued} "
                                   f"(emitted {emitted}, stopped {stopped})")
            time.sleep(poll_s)
        for t_ in tasks:
            if t_ is not None:
                self.rt.task_wait(t_)
        for tok in replay.finish():
            yield tok
        if replay.last_verified is not None:                 # rollbacks: the next turn goes on after the last
            self.next_position = replay.last_verified + 1     # verified position, not after every output
        rec = dict(entries=entries, emitted=emitted, issued=issued, refills=len(tasks), host_s=time.monotonic() - t0,
                   error=bool(stopped & 2), emitted_ids=[t[1] for t in replay.emitted], passes=replay.records(),
                   last_verified=replay.last_verified, window=W)
        self.last_stream = dict(rec, passes_run=made, stop="error" if stopped & 2 else "verified")
        if keep is not None:
            keep.update(rec)

    def run_closed(self, prompt_ids: Sequence[int], n_pass: int, eos_ids: Sequence[int] = (),
                   poll_s: float = 0.002, report_s: float = 10.0, stall_s: float = 120.0
                   ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """One turn of up to n_pass passes (stream_closed, collected): the tokens and TSCs of the passes run,
        and the host times (host_s, launch_s, polls, refills)."""
        toks, tsc = [], []
        for _, tok, ts in self.stream_closed(prompt_ids, n_pass, eos_ids, poll_s, report_s, stall_s):
            toks.append(tok)
            tsc.append(ts)
        t = self.last_stream
        return (np.asarray(toks, np.int64), np.asarray(tsc, np.int64),
                {k: t[k] for k in ("host_s", "launch_s", "polls", "refills")})

    def generate_closed(self, prompt_ids: Sequence[int], max_new: int, eos_ids: Sequence[int],
                        ignore_eos: bool = False) -> dict:
        """One conversation with the token loop on the wafer (run_closed): prefill then decode, up to
        len(prompt) + max_new - 1 passes; the wafer stops at the first generated EOS by itself (ignore_eos:
        it runs them all, for length tests; generated_ids still end at the first EOS, tokens_all has all)."""
        n_prompt = len(prompt_ids)
        toks, tsc, t = self.run_closed(prompt_ids, n_prompt + max_new - 1, () if ignore_eos else eos_ids)
        gen = []                                        # the last prompt position's token is the first generated
        for v in toks[n_prompt - 1:]:
            gen.append(int(v))
            if int(v) in set(eos_ids):
                break
        n_pass = len(toks)
        cyc = np.diff(tsc) % (1 << 32)                  # same PE: the corner's token times (32-bit TSC)
        return dict(prompt_ids=[int(v) for v in prompt_ids], generated_ids=gen,
                    eos_reached=bool(gen) and gen[-1] in set(eos_ids), passes=n_pass,
                    tokens_all=[int(v) for v in toks], **t,
                    host_ms_per_pass=1e3 * t["host_s"] / n_pass,
                    cycles_per_pass=dict(median=float(np.median(cyc)), min=int(cyc.min()), max=int(cyc.max()),
                                         prefill_median=float(np.median(cyc[:max(1, n_prompt - 1)])),
                                         decode_median=float(np.median(cyc[n_prompt - 1:])) if n_pass > n_prompt else None),
                    corner_tsc=[int(v) for v in tsc], cycles_by_position=cycles_by_position(tsc))
