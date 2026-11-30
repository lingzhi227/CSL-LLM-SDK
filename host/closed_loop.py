"""The closed token loop's host protocol (csl/lmhead/corner.csl LOOP, docs/lmhead.md §7 item 5).

The corner holds two symbols:
  wt   = [n_prompt, n_pass, turn id, R, M, EOS ids (EOS_MAX; unused: NO_TOKEN), prompt ring (id k at k mod R)]
  lrec = [passes of the turn, then [token, TSC] of pass p at 1 + 2 (p mod M)]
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
from typing import Callable, Iterator, Optional, Sequence, Tuple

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

    def _write_wt(self, n_prompt: int, n_pass: int, prompt_ids: Sequence[int], eos_ids: Sequence[int], upto: int):
        """The corner's wt from word 0: [n_prompt, n_pass, turn, EOS ids, the prompt ring with ids 0 .. upto - 1
        (id k at k mod R; memcpy writes from a symbol's start, so the ring is rewritten whole: the slots the
        corner has yet to read keep their values)]."""
        R, _, E = self.loop_sizes()
        assert len(eos_ids) <= E, f"{len(eos_ids)} EOS ids > the corner's {E}"
        ring = np.full(min(R, upto), self.NO_TOKEN, np.uint32)
        for k in range(max(0, upto - R), upto):
            ring[k % R] = prompt_ids[k]
        M = self.loop_sizes()[1]
        words = np.concatenate([np.asarray([n_prompt, n_pass, self.turn, R, M] + list(eos_ids) +
                                           [self.NO_TOKEN] * (E - len(eos_ids)), np.uint32), ring])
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
        stop) with stop "eos" | "budget" | "stopped", and next_position has advanced by the passes run.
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
        self.log(f"turn {self.turn}: {n_prompt} prompt ids, up to {n_pass} passes, rings {R} / {M}; first f_run")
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
                                    stop=reason)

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
