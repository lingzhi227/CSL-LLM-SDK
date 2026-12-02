"""A host model of the closed loop's corner (csl/lmhead/corner.csl LOOP) with a stand-in for the rest of
the wafer, for the stub session (host/session.StubSession) and the session tests.

It keeps the corner's two symbols as the corner does, so host/closed_loop.ClosedLoop drives it unchanged:
  wt   = [n_prompt, n_pass, turn id, R, M, (W,) EOS ids, prompt ring]   (host writes; read at send time)
  lrec = [passes of the turn, [token, TSC] of pass p at 1 + 2 (p mod M)]
The corner's rules:
  * an f_run that finds a new turn id in wt starts that turn: R and M (and W) are latched (0 or above the
    build's maxima: the maxima), the pass counts and the log restart at 0, and the first input leaves;
  * a pass's input leaves when the previous pass's token is known, only while the passes started stay below
    the budget n_pass (read at that moment): the prompt's next id (ring slot k mod R) while the prompt lasts,
    else the previous pass's token. A send held back by the budget leaves at the next f_run;
  * region pipelining (window W, a program built with gen/wafer.py --pipeline, docs/pipeline.md): a prompt id
    leaves while fewer than W passes are in flight; the first input after the prompt waits for the last
    prompt pass's token, as every decode input does;
  * a generated token (pass >= n_prompt - 1) that is one of the EOS ids stops the turn.
The wafer's part: a pass takes the rc1 wafer's time at its position (`pass_cycles`, measured on CS-3,
hwafer4l-rc1-long-hw-001) from its send to its token; with pipelining the passes also come at least one
region pass apart (`stage_cycles`: the 4 regions take one position each, so the busiest region paces them).
Cycles become host seconds at clock_hz, scaled by `speed` (0: no waiting), or 1 / rate_tok_s per full pass.
A pass's token is `next_token(inputs, q, n_prompt)`: the conversation's inputs up to this pass's (its last),
the pass's index in its turn and the turn's prompt length. Time runs on the host's monotonic clock, advanced
lazily at every access; the corner's TSC is the model's cycle clock. `inputs` is the model's KV cache: one
input per position.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Callable, List, Optional, Sequence

import numpy as np

from host.closed_loop import ClosedLoop

S1_CYCLES = 1_415_003          # rc1: a wafer pass at s = 1 (positions < 136), the corner's TSC, pass to pass
SLOT_CYCLES = 8_656            # + per slot of a KV page (4 regions x 4 attention blocks x 541 cycles)
STAGE_SHARE = 0.25             # region pipelining: the busiest region's share of a pass (4 equal regions;
                               # the CS-3 measurement is in docs/pipeline.md)


def pass_cycles(position: int) -> int:
    """The rc1 wafer's cycles for the pass at `position` (within 0.6 % per 1,024 positions on CS-3)."""
    return S1_CYCLES + SLOT_CYCLES * (math.ceil((position + 1) / 136) - 1)


def stage_cycles(position: int) -> int:
    """Region pipelining: the least gap between two pipelined passes' tokens at `position` (one region pass)."""
    return int(pass_cycles(position) * STAGE_SHARE)


class CornerModel(ClosedLoop):
    def __init__(self, next_token: Callable[[List[int], int, int], int], capacity: int = 18_496,
                 rings: Sequence[int] = (2048, 2048), eos_max: int = 4, speed: float = 1.0,
                 rate_tok_s: Optional[float] = None, clock_hz: float = 749e6, window: Optional[int] = None,
                 log=None):
        """window: None models an unpipelined program; an int models a --pipeline program whose default
        window it is (loop_window; window_override as on the wafer)."""
        R, M = rings
        self.next_token, self.speed, self.rate, self.clock_hz = next_token, speed, rate_tok_s, clock_hz
        loop = dict(prompt_max=R, maxp=M, eos_max=eos_max)
        if window is not None:
            loop.update(pipeline=True, window=int(window))
        self.head = dict(loop=loop)                      # what loop_sizes / loop_window read
        self.embed = dict(kind="model")
        self.kv_capacity, self.next_position, self.turn, self.used = capacity, 0, 0, False
        self.ring_override, self.window_override = None, None
        self.log = log or (lambda m: None)
        self.rt = self                                # launch / task_wait
        self.wt = np.zeros(self._wt_head() + eos_max + R, np.uint32)
        self.lrec = np.zeros(1 + 2 * M, np.uint32)
        self.reset_conversation()

    def reset_conversation(self):
        """An empty conversation: no inputs (KV), no turn in flight."""
        self.inputs: List[int] = []
        self.cur_turn = None          # the latched turn id
        self.started = self.made = 0
        self.stopped, self.held = False, False
        self.flight: deque = deque()  # passes in flight, in order: (host done time, done cycle, position)
        self.last_token: Optional[int] = None
        self.cyc = 0                  # the model's cycle clock at the last token (the corner's TSC: mod 2^32)
        self.next_position = 0

    # ---------------------------------------------------------------- the device interface
    def corner(self):
        return 0, 0

    def h2d(self, sym, data, x0, y0, w, h, n, bits=32):
        self._advance()
        arr = {"wt": self.wt, "lrec": self.lrec}[sym]
        words = np.asarray(data, np.uint32).reshape(-1)[:n]
        arr[:words.size] = words                  # memcpy writes from the symbol's start

    def d2h(self, sym, x0, y0, w, h, n, bits=32):
        self._advance()
        arr = {"wt": self.wt, "lrec": self.lrec}.get(sym)
        out = np.zeros(n, np.uint32) if arr is None else arr[:n].copy()
        return out.reshape(1, 1, n)

    def launch(self, name, nonblock=False):
        assert name == "f_run", name
        now = time.monotonic()
        self._advance(now)
        if int(self.wt[2]) != self.cur_turn:
            self._start_turn(now)
        elif self.held:
            self.held = False
            self._send(now, self._send_cycle())
        return None

    def task_wait(self, task):
        pass

    def stall_report(self) -> dict:
        return dict(model=dict(turn=self.cur_turn, started=self.started, made=self.made, held=self.held,
                               stopped=self.stopped, budget=int(self.wt[1]), in_flight=len(self.flight)))

    # ---------------------------------------------------------------- the corner
    def _wt_head(self) -> int:
        return 5 + int(bool(self.head["loop"].get("pipeline")))

    def _start_turn(self, now: float):
        E, H = self._eos_max(), self._wt_head()
        Rmax, Mmax = len(self.wt) - H - E, (len(self.lrec) - 1) // 2
        R, M = int(self.wt[3]), int(self.wt[4])
        self.R = Rmax if R == 0 or R > Rmax else R
        self.M = Mmax if M == 0 or M > Mmax else M
        self.W = max(1, int(self.wt[5])) if H == 6 else 1
        self.cur_turn = int(self.wt[2])
        self.n_prompt = int(self.wt[0])
        self.eos = {int(v) for v in self.wt[H:H + E] if int(v) != self.NO_TOKEN}
        self.started = self.made = 0
        self.stopped = self.held = False
        self.lrec[0] = 0
        self._send(now, self.cyc)

    def _eos_max(self) -> int:
        return self.head["loop"]["eos_max"]

    def _sec(self, cyc: int) -> float:
        return cyc / S1_CYCLES / self.rate if self.rate else cyc / self.clock_hz * self.speed

    def _send_cycle(self) -> int:
        return self.cyc                           # a send from an f_run: the model's clock is at the last token

    def _send(self, now: float, cyc: int):
        """Inputs leave while the rules allow (the budget: else held for the next f_run): now / cyc are the
        host time and the model cycle of the event that lets them go."""
        while not self.stopped:
            q = self.started
            if q >= int(self.wt[1]):
                self.held = True
                return
            if (q - self.made) >= (self.W if q < self.n_prompt else 1):
                return                                # the window is full, or the last pass's token is due
            x = int(self.wt[self._wt_head() + self._eos_max() + q % self.R]) if q < self.n_prompt else self.last_token
            assert x is not None and x != self.NO_TOKEN, f"pass {q}: the prompt ring slot was not written"
            self.inputs.append(x)
            self.started += 1
            position = len(self.inputs) - 1
            done = cyc + pass_cycles(position)        # the pass's latency through the regions and the head
            if self.flight:                           # pipelined: at least one region pass after the last
                done = max(done, self.flight[-1][1] + stage_cycles(position))
            self.flight.append((now + self._sec(done - cyc), done, position))

    def _advance(self, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        while self.flight and self.flight[0][0] <= now:
            end, done, position = self.flight.popleft()
            q = self.made
            ins = self.inputs if len(self.inputs) == position + 1 else self.inputs[:position + 1]
            tok = int(self.next_token(ins, q, self.n_prompt))
            self.cyc = done
            self.lrec[1 + 2 * (q % self.M)], self.lrec[2 + 2 * (q % self.M)] = tok, done % (1 << 32)
            self.made += 1
            self.lrec[0] = self.made
            self.last_token = tok
            if q >= self.n_prompt - 1 and tok in self.eos:
                self.stopped = True
            else:
                self._send(end, done)
