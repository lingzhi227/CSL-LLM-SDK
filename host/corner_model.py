"""A host model of the closed loop's corner (csl/lmhead/corner.csl LOOP) with a stand-in for the rest of
the wafer, for the stub session (host/session.StubSession) and the session tests.

It keeps the corner's two symbols as the corner does, so host/closed_loop.ClosedLoop drives it unchanged:
  wt   = [n_prompt, n_pass, turn id, R, M, EOS ids, prompt ring]   (host writes; read at send time)
  lrec = [passes of the turn, [token, TSC] of pass p at 1 + 2 (p mod M)]
The corner's rules:
  * an f_run that finds a new turn id in wt starts that turn: R and M are latched (0 or above the build's
    maxima: the maxima), the pass counts and the log restart at 0, and the first input leaves;
  * a pass's input leaves when the previous pass's token is known, only while the passes started stay below
    the budget n_pass (read at that moment): the prompt's next id (ring slot k mod R) while the prompt lasts,
    else the previous pass's token. A send held back by the budget leaves at the next f_run;
  * a generated token (pass >= n_prompt - 1) that is one of the EOS ids stops the turn.
The wafer's part: a pass takes the rc1 wafer's time at its position (`pass_cycles`, measured on CS-3,
hwafer4l-rc1-long-hw-001) at clock_hz, scaled by `speed` (0: no waiting), or 1 / rate_tok_s; its token is
`next_token(inputs, q, n_prompt)`: the conversation's inputs so far (this pass's last), the pass's index in
its turn and the turn's prompt length. Time runs on the host's monotonic clock, advanced lazily at every
access. `inputs` is the model's KV cache: one input per position.
"""
from __future__ import annotations

import math
import time
from typing import Callable, List, Optional, Sequence

import numpy as np

from host.closed_loop import ClosedLoop

S1_CYCLES = 1_415_003          # rc1: a wafer pass at s = 1 (positions < 136), the corner's TSC, pass to pass
SLOT_CYCLES = 8_656            # + per slot of a KV page (4 regions x 4 attention blocks x 541 cycles)


def pass_cycles(position: int) -> int:
    """The rc1 wafer's cycles for the pass at `position` (within 0.6 % per 1,024 positions on CS-3)."""
    return S1_CYCLES + SLOT_CYCLES * (math.ceil((position + 1) / 136) - 1)


class CornerModel(ClosedLoop):
    def __init__(self, next_token: Callable[[List[int], int, int], int], capacity: int = 18_496,
                 rings: Sequence[int] = (2048, 2048), eos_max: int = 4, speed: float = 1.0,
                 rate_tok_s: Optional[float] = None, clock_hz: float = 749e6, log=None):
        R, M = rings
        self.next_token, self.speed, self.rate, self.clock_hz = next_token, speed, rate_tok_s, clock_hz
        self.head = dict(loop=dict(prompt_max=R, maxp=M, eos_max=eos_max))   # what loop_sizes reads
        self.embed = dict(kind="model")
        self.kv_capacity, self.next_position, self.turn, self.used = capacity, 0, 0, False
        self.ring_override = None
        self.log = log or (lambda m: None)
        self.rt = self                                # launch / task_wait
        self.wt = np.zeros(5 + eos_max + R, np.uint32)
        self.lrec = np.zeros(1 + 2 * M, np.uint32)
        self.reset_conversation()

    def reset_conversation(self):
        """An empty conversation: no inputs (KV), no turn in flight."""
        self.inputs: List[int] = []
        self.cur_turn = None          # the latched turn id
        self.started = self.made = 0
        self.stopped, self.held = False, False
        self.busy_until: Optional[float] = None   # the pass in flight ends then (host monotonic seconds)
        self.last_token: Optional[int] = None
        self.tsc = 0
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
        elif self.held and self.busy_until is None:
            self.held = False
            self._send(now)
        return None

    def task_wait(self, task):
        pass

    def stall_report(self) -> dict:
        return dict(model=dict(turn=self.cur_turn, started=self.started, made=self.made, held=self.held,
                               stopped=self.stopped, budget=int(self.wt[1])))

    # ---------------------------------------------------------------- the corner
    def _start_turn(self, now: float):
        Rmax, Mmax = len(self.wt) - 5 - self._eos_max(), (len(self.lrec) - 1) // 2
        R, M = int(self.wt[3]), int(self.wt[4])
        self.R = Rmax if R == 0 or R > Rmax else R
        self.M = Mmax if M == 0 or M > Mmax else M
        self.cur_turn = int(self.wt[2])
        self.n_prompt = int(self.wt[0])
        self.eos = {int(v) for v in self.wt[5:5 + self._eos_max()] if int(v) != self.NO_TOKEN}
        self.started = self.made = 0
        self.stopped = self.held = False
        self.lrec[0] = 0
        self._send(now)

    def _eos_max(self) -> int:
        return self.head["loop"]["eos_max"]

    def _send(self, now: float):
        """The next pass's input leaves, if the budget allows (else it is held for the next f_run)."""
        if self.stopped:
            return
        if self.started >= int(self.wt[1]):
            self.held = True
            return
        q = self.started
        x = int(self.wt[5 + self._eos_max() + q % self.R]) if q < self.n_prompt else self.last_token
        assert x is not None and x != self.NO_TOKEN, f"pass {q}: the prompt ring slot was not written"
        self.inputs.append(x)
        self.started += 1
        position = len(self.inputs) - 1
        cyc = pass_cycles(position)
        dt = 1.0 / self.rate if self.rate else cyc / self.clock_hz * self.speed
        self.busy_until = now + dt
        self._cyc = cyc

    def _advance(self, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        while self.busy_until is not None and self.busy_until <= now:
            end = self.busy_until
            self.busy_until = None
            q = self.made
            tok = int(self.next_token(self.inputs, q, self.n_prompt))
            self.tsc = (self.tsc + self._cyc) % (1 << 32)
            self.lrec[1 + 2 * (q % self.M)], self.lrec[2 + 2 * (q % self.M)] = tok, self.tsc
            self.made += 1
            self.lrec[0] = self.made
            self.last_token = tok
            if q >= self.n_prompt - 1 and tok in self.eos:
                self.stopped = True
            else:
                self._send(end)
