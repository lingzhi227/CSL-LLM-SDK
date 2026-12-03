"""One conversation resident on the wafer, and what a request has to feed (model independent).

The wafer holds the tokens fed so far (`resident`). A request is a complete prompt, as ids. What it shares with the resident tokens need
not be fed again:
    the prompt continues the resident tokens       feed the rest
    it parts from them after a checkpoint          go back to the checkpoint, feed the rest
    otherwise                                      start at position 0
A checkpoint is a position the engine can return to exactly. The engine takes one before the prompt's last token, because chat formats
drop the model's reasoning from the history: the next request then equals this prompt, the final answer and the new message.

Engine interface:
    max_positions
    new_conversation()                      position 0
    feed(ids)                               read ids, no answer
    checkpoint() / restore()                optional (has_checkpoint): remember the position / go back to it
    turn(ids, max_new, stops, on_tokens=, cancelled=)   read ids, generate greedily; (tokens, tsc, cycles to the first token). The last token
                                            generated is not fed. cancelled() true: end the turn at the next token.
"""
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np


class ContextFull(Exception):
    pass


@dataclass
class TurnInfo:
    prompt: int                                        # tokens of the whole prompt
    cached: int                                        # of them resident already
    generated: int
    positions: int                                     # resident after the turn
    prefill_s: float                                   # wafer clock: start of the prompt's first part to the first token
    decode_s: float                                    # first to last token
    finish: str                                        # "stop", "length", "context", "cancelled"
    tokens: List[int]
    guesses: tuple = (0, 0)                            # fed, right

    @property
    def decode_tok_s(self):
        return (self.generated - 1) / self.decode_s if self.decode_s else None


def common(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    x = np.asarray(a[:n]) != np.asarray(b[:n])
    return int(x.argmax()) if x.any() else n


class Session:
    def __init__(self, engine, stops, clock_hz: float):
        self.e, self.stops, self.hz = engine, tuple(stops), clock_hz
        self.resident: List[int] = []
        self.mark: Optional[int] = None                # position of the checkpoint
        self.clean = True                              # the wafer is in the state `resident` says

    def reset(self):
        self.e.new_conversation()
        self.resident, self.mark, self.clean = [], None, True

    def _align(self, prompt) -> int:
        """Bring the wafer to a position whose tokens the prompt starts with; returns it. At least one prompt token is left to feed."""
        n = min(common(self.resident, prompt), len(prompt) - 1) if self.clean else 0
        if n == len(self.resident) and self.clean:
            return n
        if self.clean and self.mark is not None and n >= self.mark:
            self.e.restore()
            del self.resident[self.mark:]
            return self.mark
        self.reset()
        return 0

    def generate(self, prompt: Sequence[int], max_new: int, on_tokens: Optional[Callable] = None, cancelled: Optional[Callable] = None) -> TurnInfo:
        room = self.e.max_positions - len(prompt)
        if room < 1:
            raise ContextFull(f"the prompt has {len(prompt)} tokens, the wafer holds {self.e.max_positions}")
        limit = min(max_new, room)
        at = self._align(prompt)
        self.clean = False                             # an exception below leaves the wafer in an unknown state
        new, cycles = list(prompt[at:]), 0
        if getattr(self.e, "has_checkpoint", False) and len(new) > 1:
            cycles += self.e.feed(new[:-1])
            self.e.checkpoint()
            self.mark, new = len(prompt) - 1, new[-1:]
        toks, tsc, first = self.e.turn(new, limit, self.stops, on_tokens=on_tokens, cancelled=cancelled)
        self.resident = list(prompt) + toks[:-1]
        self.clean = True
        finish = "stop" if toks[-1] in self.stops else "cancelled" if len(toks) < limit else "length" if limit == max_new else "context"
        decode = int((tsc[-1] - tsc[0]) & 0xFFFFFFFF) if len(tsc) < 3 else int(np.sum(np.diff(tsc) & 0xFFFFFFFF))
        return TurnInfo(len(prompt), at, len(toks), len(self.resident), (cycles + first) / self.hz, decode / self.hz, finish, toks,
                        tuple(getattr(self.e, "guesses", (0, 0))))
