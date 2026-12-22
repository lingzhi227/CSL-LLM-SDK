"""framework/serve/session.py with two additions:
    a prompt can be cancelled while it is read. The framework's `feed` reads to the end, half a minute for a full context, also if the client has left. What was read stays resident, and so does the
    checkpoint before it.
    a turn whose tokens the host lost (the engine raises TurnLost) is repeated from the checkpoint before the answer. Decoding is greedy: the same tokens come again, those that were handed on already are left out.
The engine's feed is different: feed(ids, cancelled) -> (how many of them were read, cycles).
"""
from framework.serve import session as base
from framework.serve.session import ContextFull, TurnInfo, common

__all__ = ["ContextFull", "Session", "TurnInfo", "TurnLost", "common"]


TRIES = 4


class TurnLost(Exception):
    """The engine has lost some of a turn's tokens and has ended the turn"""


class Session(base.Session):
    lost = 0                                               # turns repeated so far

    def _turn(self, new, limit, on_tokens, cancelled):
        told = []

        def hand_on(ids):
            nonlocal at
            known, at = told[at:at + len(ids)], at + len(ids)
            if known != list(ids[:len(known)]): raise RuntimeError("a repeated turn gave other tokens")
            told.extend(ids[len(known):])
            if on_tokens and len(ids) > len(known): on_tokens(list(ids[len(known):]))

        for k in range(TRIES):
            at = 0
            try: return self.e.turn(new, limit, self.stops, on_tokens=hand_on, cancelled=cancelled)
            except TurnLost:
                if k == TRIES - 1: raise
                self.lost += 1
                self.e.restore()

    def generate(self, prompt, max_new, on_tokens=None, cancelled=None):
        room = self.e.max_positions - len(prompt)
        if room < 1: raise ContextFull(f"the prompt has {len(prompt)} tokens, the wafer holds {self.e.max_positions}")
        limit = min(max_new, room)
        at = self._align(prompt)
        self.clean = False                                 # an exception below leaves the wafer in an unknown state
        new, cycles = list(prompt[at:]), 0
        if len(new) > 1:
            n, cycles = self.e.feed(new[:-1], cancelled)
            if n < len(new) - 1:
                self.resident, self.clean = list(prompt[:at + n]), True
                return TurnInfo(len(prompt), at, 0, at + n, cycles / self.hz, 0.0, "cancelled", [])
        if self.mark != len(prompt) - 1:
            self.e.checkpoint()
            self.mark = len(prompt) - 1
        toks, tsc, first = self._turn(new[-1:], limit, on_tokens, cancelled)
        self.resident, self.clean = list(prompt) + toks[:-1], True
        finish = "stop" if toks[-1] in self.stops else "cancelled" if len(toks) < limit else "length" if limit == max_new else "context"
        decode = sum((int(b) - int(a)) & 0xFFFFFFFF for a, b in zip(tsc, tsc[1:]))
        return TurnInfo(len(prompt), at, len(toks), len(self.resident), (cycles + first) / self.hz, decode / self.hz, finish, toks, tuple(self.e.guesses))
