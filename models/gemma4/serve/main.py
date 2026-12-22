#!/usr/bin/env python3
"""Gemma 4 26B-A4B on a CS-3 behind an OpenAI-compatible API (framework/serve/server.py).

    python models/gemma4/serve/main.py --model MODEL --q4 Q4 --data PACKED --wafer hw/gemma4 --artifact ARTIFACT --port 8000 --key-file KEY
    python models/gemma4/serve/main.py --model MODEL --stub TRANSCRIPTS     # no hardware: replays recorded replies, to try API and clients

--think: the model thinks first unless a request says reasoning_effort "none" or "low" (default: only for "high").
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from framework.serve.server import Service, Session, serve                       # noqa: E402
from framework.serve.session import ContextFull, TurnInfo                        # noqa: E402
from models.gemma4.config import G                                              # noqa: E402
from models.gemma4.serve.chat import Chat                                       # noqa: E402

CLOCK = 749e6
NAME = "gemma-4-26b-a4b-it"


class TailSession(Session):
    """A Session whose checkpoint lies before the prompt's last `tail(prompt)` tokens: without thinking Gemma's template ends a prompt with an empty thought and leaves it out when the answer has
    become history."""

    def __init__(self, engine, stops, clock_hz, tail):
        super().__init__(engine, stops, clock_hz)
        self.tail = tail

    def generate(self, prompt, max_new, on_tokens=None, cancelled=None) -> TurnInfo:
        room = self.e.max_positions - len(prompt)
        if room < 1: raise ContextFull(f"the prompt has {len(prompt)} tokens, the wafer holds {self.e.max_positions}")
        limit, k = min(max_new, room), self.tail(prompt)
        at = self._align(prompt)
        if at > len(prompt) - k: self.reset(); at = 0                  # (only a repeated prompt gets here)
        self.clean = False
        new, cycles = list(prompt[at:]), 0
        if len(new) > k: cycles += self.e.feed(new[:-k])
        self.e.checkpoint()
        self.mark, new = len(prompt) - k, new[-k:]
        toks, tsc, first = self.e.turn(new, limit, self.stops, on_tokens=on_tokens, cancelled=cancelled)
        self.resident, self.clean = list(prompt) + toks[:-1], True
        finish = "stop" if toks[-1] in self.stops else "cancelled" if len(toks) < limit else "length" if limit == max_new else "context"
        decode = int(np.sum(np.diff(tsc) & 0xFFFFFFFF)) if len(tsc) > 1 else 0
        return TurnInfo(len(prompt), at, len(toks), len(self.resident), (cycles + first) / self.hz, decode / self.hz, finish, toks, tuple(self.e.guesses))


class StubEngine:
    """Answers with a recorded reply at a plausible pace."""
    max_positions, has_checkpoint, guesses = 131508, True, (0, 0)

    def __init__(self, replies): self.replies, self.n = replies, 0
    def new_conversation(self): pass
    def checkpoint(self): pass
    def restore(self): pass
    def feed(self, ids): return 40_000 * len(ids)

    def turn(self, ids, max_new, stops, on_tokens=None, cancelled=None):
        toks = self.replies[self.n % len(self.replies)][:max_new]
        self.n += 1
        for i in range(0, len(toks), 20):
            time.sleep(0.015)
            if cancelled and cancelled(): toks = toks[:i + 1]; break
            if on_tokens: on_tokens(toks[i:i + 20])
        return toks, np.arange(len(toks), dtype=np.int64) * 550_000, 600_000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True); p.add_argument("--q4"); p.add_argument("--data"); p.add_argument("--wafer"); p.add_argument("--artifact")
    p.add_argument("--stub", help="directory of transcripts to replay instead of using a CS-3"); p.add_argument("--think", action="store_true")
    p.add_argument("--guesses", type=int, default=13, help="tokens fed ahead at most"); p.add_argument("--port", type=int, default=8000); p.add_argument("--key-file")
    p.add_argument("--idle-release", type=float, default=1800, help="release the CS-3 after this many seconds without use (0: never)")
    p.add_argument("--max-hold", type=float, default=0, help="release it this many seconds after it was ready (0: no limit)")
    p.add_argument("--record", help="append every request's token ids to this file (tests/gate.py reads it)")
    a = p.parse_args()
    if not a.stub and not (a.wafer and a.artifact and a.q4 and a.data): p.error("--wafer, --artifact, --q4 and --data, or --stub")
    chat = Chat(a.model, a.think)

    def open_session(note):
        if a.stub:
            files = sorted(f for f in Path(a.stub).glob("*.json") if f.name[0] != ".")
            return TailSession(StubEngine([json.loads(f.read_text())["generated"] for f in files]), G.eos, CLOCK, chat.tail), lambda: None
        from models.gemma4.host.engine import Engine, open_wafer
        w = open_wafer(a.artifact, a.wafer, a.data, a.model, a.q4, note=note)
        return TailSession(Engine(w, a.guesses), G.eos, CLOCK, chat.tail), w.dev.stop
    key = Path(a.key_file).read_text().strip() if a.key_file else None
    sys.exit(serve(Service(chat, NAME, record=a.record), open_session, port=a.port, key=key, idle_release=a.idle_release, max_hold=a.max_hold))


if __name__ == "__main__":
    main()
