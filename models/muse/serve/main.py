#!/usr/bin/env python3
"""Muse Glimmer 30B (text) on a CS-3 behind an OpenAI-compatible API (framework/serve/server.py with models/muse/serve/server.py).

    python models/muse/serve/main.py --model MODEL --wafer hw/muse --data PACKED --artifact ARTIFACT --port 8000 --key-file KEY
    python models/muse/serve/main.py --model MODEL --wafer hw/muse --fake            # no hardware: serve/fake.py answers, to try API and clients

MODEL: tokenizer.json, tokenizer_config.json, chat_template.jinja and generation_config.json of the checkpoint. PACKED: the weights in the wafer's layout (tools/pack_wafer.py).
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.serve.server import Service, serve                                          # noqa: E402
from models.muse.serve.session import Session, TurnLost                                      # noqa: E402
from models.muse.serve.chat import Chat                                              # noqa: E402

CLOCK = 749e6
NAME = "muse-glimmer-30b"
STALL = 120.0                                                                       # seconds without a new result: an error, the CS-3 is released


class Wafer:
    """host/engine.Engine as models/muse/serve/session.py wants it"""

    def __init__(self, engine, max_positions, draft=None):
        from models.muse.gen.front import PMAX
        self.draft = draft
        self.e, self.max_positions, self.part, self.guesses = engine, max_positions, PMAX, (0, 0)

    def new_conversation(self): self.e.init(1)
    def checkpoint(self): self.e.init(2)
    def restore(self): self.e.init(3)

    def feed(self, ids, cancelled=None):
        """Read ids without an answer, part by part, until cancelled() is true: (ids read, cycles). A part is a turn of one token, which is not fed."""
        n = cycles = 0
        while n < len(ids) and not (cancelled and cancelled()):
            part = ids[n:n + self.part]
            _, _, ts, c = self.e.turn(part, 1, guesses=0, poll=0.002, timeout=STALL, draft=self.draft)
            n += len(part)
            cycles += (int(ts[0]) - int(c[3])) & 0xFFFFFFFF
        return n, cycles

    def turn(self, ids, max_new, stops, on_tokens=None, cancelled=None):
        from models.muse.host.engine import Overrun
        try: toks, _, ts, c = self.e.turn(ids, max_new, stop=stops, poll=0.005, timeout=STALL, on_tokens=on_tokens, cancelled=cancelled, draft=self.draft)
        except Overrun as x:                                                         # (the machine is busy; loading the model again would cost half an hour)
            ctl, t = self.e.get("ctl", 6), time.monotonic()
            ctl[1] = 1
            self.e.put("ctl", ctl)
            while not self.e.get("cnt", 8)[2]:
                if time.monotonic() - t > STALL: raise RuntimeError("the turn does not end") from x
                time.sleep(0.005)
            raise TurnLost(f"the host was too slow ({x})") from x
        self.guesses = int(c[4]), int(c[5])
        if c[7]: raise RuntimeError(f"{c[7]} results came back with a wrong position")
        return toks, ts, (int(ts[0]) - int(c[3])) & 0xFFFFFFFF


def draft_of(text):
    """BLOCK:CONTEXT"""
    b, c = (int(v) for v in text.split(":"))
    if b and (b < 2 or c < 1): raise ValueError(text)
    return b, c


def drafter_of(plan):
    """(tokens of a block, positions of the context) of the program's drafter; None: it has none"""
    if not plan.draft: return None
    d = plan.drafter.plan
    return d.s.PM, d.s.A * d.slots


def opener(a, chat):
    def go(note):
        from models.muse.gen.wafer import plan_from_json
        from models.muse.host.engine import Engine
        plan = plan_from_json(json.loads((Path(a.wafer) / "plan.json").read_text()))
        draft = a.draft or drafter_of(plan)
        if a.fake:
            from models.muse.serve.fake import FakeDevice, Rule
            dev = FakeDevice(plan, Rule(chat), CLOCK, a.fake)
            e = Engine(dev, plan)
            e.init(0)
            return Session(Wafer(e, chat.max_positions, draft), chat.stops, CLOCK), dev.stop
        from models.muse.host.device import Device
        from models.muse.host.loader import Packed
        packed = Packed(a.data)                                                      # (no data: an error before a CS-3 is taken)
        note("waiting for a CS-3 and loading the program")
        dev = Device(a.artifact, "hw")
        try:
            e = Engine(dev, plan)
            e.load(packed, note)
        except BaseException:
            dev.stop()
            raise
        return Session(Wafer(e, chat.max_positions, draft), chat.stops, CLOCK), dev.stop
    return go


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="directory with the checkpoint's tokenizer and chat template")
    p.add_argument("--wafer", required=True, help="directory with the program's plan.json")
    p.add_argument("--data", help="directory of the packed weights")
    p.add_argument("--artifact", help="the compiled program")
    p.add_argument("--fake", type=float, nargs="?", const=1.0, help="no CS-3, invented answers; a number: so many times faster than the wafer")
    p.add_argument("--draft", type=draft_of, metavar="BLOCK:CONTEXT", help="the drafter: tokens of a block, positions of its context (docs/drafter.md). Default: what the program has; 0:0 leaves it aside (guesses from a lookup in the conversation alone)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--key-file")
    p.add_argument("--default-max", type=int, default=16384, help="tokens of a reply, reasoning included, if the request does not say")
    p.add_argument("--idle-release", type=float, default=1800, help="release the CS-3 after this many seconds without use (0: never)")
    p.add_argument("--max-hold", type=float, default=0, help="release it this many seconds after it was ready (0: no limit)")
    p.add_argument("--record", help="append every request's token ids to this file (for tests/gate.py)")
    a = p.parse_args()
    if not a.fake and not (a.data and a.artifact): p.error("--data and --artifact, or --fake")
    if a.draft and not json.loads((Path(a.wafer) / "plan.json").read_text()).get("draft"): p.error(f"--draft: the program of {a.wafer} has no drafter")
    key, chat = Path(a.key_file).read_text().strip() if a.key_file else None, Chat(a.model)
    # The thread that fetches the tokens has to look at the log every 0.3 s or so. Beside a thread that reads a long prompt into ids it paused up to 0.6 s on a busy node, 0.1 s with a shorter switch interval;
    # and a garbage collection that visits the tokenizer's million objects stops every thread for up to 0.4 s.
    sys.setswitchinterval(0.0005)
    gc.collect(); gc.freeze()
    sys.exit(serve(Service(chat, NAME, a.default_max, a.record), opener(a, chat), port=a.port, key=key, idle_release=a.idle_release, max_hold=a.max_hold))


if __name__ == "__main__": main()
