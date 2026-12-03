#!/usr/bin/env python3
"""GPT-OSS-20B on a CS-3 behind an OpenAI-compatible API (framework/serve/server.py).

    python models/gptoss20b/serve/main.py --model MODEL --wafer hw/gptoss20b --artifact ARTIFACT --port 8000 --key-file KEY
    python models/gptoss20b/serve/main.py --model MODEL --stub TRANSCRIPTS     # no hardware: replays recorded replies, to try API and clients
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
from models.gptoss20b.config import GPTOSS20B as C                              # noqa: E402
from models.gptoss20b.serve.harmony import Harmony, Reply                       # noqa: E402

CLOCK = 749e6
NAME = "gpt-oss-20b"


class Chat(Harmony):
    def reply(self):
        return Reply(self)


class StubEngine:
    """Answers with a recorded reply at a plausible pace."""
    max_positions = 131072
    has_checkpoint = True

    def __init__(self, replies):
        self.replies, self.n = replies, 0

    def new_conversation(self): pass
    def checkpoint(self): pass
    def restore(self): pass
    def feed(self, ids): return 90_000 * len(ids)

    def turn(self, ids, max_new, stops, on_tokens=None, cancelled=None):
        toks = self.replies[self.n % len(self.replies)][:max_new]
        self.n += 1
        for i in range(0, len(toks), 20):
            time.sleep(0.01)
            if cancelled and cancelled():
                toks = toks[:i + 1]
                break
            if on_tokens:
                on_tokens(toks[i:i + 20])
        return toks, np.arange(len(toks), dtype=np.int64) * 375_000, 400_000


def open_wafer(a):
    def go(note):
        from models.gptoss20b.gen.wafer import plan_from_json
        from models.gptoss20b.host.device import Device, Engine
        from models.gptoss20b.ref.checkpoint import Checkpoint
        from models.gptoss20b.tests.make_inputs import load_blocks
        wafer = plan_from_json(json.loads((Path(a.wafer) / "plan.json").read_text()))
        ck, args = Checkpoint(a.model), wafer.args
        first = [sum(b.count("m") for b in args["blocks"][:k]) for k in range(4)]
        note("waiting for a CS-3 and loading the program")
        dev = Device(a.artifact, "hw")
        try:
            def blocks(k):
                note(f"loading weights, region {k + 1} of 4")
                return load_blocks(ck, args["blocks"][k], first[k], args["W"], args["H"])
            e = Engine(dev, wafer, blocks)
            e.load()
        except BaseException:
            dev.stop()
            raise
        return Session(e, C.eos, CLOCK), dev.stop
    return go


def open_stub(a):
    def go(note):
        note("stub")
        files = sorted(Path(a.stub).glob("*.json"))
        return Session(StubEngine([json.loads(f.read_text())["generated"] for f in files]), C.eos, CLOCK), lambda: None
    return go


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--wafer", help="directory with the program's plan.json")
    p.add_argument("--artifact", help="the compiled program")
    p.add_argument("--stub", help="directory of transcripts to replay instead of using a CS-3")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--key-file")
    p.add_argument("--idle-release", type=float, default=1800, help="release the CS-3 after this many seconds without use (0: never)")
    p.add_argument("--max-hold", type=float, default=0, help="release it this many seconds after it was ready (0: no limit)")
    p.add_argument("--record", help="append every request's token ids to this file (tests/gate.py reads it)")
    a = p.parse_args()
    if not a.stub and not (a.wafer and a.artifact):
        p.error("--wafer and --artifact, or --stub")
    if a.stub and not list(Path(a.stub).glob("*.json")):
        p.error(f"no transcripts (*.json) in {a.stub} (the launcher runs the server in its own directory: give an absolute path)")
    key = Path(a.key_file).read_text().strip() if a.key_file else None
    sys.exit(serve(Service(Chat(a.model), NAME, record=a.record), (open_stub if a.stub else open_wafer)(a), port=a.port, key=key,
                   idle_release=a.idle_release, max_hold=a.max_hold))


if __name__ == "__main__":
    main()
