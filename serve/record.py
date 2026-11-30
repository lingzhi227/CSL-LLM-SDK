"""Turn records of a resident session (server --record DIR): what the wafer was fed and what it made, per turn.

One JSON file per conversation, rewritten after every turn: DIR/conversation-<n>.json =
    turns         [{turn, first_position, fed (ids, the pending token first), generated, finish,
                    timings (serve/session_device.timings)}]
    conversation  {inputs: the input id of every position, judged: [[position, token]] of every generated token}
`conversation` is the format of tests/long_oracle.py --run, so a served chat can be gated against the CPU
reference afterwards (tests/session_hw.py writes the same).
"""
import json
import os
import time
from pathlib import Path


def conversation(turns):
    """Inputs per position and the judged [position, token] of every generated token (the last generated token
    of a turn is not an input: the next turn feeds it first)."""
    inputs, judged = [], []
    for r in turns:
        start = len(inputs)
        assert start == r["first_position"], (start, r["first_position"])
        inputs += r["fed"] + r["generated"][:-1]
        judged += [[start + len(r["fed"]) - 1 + i, t] for i, t in enumerate(r["generated"])]
    return dict(inputs=inputs, judged=judged)


class TurnRecorder:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = len(list(self.dir.glob("conversation-*.json")))
        self.turns = []

    def new_conversation(self):
        if self.turns:
            self.n += 1
        self.turns = []

    def add(self, first_position, fed, generated, finish, timings):
        self.turns.append(dict(turn=len(self.turns) + 1, first_position=first_position, fed=list(fed),
                               generated=list(generated), finish=finish, timings=timings,
                               time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        path = self.dir / f"conversation-{self.n}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(turns=self.turns, conversation=conversation(self.turns))) + "\n")
        os.replace(tmp, path)
        return path
