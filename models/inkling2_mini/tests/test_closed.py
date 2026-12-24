#!/usr/bin/env cs_python
"""The closed loop in small: six regions with random layers and the vocabulary strip (gen/wafer.py --small --strip). Turns of a conversation, tokens and logits bit for bit against the twins, plain and with guesses.

    framework/tools/alcf_job.py submit NAME --layout hw/inkling2_mini-closed/layout.csl --channels 8 --test "models/inkling2_mini/tests/test_closed.py --dir hw/inkling2_mini-closed"

Random layers write random text, in which the lookup finds nothing: to have right guesses as well, a turn's prompt may repeat what the twin would write (REPEAT).
The way back (docs/pool.md): some turns go back to the last snapshot, further than the convolutions' histories and the ring's spare slots reach. The twin knows nothing of snapshots: it reads the shortened text from the
beginning. With the image encoder (gen/wafer.py --encoder) a picture is encoded beside every turn, by random weights, and must be exact as well. --no-back leaves the tag bit out: the same turns must then differ (is the test able to see the fault?).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.arith import F32                                            # noqa: E402
from models.inkling2_mini.host.device import Device, log                                   # noqa: E402
from models.inkling2_mini.gen.wafer import plan_from_json                 # noqa: E402
from models.inkling2_mini.host import engine                              # noqa: E402
from models.inkling2_mini.host.wafer import WaferOnDevice                 # noqa: E402
from models.inkling2_mini.ref import vocab_engine as vref                 # noqa: E402
from models.inkling2_mini.tests.make_vocab import Small                   # noqa: E402
from models.inkling2_mini.tests.small_wafer import SmallWafer             # noqa: E402
from models.inkling2_mini.vit import pack                                                      # noqa: E402
from models.inkling2_mini.vit.tests import Picture                                             # noqa: E402
from models.inkling2_mini.vit.twin import Twin                                                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--threads", type=int, default=8); p.add_argument("--mode", choices=["sim", "hw"], default="sim"); p.add_argument("--artifact"); p.add_argument("--limit", type=float, default=30); p.add_argument("--no-back", action="store_true")
p.add_argument("--no-pictures", action="store_true", help="leave the encoder alone, if the plan has one"); p.add_argument("--every", type=float, default=60, help="seconds between two lines about a turn that is not over")
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
m, voc = SmallWafer(w), Small(w.vocab)


class Model:
    """the twin of everything: next(token, position). What a position has seen is what was fed last for every position before it"""

    def __init__(self): self.fed = {}

    def step(self, token, position):
        if self.fed.get(position, (None,))[0] == token: return self.fed[position][1]
        S, _ = m.wave(voc.strip.embedding(token).reshape(1, -1), position)[0]
        i, x, y = voc.strip.next(S[5])
        self.fed[position] = (token, (int(i), x, y))
        for q in [q for q in self.fed if q > position]: del self.fed[q]
        return self.fed[position][1]

    def read(self, text):
        m.reset(); self.fed = {}
        for i, t in enumerate(text): self.step(t, i)


model = Model()
bits = lambda x: int(np.array(x, F32).view(np.uint32))
tw = vref.Driver(model.step)
TURNS = [("plain", [5, 9, 2, 6], 8, 2, 0, ""), ("guesses", [7, 1], 10, 6, 7, ""), ("again, plain", [7, 1, 3], 6, 8, 0, ""), ("no output", [3, 1, 4, 1, 5, 9, 2], 0, 3, 0, ""),
         ("snapshot, then an answer", [6], 20, 6, 7, "snapshot"), ("back, no output", [6, 8, 2], 0, 2, 0, "back"), ("snapshot 3 positions later", [5], 16, 6, 0, "snapshot"),
         ("back, an answer", [5, 7], 6, 6, 7, "back"), ("back once more, one token", [4], 16, 6, 7, "back"), ("repeated text", None, 12, 6, 7, "")]
FLAGS = {"": 0, "snapshot": engine.SNAPSHOT, "back": 0 if a.no_back else engine.BACK}
mark = 0
dev, ok = Device(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.mode, a.threads), True
try:
    wf = WaferOnDevice(dev, w)
    s = engine.Strip(dev, w.vocab)
    m.load(wf.regions)
    s.load(lambda x, y: voc.emb[x:y], lambda x, y: voc.head[x:y], voc.wn, voc.scale, voc.count)
    if wf.encoder:
        enc = pack.random_weights(w.encoder.s); wf.encoder.load(enc)
        etwin, rng = Twin(w.encoder.s, pack.packed(w.encoder.s, enc)), np.random.default_rng(3)
    wf.start()
    pictures = wf.encoder and not a.no_pictures
    log("loaded")
    for name, prompt, new, wp, gm, flag in TURNS:
        if flag == "back": tw.go_back(mark); model.read(tw.text)
        pos = len(tw.text)
        if flag == "snapshot": mark = pos
        if prompt is None: prompt = [*tw.text[5:15], *tw.text[5:15]]
        for i, t in enumerate(prompt[:-1] if new else prompt): model.step(t, pos + i)
        before = tuple(([vref.NONE] * 2 + tw.text)[:-3:-1])
        t = tw.turn(prompt, new, (), wp, gm)
        if pictures: x = Picture(w.encoder.s, *(int(i) for i in rng.integers(1, 3, 2)), rng); x.start(wf.encoder)
        s.start_turn(prompt, new, pos, before, (), wp, gm, FLAGS[flag])
        start = said = time.time()
        while not (c := s.counters())[engine.DONE]:
            if time.time() - start > a.limit: log(str(s.state())); wf.state(np.zeros(1)); sys.exit("STALL")
            if time.time() - said > a.every:
                said = time.time(); log(f"{name}: {said - start:.0f} s, {s.state()}")
                if pictures: log(f"encoder: [picture, start, end, batches of rows that came] {np.unique(wf.encoder.stats(), axis=0)[[0, -1]].tolist()}")
            time.sleep(.01)
        g = s.read_log(new) if new else np.zeros((0, 4), np.uint32)
        same = g[:, :3].tolist() == [[r[0], bits(r[1]), bits(r[2])] for r in t.results]
        count = not new or [int(c[i]) for i in (engine.WAVES, engine.GUESSES, engine.RIGHT)] == [t.waves, t.guesses, t.right]
        ok &= same and count
        if pictures:
            bad = int((wf.encoder.result(a.limit) != x.twin(etwin)).sum()); ok &= bad == 0
            log(json.dumps(dict(picture=x.at, values_that_differ=bad, cycles=wf.encoder.cycles)))
        log(json.dumps(dict(turn=name, position=pos, tokens=len(g), same=same, counters=count, waves=t.waves, guesses=t.guesses, right=t.right, cycles_per_token=int(np.median(np.diff(g[:, 3].astype(np.int64)))) if new > 1 else 0)))
        if not same: log(f"got {g[:, :3].tolist()}\nwant {[[r[0], bits(r[1]), bits(r[2])] for r in t.results]}")
finally: dev.stop()
print("EXACT" if ok else "DIFFERENT")
sys.exit(not ok)
