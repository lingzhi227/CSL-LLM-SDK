#!/usr/bin/env cs_python
"""Ending a turn early on the real driver (csl/driver.csl: the host lowers ctl[1]), in the simulator: while the prompt is read, and while the answer comes with guesses under way; the positions of the turns after it,
going back, and their tokens against an uncancelled run. The program as for tests/test_loop.py, without pools: a token then depends on the one before it only.

    cs_python models/muse/tests/test_cancel.py --dir build/ring

Every command of the host takes minutes in the simulator and reading the log 12 (2 threads, a busy machine): allow three hours. Run on 2026-12-04 for 77 minutes, then stopped: the first three cases were right (not
cancelled; cancelled while the prompt is read; the turn after it). The others, cancelled while the answer comes, the turn after it and going back, ran on the CS-3 in serve-hw-001 (tests/check_service.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen import pack                                   # noqa: E402
from models.muse.gen.wafer import plan_from_json                   # noqa: E402
from models.muse.host.device import Device, log                    # noqa: E402
from models.muse.host.engine import Engine                         # noqa: E402
from models.muse.tests.make_inputs import random_layers, random_mat            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--threads", type=int, default=2); p.add_argument("--seed", type=int, default=3)
a = p.parse_args()
w = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
s, z, rng = w.shape, pack.Scales(), np.random.default_rng(a.seed)
D, vocab, layers = 32 * s.H, min(w.emb[0] * w.emb[1], s.W * w.head) - 3, random_layers(s, sum(w.layers), a.seed)          # (the model of tests/test_loop.py)
table, out = random_mat(rng, vocab, D, 4), random_mat(rng, vocab, D, 5)
w_out = np.exp(rng.normal(0, 0.3, D)).astype(np.float32)
assert not any(w.rows), "a program without pools"
bad = 0


def check(what, ok, detail):
    global bad
    bad += not ok
    log(f"{'ok   ' if ok else 'WRONG'} {what}: {detail}")


class At:
    """cancelled(): true from its n-th call on"""
    def __init__(self, n): self.n = n
    def __call__(self): self.n -= 1; return self.n < 0


dev = Device(Path(a.dir) / "out", "sim", a.threads)
try:
    e = Engine(dev, w)
    for r, rg in enumerate(e.regions):
        rg.layers, rg.z, rg.feature = layers[sum(w.layers[:r]):sum(w.layers[:r + 1])], z, 0
        if rg.plan.head: rg.head = (pack.head_mat(out, s, w.head), w_out, vocab)
        rg.load()
    e.load_embedding(pack.embedding_words(table, s, *w.emb))
    get, last = e.get, [None]

    def watched(sym, n, *x):
        """The driver's counters whenever they change: a run takes long, and this shows that it moves"""
        r = get(sym, n, *x)
        if sym == "cnt" and r[:3].tolist() != last[0]: last[0] = r[:3].tolist(); log(f"results, generated, done: {last[0]}")
        return r
    e.get = watched
    e.init(0)
    P = [5, 9, 5]

    def turn(what, prompt, n, at, want, **kw):
        """at: the position where the turn has to start. (Without on_tokens: reading the log, 4,096 words, takes longer than a token here)"""
        toks, _, _, c = e.turn(prompt, n, poll=0.0, **kw)
        check(what, (want is None or toks == want) and int(c[6]) == at and int(c[0]) == len(prompt) + len(toks) - 1 and not c[7], f"{toks}, expected {want}, cnt {c.tolist()}")
        return toks

    full = turn("not cancelled", P, 4, 0, None, guesses=0)
    e.init(1)
    turn("cancelled while the prompt is read: one token", P, 100, 0, full[:1], guesses=3, cancelled=At(0))
    turn("the next turn goes on there", full[:1], 1, 3, full[1:2], guesses=0)
    e.init(2)
    t = []
    toks, _, _, c = e.turn(full[1:2], 100, guesses=3, poll=0.0, on_tokens=t.extend, cancelled=lambda: len(t) > 0)
    check("cancelled while the answer comes", toks == t and 0 < len(toks) < 20 and toks[:2] == full[2:2 + min(2, len(toks))] and int(c[6]) == 4 and int(c[0]) == len(toks) and not c[7], f"{toks}, cnt {c.tolist()}")
    turn("the next turn goes on there", toks[-1:], 1, 4 + len(toks), None, guesses=0)
    e.init(3)
    turn("back to the remembered position", full[1:2], 2, 4, full[2:4], guesses=0)
finally: dev.stop()
print(json.dumps(dict(exact=not bad, wrong=bad)))
sys.exit(bool(bad))
