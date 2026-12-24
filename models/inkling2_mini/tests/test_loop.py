#!/usr/bin/env cs_python
"""The token loop closed by the stand-in for the regions (gen/vocab.py alone, csl/echo.csl), simulator: turns of one conversation, tokens, logits and the driver's counters against the twin.

    python3 framework/tools/sim.py run voc-l --build "models.inkling2_mini.gen.vocab --variant B" --test "models/inkling2_mini/tests/test_loop.py" --seconds 3000

Turns of one conversation: waves of 7 guesses, wrong at every place; right to the end, and a stop token with guesses under way; back into the middle, and on without guesses; a few guesses; a prompt without output; ended by the
host. Then the same through host/engine.py Engine: a prompt longer than the buffer, a checkpoint, the turn again from there; and turns with images among the tokens, again from the checkpoint as well.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.device import Device, log                                 # noqa: E402
from models.inkling2_mini.gen.vocab import from_json                    # noqa: E402
from models.inkling2_mini.host import engine                            # noqa: E402
from models.inkling2_mini.images import FIRST, ids as ids_of, place     # noqa: E402
from models.inkling2_mini.ref import vocab_engine as ref                # noqa: E402
from models.inkling2_mini.tests.make_vocab import Small                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--threads", type=int, default=6); p.add_argument("--limit", type=float, default=1500, help="seconds a turn may take"); p.add_argument("--trace", action="store_true")
p.add_argument("--lat", type=int, default=1000); p.add_argument("--gap", type=int, default=800); p.add_argument("--no-wait", action="store_true", help="without the wait for the vectors of pictures"); p.add_argument("--turns", default="", help="names of turns to run, all by default")
a = p.parse_args()
d = Path(a.dir)
engine.Strip.landed = not a.no_wait
j = json.loads((d / "plan.json").read_text())
v, ye = from_json(j["plan"]), j["echo"]
m = Small(v)
LEAVE = {13: 1, 27: 1, 42: 15, 63: 14, 80: 10, 94: 2, 110: 1}          # positions (mod 128) where the text leaves its circle, so that the first turn has waves of 7 guesses with every place wrong once (from a search with the twin)
m.rot[list(LEAVE)] = list(LEAVE.values())
F32, U32 = np.float32, np.uint32
bits = lambda x: int(np.array(x, F32).view(U32))
tw, plain = ref.Driver(m.step), ref.Driver(m.step)

# name, prompt, new tokens, positions of a prompt's wave, most guesses; then: stop (index of the generated token that is the stop token), back (tokens to go back first), halt (after so many tokens, by the host)
TURNS = [("every place", [19], 122, 8, 7, {}),
         ("to the end, stop", [49], 30, 8, 7, dict(back=4, stop=23)),
         ("back, plain", [3, 1, 4, 1, 5], 6, 2, 0, dict(back=90)),
         ("one token", [7], 1, 8, 7, {}),
         ("few guesses", [8], 12, 1, 2, {}),
         ("no output", [3, 1, 4, 1, 5, 9, 2, 6, 5], 0, 4, 7, {}),
         ("after it", [3], 8, 4, 7, {}),
         ("halt", [5], 60, 8, 7, dict(halt=3))]
dev = Device(d / "out", "sim", a.threads, a.trace)
ok, out, seen, owed = True, [], set(), 0                                # seen: (guesses, right ones) of the waves; owed: most results under way when a stop token came
try:
    s = engine.Strip(dev, v)
    s.load(lambda x, y: m.emb[x:y], lambda x, y: m.head[x:y], m.wn, m.scale, m.count)
    n = v.H + 1
    c = np.tile(np.array([[a.lat, a.gap, 0]], U32), (n, 1)); c[v.YC, 2] = 1
    dev.put("ctl", c[::v.entry.step], 0, ye, n, 1)
    dev.put("look", np.repeat(m.rot[None].astype(U32), n, 0), 0, ye, n, 1)
    dev.launch("f_init", 0)
    log("loaded")
    for name, prompt, new, wp, gm, o in TURNS:
        if a.turns and name not in a.turns.split(","): continue
        if "back" in o: tw.go_back(len(tw.text) - o["back"])
        pos = len(tw.text)
        before = tuple(([ref.NONE] * 2 + tw.text)[:-3:-1])
        stops = ()
        plain.text = list(tw.text)
        t0 = plain.turn(prompt, new, stops, wp, 0)                      # what plain decoding gives: guesses must not change it
        if "stop" in o: stops = (t0.results[o["stop"]][0],); plain.text = list(tw.text); t0 = plain.turn(prompt, new, stops, wp, 0)
        if new == 0: tw.turn(prompt, 0, wp=wp)
        s.start_turn(prompt, new, pos, before, stops, wp, gm)
        start = time.time()
        while not (c := s.counters())[engine.DONE]:
            if "halt" in o and c[engine.NEW] >= o["halt"]: s.end_soon()
            if time.time() - start > a.limit: raise TimeoutError(f"{name}: {s.state()}")
            time.sleep(.1)
        k = int(c[engine.NEW])
        g = s.read_log(k) if k else np.zeros((0, 4), U32)
        if "halt" in o: t0.results = t0.results[:k]                     # (the host's timing decides where it ends)
        want = [[r[0], bits(r[1]), bits(r[2])] for r in t0.results]
        r = dict(turn=name, prompt=len(prompt), position=pos, tokens=k, same=g[:, :3].tolist() == want, next_position=int(c[engine.NEXT]) == pos + len(prompt) + max(k - 1, 0))
        if new:
            t = tw.turn(prompt, k if "halt" in o else new, stops, wp, gm)
            seen |= set(t.outcomes)
            if stops: owed = max(owed, t.owed)
            r |= dict(waves=t.waves, guesses=t.guesses, right=t.right, counters=("halt" in o) or [int(c[i]) for i in (engine.WAVES, engine.GUESSES, engine.RIGHT)] == [t.waves, t.guesses, t.right], results=int(c[engine.RESULTS]), cycles_per_token=int(np.median(np.diff(g[:, 3].astype(np.int64)))) if k > 1 else 0)
            ok &= r["counters"]
        ok &= r["same"] and r["next_position"]
        out.append(r); log(json.dumps(r))
        if not r["same"]: log(f"got {g[:, :3].tolist()}\nwant {want}")
    if not a.turns:                                                      # the serving layer's view
        e = engine.Engine(s, 1 << 18, wave=3, guesses=3, buffer=4)
        e.text = list(tw.text)
        ids = [7, 62, 28, 61, 55, 7, 62, 28, 61]
        e.feed(ids[:2]); tw.turn(ids[:2], 0, wp=3)
        e.checkpoint(); mark = len(tw.text)
        for q in (ids[2:], ids[3:]):
            e.restore(); tw.go_back(mark)
            tokens, tsc, cycles = e.turn(q, 9, (tw.text[0],))
            t = tw.turn(q, 9, (tw.text[0],), 3, 3)
            r = dict(engine=len(q), tokens=tokens, same=tokens == [x[0] for x in t.results] and e.text == tw.text, guesses=e.guesses == (t.guesses, t.right), first=cycles)
            ok &= r["same"] and r["guesses"]
            out.append(r); log(json.dumps(r))
        pixels = np.random.default_rng(4).normal(0, 1, (2, 7, v.hidden)).astype(F32)          # two pictures of 7 tokens
        e.vector = lambda t: pixels[place(t)]
        put = s.put_vectors

        def both(x):                                                    # the twin's slots get what the wafer's do
            first = put(x); m.strip.slots[first - v.tokens:][:len(x)] = x / m.scale; m._known.clear(); return first
        s.put_vectors = both
        first, second = ids_of(0, 7), ids_of(1, 7)
        for back, q in ((0, [7, *first, 62, 28]), (0, [3, *second, 1, *first[:2], 4]), (1, [3, *second, 5])):          # (more than a buffer: slots of several calls)
            if back: e.restore(); tw.go_back(mark)
            else: e.checkpoint(); mark = len(tw.text)
            tokens, tsc, cycles = e.turn(list(q), 6, ())
            t = tw.turn(e.text[len(tw.text):][:len(q)], 6, (), 3, 3)
            r = dict(images=sum(x >= FIRST for x in q), tokens=tokens, same=tokens == [x[0] for x in t.results] and e.text == tw.text)
            ok &= r["same"]
            out.append(r); log(json.dumps(r))
finally: dev.stop()
print(json.dumps(out, indent=1))
whole = bool(a.turns) or {q for g, q in seen if g == 7} == set(range(8)) and owed > 1        # (does the text show what the test is for?)
print("waves with guesses, right ones:", sorted(seen), "results under way at the stop token:", owed, "" if whole else "INCOMPLETE: not every case occurred")
print("EXACT" if ok else "DIFFERENT")
sys.exit(not (ok and whole))
