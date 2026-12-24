#!/usr/bin/env cs_python
"""Embedding, vectors of images, head and lookup one by one, simulator, bit for bit against the twin (gen/vocab.py alone):

    python3 framework/tools/sim.py run voc-a --build "models.inkling2_mini.gen.vocab" --test "models/inkling2_mini/tests/test_vocab.py" --seconds 1500

--parts images or --parts head: only these sections after the embedding, so that two runs at the same time do the whole test.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini.host.arith import differ                                       # noqa: E402
from models.inkling2_mini.host.device import Device, log                                 # noqa: E402
from models.inkling2_mini.gen.vocab import CAP, from_json               # noqa: E402
from models.inkling2_mini.host import engine                            # noqa: E402
from models.inkling2_mini.ref import vocab_engine as ref                # noqa: E402
from models.inkling2_mini.tests.make_vocab import Small                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--threads", type=int, default=6); p.add_argument("--new", type=int, default=12); p.add_argument("--limit", type=float, default=900); p.add_argument("--trace", action="store_true"); p.add_argument("--parts", default="images,head")
a = p.parse_args()
d = Path(a.dir)
j = json.loads((d / "plan.json").read_text())
v, ye = from_json(j["plan"]), j["echo"]
m = Small(v)
m.rot[:] = np.arange(128) * 3 % 16                                      # (every position answers differently)
U32 = np.uint32
dev = Device(d / "out", "sim", a.threads, a.trace)
out = {}
try:
    s = engine.Strip(dev, v)
    s.load(lambda x, y: m.emb[x:y], lambda x, y: m.head[x:y], m.wn, m.scale, m.count)
    n = v.H + 1
    c = np.zeros((n, 3), U32); c[v.YC, 2] = 1
    dev.put("ctl", c[::v.entry.step], 0, ye, n, 1)
    dev.put("look", np.repeat(m.rot[None].astype(U32), n, 0), 0, ye, n, 1)
    dev.launch("f_init", 0)
    log("loaded")
    tw = ref.Driver(m.step)

    # ---- embedding: the bundles that a prompt without output leaves at the first region
    prompt = [0, 1, v.NT - 1, v.NT, v.lo(v.yd + 1), v.lo(v.yd + 1) - 1, m.count - 1, v.tokens - 1][:CAP]
    s.start_turn(prompt, 0, 0, wave=3)
    t = tw.turn(prompt, 0, wp=3)
    c = s.wait(.05, a.limit)
    for _ in range(40):
        if s.get_line(v.entry, "stats", 2, y=ye)[:, 0].min() >= len(prompt): break
    else: raise TimeoutError(f"bundles do not come: {s.get_line(v.entry, 'stats', 2, y=ye)[:, 0].tolist()} {s.state()}")
    got = s.get_line(v.entry, "bundles", CAP * 97, y=ye).reshape(n, CAP, 97)
    want = np.stack([m.strip.bundles(*f) for f in t.fed], 1)
    out["embedding"] = dict(tokens=len(prompt), words_that_differ=int((got[:, :len(prompt)] != want).sum()), waves=int(c[engine.WAVES]) - t.waves, next_position=int(c[engine.NEXT]) - len(prompt), results=int(c[engine.RESULTS]))
    log(json.dumps(out["embedding"]))

    # ---- vectors that are no token's: into the slots, several times round the ring, over the special row; fed among tokens
    rng, fed, bad, rounds = np.random.default_rng(3), len(prompt), 0, 0
    while "images" in a.parts and (rounds < 2 or s.free > v.yd + 1):
        x = rng.normal(0, 1, (2 * v.NI + 1, v.hidden)).astype(np.float32)
        was = s.free
        first = s.put_vectors(x)
        rounds += s.free < was
        m.strip.slots[first - v.tokens:first - v.tokens + len(x)] = x / m.scale
        prompt = [first, 5, first + len(x) - 1, *range(first + 1, first + v.NI + 2)][:CAP]
        t = tw.turn(prompt, 0, wp=8)
        s.start_turn(prompt, 0, len(tw.text) - len(prompt), wave=8)
        s.wait(.05, a.limit)
        fed += len(prompt)
        for _ in range(40):
            if s.get_line(v.entry, "stats", 2, y=ye)[:, 0].min() >= fed: break
        else: raise TimeoutError(f"bundles do not come: {s.state()}")
        got = np.roll(s.get_line(v.entry, "bundles", CAP * 97, y=ye).reshape(n, CAP, 97), -(fed - len(prompt)) % CAP, 1)
        bad += int((got[:, :len(prompt)] != np.stack([m.strip.bundles(*f) for f in t.fed], 1)).sum())
        log(f"slots {first - v.tokens} .. {first - v.tokens + len(x) - 1}: words that differ so far {bad}")
    if "images" in a.parts: out["images"] = dict(vectors=v.slots, rounds=rounds, words_that_differ=bad); log(json.dumps(out["images"]))
    if "head" not in a.parts: raise SystemExit

    # ---- head: every result's token, logit and runner-up; the row sums of the last one
    pr = [m.tie[0]]
    s.start_turn(pr, a.new, len(tw.text), tw.text[:-3:-1])
    t = tw.turn(pr, a.new)
    s.wait(.05, a.limit)
    g = s.read_log(a.new)
    w = np.array([[r[0], np.array(r[1], np.float32).view(U32), np.array(r[2], np.float32).view(U32)] for r in t.results], U32)
    z = np.concatenate([dev.get("z", v.XP, y0, 1, k, v.NT)[:, 0] for y0, k in engine.runs(v.rows)]).reshape(-1)[:m.count]
    x, pos = t.fed[-1]
    ties = sum(r[1] == r[2] for r in t.results)
    out["head"] = dict(results=a.new, differ=int((g[:, :3] != w).sum()), sums_that_differ=differ(z, m.strip.logits(m.strip.head_input(m.u(x, pos & 0xFFFFF))).reshape(-1)[:m.count]), ties=int(ties), tokens=[int(r[0]) for r in t.results],
                       cycles=np.diff(g[:, 3].astype(np.int64)).tolist())
    log(json.dumps(out["head"]))

    # ---- a tie: the token whose successor has two twins
    before = int(np.nonzero(m.after == m.tie[0])[0][0])
    m.rot[:] = 0
    dev.put("look", np.zeros((n, 128), U32), 0, ye, n, 1)
    t = tw.turn([before], 1, (), 8, 0)
    s.start_turn([before], 1, len(tw.text) - 1, tw.text[-2:-4:-1])
    s.wait(.05, a.limit)
    g = s.read_log(1)[0]
    out["tie"] = dict(token=int(g[0]), wanted=t.results[0][0], same_logits=bool(g[1] == g[2]), lowest=m.tie[0])
    log(json.dumps(out["tie"]))

    # ---- a token that would win if the rows past the last token counted
    t = tw.turn([0], 1)
    s.start_turn([0], 1, len(tw.text) - 1, tw.text[-2:-4:-1])
    s.wait(.05, a.limit)
    g = s.read_log(1)[0]
    out["past"] = dict(token=int(g[0]), wanted=t.results[0][0], all_rows=int(m.strip.logits(m.strip.head_input(m.u(0, 0))).argmax()))
    log(json.dumps(out["past"]))

    # ---- lookup: what the PEs hold is the text
    tx = tw.text
    bad = sum(x != y for x, y in zip(s.read_text(0, len(tx)), tx)) + sum(x != y for x, y in zip(s.read_text(3, 9), tx[3:9]))
    out["lookup"] = dict(tokens=len(tx), differ=bad)
except SystemExit: pass
finally: dev.stop()
ok = not any(out["embedding"][k] for k in ("words_that_differ", "waves", "next_position", "results"))
if "images" in a.parts: ok &= out["images"]["words_that_differ"] == 0
if "head" in a.parts:
    ok &= out["head"]["differ"] == out["head"]["sums_that_differ"] == out["lookup"]["differ"] == 0 and out["tie"]["token"] == out["tie"]["wanted"] == m.tie[0] and out["tie"]["same_logits"]
    ok &= out["past"]["token"] == out["past"]["wanted"] < m.count <= out["past"]["all_rows"]
print(json.dumps(out, indent=1)); print("EXACT" if ok else "DIFFERENT")
sys.exit(not ok)
