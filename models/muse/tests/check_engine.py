#!/usr/bin/env python3
"""host/engine.py and models/muse/serve/session.py on the fake wafer (serve/fake.py): long prompts, the log ring, cancelling while the prompt is read and while the answer comes, what the next turn starts from,
going back, positions in the conversation. No hardware, no weights.

    python models/muse/tests/check_engine.py --wafer hw/muse-plain --model MODEL
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.serve.server import Service                                     # noqa: E402
from models.muse.serve.session import ContextFull, Session                       # noqa: E402
from models.muse.gen.front import LMAX, PMAX                             # noqa: E402
from models.muse.gen.wafer import plan_from_json                         # noqa: E402
from models.muse.host.engine import LEAD, Engine                               # noqa: E402
from models.muse.serve.chat import Chat                                  # noqa: E402
from models.muse.serve.fake import FakeDevice, Rule                      # noqa: E402
from models.muse.serve.main import CLOCK, Wafer                          # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--wafer", default="hw/muse-plain"); p.add_argument("--model", required=True); p.add_argument("--random", type=int, default=150)
a = p.parse_args()
plan, rng = plan_from_json(json.loads((Path(a.wafer) / "plan.json").read_text())), random.Random(3)
bad, done = 0, 0


def check(what, ok, detail=""):
    global bad, done
    done += 1; bad += not ok
    if not ok or detail: print(f"{'ok   ' if ok else 'WRONG'} {what}{': ' + str(detail)[:500] if detail else ''}", flush=True)


def rule(ids):
    """An answer that depends on every token before it"""
    h = sum((i + 1) * t for i, t in enumerate(ids)) % 1_000_003
    while True:
        h = (h * 48271 + 11) % 1_000_003
        yield 1000 + h % 5000


def first(ids, n):
    it = rule(ids)
    return [next(it) for _ in range(n)]


def words(n): return [rng.randrange(1000, 100000) for _ in range(n)]


def engine(speed=5.0, **kw):
    """(1,024 tokens, the length of the log ring, take 0.3 s: a much faster one would overrun it on a busy machine)"""
    e = Engine(FakeDevice(plan, rule, speed=speed, **kw), plan)
    e.init(0)
    return e


class After:
    """cancelled(): true from its n-th call on, or when seen() is true"""
    def __init__(self, n=None, seen=None): self.n, self.seen, self.asked = n, seen, 0
    def __call__(self):
        self.asked += 1
        return bool(self.asked > self.n if self.n is not None else self.seen())


# ---- a turn: with and without the new arguments ----
e, P = engine(), words(300)
for kw in (dict(), dict(on_tokens=[].extend), dict(cancelled=lambda: False)):
    e.init(1)
    got = []
    if "on_tokens" in kw: kw = dict(on_tokens=got.extend)
    toks, logit, ts, c = e.turn(P, 2500, poll=0.001, **kw)
    check(f"2,500 tokens {list(kw)}", toks == first(P, 2500) and len(ts) == len(logit) == 2500 and int(c[6]) + int(c[0]) == len(P) + 2499 and (not got or got == toks))
    check("time stamps", np.all(((np.diff(ts) & 0xFFFFFFFF) == e.dev.write)))
stop = first(P, 40)[-1]
e.init(1)
toks, *_ = e.turn(P, 2500, stop=(stop, 7), poll=0.0)
check("a stop id", toks == first(P, toks.index(stop) + 1) and toks[-1] == stop)
e.init(1)
L = words(3 * PMAX + 5)
toks, _, _, c = e.generate(L, 20, poll=0.0)
check("a prompt in four parts", toks == first(L, 20) and int(c[6]) + int(c[0]) == len(L) + 19)
toks2, *_ = e.turn(toks[-1:] + P, 5, poll=0.0)
check("the next turn", toks2 == first(L + toks + P, 5))

# ---- the drafter's words of ctl: written only if they are asked for ----
sizes, put, plan.draft = [], e.dev.put, None                                     # (whichever plan it is)
e.dev.put = lambda sym, data, *x: (sizes.append(np.size(data)) if sym == "ctl" and x[:2] == e.dev.at else None, put(sym, data, *x))[1]
e.init(1); e.dev.sym["ctl"][6:] = 9, 9, 9
e.turn(P, 2, poll=0.0); e.turn(P, 50, poll=0.0, cancelled=lambda: True)
check("without `draft` six words are written, as ever", set(sizes) == {6} and e.dev.sym["ctl"][6:].tolist() == [9, 9, 9], sizes)
try: e.turn(P, 2, draft=(6, 1032)); check("a program without a drafter", False)
except ValueError as x: check("a program without a drafter", "no drafter" in str(x) and not e.dev.running)
plan.draft = dict(kind="none")                                                 # (as if)
for d in ((6, 1032), (0, 0), (6, 1032, 0)):
    sizes.clear(); e.init(1)
    t3, *_ = e.generate(L, 400, poll=0.0, draft=d, cancelled=After(6))
    check(f"draft {d}: all parts of a prompt, also when cancelled", set(sizes) == {9} and len(sizes) == 5 and e.dev.sym["ctl"][6:].tolist() == [*d, LEAD][:3] and t3 == first(L, len(t3)) and len(t3) < 400, f"{len(t3)} tokens")
plan.draft, e.dev.put = None, put

# ---- cancelled while the prompt is read ----
slow = engine(speed=2.0)                                                       # 4,096 positions take half a second
for op, q in ((None, "the conversation goes on"), (3, "back to the remembered position")):
    slow.init(1)
    A, B = words(50), words(PMAX)
    t0, *_ = slow.turn(A, 6, poll=0.0)
    here = A + t0[:-1]
    slow.init(2)
    seen = []
    c0 = After(2)
    x = time.monotonic()
    toks, _, _, c = slow.turn(t0[-1:] + B[:-1], 5000, poll=0.005, on_tokens=seen.extend, cancelled=c0)
    x = time.monotonic() - x
    all_ = here + t0[-1:] + B[:-1]
    check("cancelled while the prompt is read: one token behind the whole prompt", toks == first(all_, 1) == seen and int(c[6]) + int(c[0]) == len(all_) and c0.asked == 3, f"{x:.2f} s for {PMAX} positions")
    if op:
        slow.init(op)
        all_ = here
    else: B = []
    toks, _, _, c = slow.turn(toks[-1:] + P[:7], 9, poll=0.0)                  # (the token of the cancelled turn was not fed: the next prompt starts with it)
    check(f"... {q}", int(c[6]) == len(all_) and slow.dev.kv[:len(all_)] == all_ and toks == first(slow.dev.kv[:len(all_) + 8], 9) and slow.dev.kv[len(all_) + 1:len(all_) + 8] == P[:7])
slow.init(1)
toks, _, _, c = slow.generate(L, 50, poll=0.005, cancelled=After(0))
check("cancelled between the parts of a prompt: no tokens, the rest is not read", toks == [] and int(c[6]) + int(c[0]) == PMAX and slow.dev.kv == L[:PMAX])
toks, _, _, c = slow.generate(L[PMAX:PMAX + 100], 5, poll=0.0)
check("... and the rest can follow", toks == first(L[:PMAX + 100], 5) and int(c[6]) == PMAX)

# ---- cancelled while the answer comes ----
e.init(1)
seen = []
toks, _, _, c = e.turn(P, 100000, poll=0.001, on_tokens=seen.extend, cancelled=After(seen=lambda: len(seen) > 700))
check("cancelled after 700 tokens", 700 < len(toks) < 1400 and toks == seen == first(P, len(toks)) and c[2] == 1, f"{len(toks)} tokens")
t2, *_ = e.turn(toks[-1:] + [5, 6], 4, poll=0.0)
check("... the next turn", t2 == first(P + toks + [5, 6], 4))
e.init(1)
t2, *_ = e.turn(P, 1, poll=0.0, cancelled=lambda: True)
check("... a cancelled turn of one token", t2 == first(P, 1))

# ---- a host that is too slow for the log ring: an error, never other tokens ----
for ms in (30, 180, 270, 294, 298, 310, 420, 900):                             # (1,024 tokens take 298 ms at this pace)
    old = e.dev.get
    e.dev.get = lambda sym, *x: (time.sleep(ms / 1000) if sym == "log" else None, old(sym, *x))[1]
    e.init(1)
    seen = []
    try: r, what = e.turn(P, 3000, poll=0.001, on_tokens=seen.extend)[0], "all tokens"
    except (RuntimeError, AssertionError) as x: r, what = [], str(x)
    del e.dev.get
    check(f"{ms} ms between the count and the log", seen == first(P, len(seen)) and (len(r) == 3000 or what != "all tokens"), what)
    while e.dev.running: e.dev.step(); time.sleep(0.01)

# ---- the session: whatever requests come, the wafer holds what it should ----
chat = Chat(a.model)


def expect(prompt, n, stops=()):
    out = []
    for t in rule(prompt):
        out.append(t)
        if len(out) == n or t in stops: return out


w = Wafer(engine(read=2000), chat.max_positions)
s = Session(w, (1007,), CLOCK)
s.reset()
past, kinds = [], {}
for n in range(a.random):
    kind = rng.choice(["new", "go on", "go on", "reply dropped", "again", "fork", "long", "go on"]) if past else "new"
    prompt = past[-1][0] if past else []
    if kind == "new": prompt = words(rng.randrange(1, 200))
    elif kind == "long": prompt = words(rng.randrange(PMAX - 2, 4 * PMAX + 3))
    elif kind == "go on": prompt = prompt + past[-1][1] + words(rng.randrange(1, 60))
    elif kind == "reply dropped": prompt = prompt + past[-1][1][5:] + words(rng.randrange(1, 60))
    elif kind == "fork": prompt = rng.choice(past)[0] + words(rng.randrange(1, 9))
    limit, why = rng.choice([1, 2, 30, 1500]), rng.choice([None, None, 0, 1, 3, 8])
    had, mark = list(s.resident), s.mark
    stopper = After(why) if why is not None else None
    got = []
    info = s.generate(prompt, limit, got.extend, stopper)
    want = expect(prompt, limit, s.stops)
    ok = info.tokens == want[:len(info.tokens)] == got and w.e.dev.kv[:len(s.resident)] == s.resident and w.e.dev.base == len(s.resident) == info.positions
    if info.finish == "cancelled": ok &= s.resident[:len(prompt)] == prompt[:len(s.resident)] and (info.tokens == [] or len(s.resident) == len(prompt) + len(info.tokens) - 1)
    else: ok &= info.tokens == want and s.resident == prompt + want[:-1]
    if s.mark is not None: ok &= w.e.dev.kept == s.mark and s.mark <= len(s.resident)
    k = min(next((i for i, (x, y) in enumerate(zip(had, prompt)) if x != y), min(len(had), len(prompt))), len(prompt) - 1)
    ok &= info.cached == (k if k == len(had) else mark if mark is not None and k >= mark else 0)
    check(f"session: {kind}, {len(prompt)} tokens, at most {limit}, cancelled {why}: {info.finish}", ok, "" if ok else (info.cached, k, mark, len(had), info.positions, w.e.dev.base, w.e.dev.kept))
    kinds[kind, info.finish] = kinds.get((kind, info.finish), 0) + 1
    if len(prompt) < 60000 and info.tokens: past = (past + [(prompt, info.tokens)])[-6:]
print("session:", ", ".join(f"{k} {f} {v}" for (k, f), v in sorted(kinds.items())))

# ---- a reply that the host was too slow for: repeated from the checkpoint; after some tries an error for that request, and the service goes on ----
slow = FakeDevice(plan, Rule(chat), speed=5.0)
w2 = Wafer(Engine(slow, plan), chat.max_positions)
sv = Service(chat, "fake")
sv.session, sv.state, old = Session(w2, chat.stops, CLOCK), "ready", slow.get
w2.e.init(0); sv.session.reset()


def ask(text, pauses=()):
    """pauses: before the first looks at the log"""
    pauses = list(pauses)
    slow.get = lambda sym, *x: (time.sleep(pauses.pop(0)) if sym == "log" and pauses else None, old(sym, *x))[1]
    j = sv.job(dict(messages=[dict(role="user", content=text)]))
    sv.run(sv.jobs.get())
    ev = [j.events.get() for _ in range(j.events.qsize())]
    return ev[-1][0], ev[-1][1], "".join(e[2] for e in ev if e[0] == "delta" and e[1] == "final")


numbers = " ".join(map(str, range(1, 1501)))
for n, pauses in ((1, [0.0] * 5 + [0.9]), (1, [0.9]), (2, [0.0] * 9 + [0.9] + [0.0] * 4 + [0.9]), (3, [0.9] * 3)):
    before = sv.session.lost
    x = ask("COUNT 1500", pauses)
    check(f"a turn that the host was too slow for, {n} times: every token once", x[0] == "done" and x[2] == numbers and sv.session.lost == before + n and slow.base == x[1].positions and slow.kv[:slow.base] == sv.session.resident, f"{x[1]!s:.60}")
x = ask("COUNT 1500", [0.9] * 4)
check("always too slow", x[0] == "error" and x[1].status == 500 and x[1].code == "reply_lost" and not slow.running, x[1])
x = ask("COUNT 1500")
check("... the next request is right", x[0] == "done" and x[1].cached == 0 and x[2] == numbers, f"{x[1].generated} tokens")

# ---- the end of the context ----
big = words(chat.max_positions - 5)
info = s.generate(big, 100)
check("a prompt that nearly fills the context", info.finish == "context" and len(info.tokens) == 5 and info.positions == chat.max_positions - 1, f"{info.generated} tokens, {info.positions} positions")
try: s.generate(words(chat.max_positions), 1); check("a full context", False)
except ContextFull as x: check("a full context", "holds" in str(x))
print(f"{done} checks, {bad} wrong")
sys.exit(bool(bad))
