"""A wafer that is not there: the driver PE of csl/driver.csl as host/engine.py sees it, with the wafer's pace and answers from a rule. To try the service and its clients without a CS-3
(`muse start --fake`) and to test host/engine.py and the service (tests/check_engine.py, tests/check_service.py).

Symbols prompt, ctl, cnt, log, launches f_init and f_run, for the PE of the driver; anything else is accepted and reads as zeros. Tokens are kept by position like the KV caches: going back and reading on
overwrites. The rule sees all tokens that are there, and its answers carry their number and a digest. So a wrong prefix or a wrong position to go back to changes the answer.
"""
import hashlib
import json
import re
import time

import numpy as np

from models.muse.gen.front import LMAX, PMAX
from models.muse.gen.shape import Pool
from models.muse.serve.chat import ARG, CALL, value

ROOM = Pool(2).positions                                             # of the caches


class FakeDevice:
    """rule(tokens on the wafer) -> iterable of token ids, the answer. Cycles per token as measured on short prompts (docs/design.md section 11: wafer-hw-002); speed: so many times faster."""
    mode = "fake"

    def __init__(self, plan, rule, clock=749e6, speed=1.0, first=1_270_000, read=277_000, write=1_270_000):
        self.rule, self.hz, self.first, self.read, self.write = rule, clock * speed, first, read, write
        self.at = plan.fat().xy(plan.front.XD, plan.front.YC)
        self.sym = dict(prompt=np.zeros(PMAX, np.uint32), ctl=np.zeros(8, np.uint32), cnt=np.zeros(8, np.uint32), log=np.zeros((LMAX, 4), np.uint32))
        self.kv, self.base, self.kept, self.running = [], 0, 0, False
        self.t0, self.start, self.out, self.calls = time.monotonic(), 0, None, []                   # calls: launches, for tests

    def now(self): return int((time.monotonic() - self.t0) * self.hz)
    def stop(self): pass

    def launch(self, f, *args):
        self.calls.append((f, *args))
        assert not self.running, f"{f} while tokens are under way"
        cnt = self.sym["cnt"]
        if f == "f_init":
            op, = args
            if op < 2: self.base = 0
            if op == 2: self.kept = self.base
            if op == 3: self.base = self.kept
            cnt[2] = 1
            return
        n = int(self.sym["ctl"][0])
        assert f == "f_run" and 0 < n <= PMAX and self.base + n <= ROOM, (f, n, self.base)
        self.kv[self.base:] = self.sym["prompt"][:n].tolist()
        self.out = iter(self.rule(self.kv))
        self.start, self.running = self.now(), True                  # (after the rule, which may take its time)
        cnt[:] = 0, 0, 0, self.start & 0xFFFFFFFF, 0, 0, self.base, 0

    def step(self):
        """Everything that has happened until now"""
        cnt, ctl, now = self.sym["cnt"], self.sym["ctl"], self.now()
        n = int(ctl[0])
        while self.running:
            g = int(cnt[1])
            at = self.start + self.first + (n - 1) * self.read + g * self.write
            if at > now:
                if not g: cnt[0] = max(0, min(n - 1, (now - self.start - self.first) // self.read + 1))
                return
            t = next(self.out)
            self.sym["log"][g % LMAX] = t, at & 0xFFFFFFFF, 0, 0
            cnt[0], cnt[1] = n + g, g + 1
            if t in ctl[2:5] or g + 1 >= ctl[1]:
                self.base += n + g
                self.running, cnt[2] = False, 1
            else: self.kv.append(int(t))
            assert len(self.kv) <= ROOM

    def put(self, sym, data, x, y, w, h):
        if (x, y) == self.at and sym in self.sym:
            if self.running: self.step()
            v = np.ascontiguousarray(data).reshape(-1).view(np.uint32)
            assert sym != "prompt" or not self.running
            self.sym[sym].reshape(-1)[:len(v)] = v

    def get(self, sym, x, y, w, h, n, dtype=np.float32):
        if (x, y) != self.at or sym not in self.sym: return np.zeros((h, w, n), np.uint32).view(dtype)
        if self.running: self.step()
        return self.sym[sym].reshape(-1)[:n].copy().view(dtype).reshape(h, w, -1)


class Rule:
    """The answers. To a user message that ends with
        CALL [{"name": .., "arguments": {..}}, ..]     these calls          COUNT n     the numbers from 1 to n          WAIT n     n tokens of reasoning before the answer
    and to any other message its beginning, always behind some reasoning, with the number and the digest of the tokens that are on the wafer. The digest is spelled one character at a time: ids that the
    tokenizer does not give for the text, as the model sometimes makes them."""

    def __init__(self, chat): self.chat = chat

    @staticmethod
    def mark(ids): return f"{len(ids)}-{hashlib.sha256(np.array(ids, np.int64).tobytes()).hexdigest()[:8]}"

    def __call__(self, ids):
        c, enc, ids = self.chat, self.chat.tok.encode_text, list(ids)
        start = max((i for i, t in enumerate(ids) if t == c.start), default=0)
        if c.tok.decode(ids[start + 1:]) != "assistant":
            while True: yield 11                                                                     # (a part of a prompt: its answer is dropped)
        head = max((i for i, t in enumerate(ids[:start]) if t == c.start), default=0)
        body = next((i for i in range(head, start) if ids[i] == c.message), head)
        role, text = c.tok.decode(ids[head + 1:body]), c.tok.decode(ids[body + 1:start - 1])
        say = lambda to, parts: [*enc(f" to={to}"), c.message, *(t for p in parts for t in ([p] if isinstance(p, int) else enc(p)))]
        mark = [i for ch in self.mark(ids) for i in enc(ch)]
        out = say("self", ["I have ", *mark, " before me.\n\n"])
        if m := re.search(r"WAIT (\d+)$", text): out += enc(" hm") * int(m[1])
        calls = re.search(r"CALL (\[\{.*\}\])$", text) if role == "user" else None
        again = [c.eom, c.start, *enc("assistant")]
        if calls:
            for q in json.loads(calls[1]): out += again + say(q["name"], [CALL.format(q["name"], "".join(ARG.format(k, value(v)) for k, v in q["arguments"].items()))])
        elif m := re.search(r"COUNT (\d+)$", text):
            yield from out + again + say("user", ["1"])
            out = []
            for i in range(2, int(m[1]) + 1): yield from enc(f" {i}")                                # (one by one: the wafer does not know its answer beforehand either)
        else: out += again + say("user", ["[", *mark, f"] {role}: {text[:300]}"])
        yield from out + [c.eot]
