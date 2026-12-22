#!/usr/bin/env python3
"""The OpenAI-compatible server of models/qwen4/serve/main.py with its stub engine, over HTTP, without hardware
(standard library and numpy only).

    python3 models/qwen4/tests/check_serve.py --model MODEL --data DIR

The stub answers with, in turn: a recorded reply without reasoning (DIR/cpu/own/chinese_history.json), the same
again, a reply with reasoning and a tool call (rendered here from an assistant message). Requests: a plain
completion; the next turn of that conversation (it must continue the tokens on the "wafer": cached = all but the new
ones); a streamed completion with tools (reasoning deltas, a tool call, usage); health, models, reset, refusals.
Before that, the wafer's engine (host/service.py) under the Session as main.py joins them, with a fake driver in
place of gen/strip.Host. Exit status 0 if all is as expected.
"""
import argparse
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.serve.chat import Chat                                        # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "zip": {"type": "string"},
    "days": {"type": "integer"}}}}}]


def http(port, path, body=None, key=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None
        else json.dumps(body).encode(), method="GET" if body is None else "POST",
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, r.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()


def events(text):
    return [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]


class FakeDriver:
    """the driver as gen/strip.Host shows it to host/service.Engine: a turn's tokens appear over several polls; feeds,
    prompts and cuts are noted"""

    def __init__(self, reply): self.reply, self.clock, self.turns = reply, 1000, []

    def start_turn(self, prompt, max_new, stops=(248046, 248044), guesses=0, gap=0):
        out = []
        for x in self.reply:
            out.append(x)
            if x in stops or len(out) >= max_new: break
        self.out, self.polls, self.start, self.cut, self.max_new = out, 0, self.clock, None, max_new
        self.turns.append(dict(prompt=list(prompt), max_new=max_new, guesses=guesses, gap=gap))
        self.clock += 45_000 * len(prompt) + 1_000_000 * len(out)

    def counters(self):
        self.polls += 1
        n = min(len(self.out), 3 * self.polls)
        if self.cut is not None: n = self.out_n = min(len(self.out), self.cut)
        return dict(generated=n, done=int(n >= len(self.out) or self.cut is not None), start=self.start,
            fed_guesses=2 * n, right=n, why=2 if len(self.out) >= self.max_new else 1)

    def allow(self, n): self.max_new = n

    def read_log(self, n):
        import numpy as np
        return np.array([[x, (self.start + 500_000 + 1_060_000 * i) & 0xFFFFFFFF] for i, x in enumerate(self.out[:n])],
            np.uint32)

    def end_soon(self): self.cut = 3 * self.polls + 1


def engine_under_session(chat, rec):
    """host/service.Engine (the wafer's) under framework/serve/session.Session, as main.py puts them together, with a
    fake driver"""
    import numpy as np
    from framework.serve.session import Session
    from models.qwen4.gen.strip import PMAX
    from models.qwen4.host.service import Engine
    from models.qwen4.serve import main as M
    d = FakeDriver(rec["generated"])
    w = type("W", (), dict(vocab=d, PACE=45_000, new_conversation=lambda self: d.turns.append("new")))()
    e = Engine(w, 7)
    s = Session(e, M.STOPS, M.CLOCK)
    s.reset()
    long = list(rec["prompt"][:-3]) + [int(x) for x in np.random.default_rng(1).integers(0, 200_000, PMAX
        + 900)] + list(rec["prompt"][-3:])
    got = []
    info = s.generate(long, 1000, on_tokens=got.extend)
    parts = [t for t in d.turns if t != "new"]
    ok = (info.tokens == rec["generated"] and got == rec["generated"] and info.finish == "stop" and info.cached == 0
        and info.positions == len(long) + len(rec["generated"]) - 1
        and [len(t["prompt"]) for t in parts] == [PMAX, len(long) - PMAX] and parts[0]["max_new"] == 1
        and parts[-1]["guesses"] == 7 and all(t["gap"] == 45_000 for t in parts)
        and info.guesses == (2 * len(got), len(got)))
    r = chat.reply(long)
    r.push(info.tokens)
    nxt = chat.own_tokens(s.resident, long + rec["generated"]
        + chat.encode([("\n", True), ("<|im_start|>user\nok<|im_end|>\n<|im_start|>assistant\n<think></think>", True)]))
    info2 = s.generate(nxt, 1000)
    ok &= info2.cached == len(long) + len(rec["generated"]) - 1 and d.turns[-1]["prompt"][0] == 248046
    k = len(d.turns)
    info3 = s.generate(nxt[:50], 1000, cancelled=lambda: True)
    ok &= d.turns[k] == "new" and info3.finish == "cancelled" and len(info3.tokens) < len(rec["generated"])
    return ok, (info, info2, info3, [len(t["prompt"]) if t != "new" else t for t in d.turns])


class RingDriver:
    """the driver's token log as it is, a ring of LMAX tokens, in front of a host that looks seldom: before the n-th
    look the driver would make burst[n] tokens (the last number stays), and makes as many as the turn's limit lets it.
    A turn goes on behind the last token of the one before, which it must be given first. none: the token of `reply`
    that stands for logits that are no numbers. slow: the end of a turn shows one look later than its last token, as it
    can on the wafer, where the driver counts first."""

    def __init__(self, reply, burst, none=None, slow=False):
        self.reply, self.burst, self.made, self.turns, self.none = reply, list(burst), 0, [], none
        self.slow, self.shown = slow, 0

    def start_turn(self, prompt, max_new, stops=(), guesses=0, gap=0):
        import numpy as np
        from models.qwen4.gen.strip import LMAX
        self.turns.append(list(prompt))
        self.limit, self.stops, self.n, self.why, self.log = max_new, stops, 0, 0, np.zeros((LMAX, 2), np.uint32)

    def allow(self, n): self.limit = n
    def end_soon(self): self.limit = 1

    def counters(self):
        for _ in range(self.burst.pop(0) if len(self.burst) > 1 else self.burst[0]):
            if self.why: break
            x = self.reply[self.made]
            self.log[self.n % len(self.log)] = x, 1_000 * self.made
            self.n, self.made = self.n + 1, self.made + 1
            self.why = 4 if x == self.none else 1 if x in self.stops else 2 if self.n >= self.limit else 0
        why, self.shown = 0 if self.slow and self.shown != self.n else self.why, self.n
        return dict(generated=self.n, done=int(why > 0), start=0, fed_guesses=2 * self.n, right=self.n, why=why)

    def read_log(self, n): return self.log[:n].copy()


def late_host():
    """a long reply and a host that is held up while the driver could fill its log more than twice: no token is lost or
    taken for another; the driver stops at the limit and the reply goes on in another turn of the driver"""
    from models.qwen4.gen.strip import LMAX
    from models.qwen4.host.service import Engine
    reply = [100 + i for i in range(5 * LMAX)] + [7]
    came = []
    for burst, turns in (([300], 1), ([10, 5 * LMAX, 40], 2), ([5 * LMAX], 6)):
        for limit, slow in ((len(reply), False), (3 * LMAX + 17, False), (len(reply), True)):
            d, got = RingDriver(reply, burst, slow=slow), []
            e = Engine(type("W", (), dict(vocab=d, PACE=0))(), 7)
            toks, tsc, _ = e.turn([1, 2, 3], limit, (7,), on_tokens=got.extend)
            came.append((toks == reply[:limit] and got == toks and len(tsc) == len(toks) and d.turns[0] == [1, 2, 3]
                and all(len(t) == 1 and t[0] in reply for t in d.turns[1:]) and e.guesses == (2 * len(toks), len(toks))
                and (len(d.turns) == turns or limit < len(reply)), len(toks), len(d.turns)))
    return all(x[0] for x in came), came


def no_numbers():
    """the logits stop being numbers: the reply has the tokens before that, and the engine says so"""
    from models.qwen4.host.service import Engine
    came = []
    cases = ([5, 6, 8, 99], [4], [5, 6, 8]), ([5, 6, 8, 99], [1], [5, 6, 8]), ([99], [1], [99])
    for slow, (reply, burst, right) in [(s, c) for s in (False, True) for c in cases]:
        got = []
        e = Engine(type("W", (), dict(vocab=RingDriver(reply, burst, 99, slow), PACE=0))(), 7)
        toks, tsc, _ = e.turn([1, 2, 3], 100, (7,), on_tokens=got.extend)
        came.append((toks == got == right and len(tsc) == len(toks) and not e.finite, toks))
    return all(x[0] for x in came), came


def stalled_turns_end(rec):
    """a driver whose counters stop changing, while a prompt is read and in the middle of a reply: the engine raises
    Stall soon after its limit, and not before"""
    from models.qwen4.host.service import Engine, Stall
    came = []
    for tokens in (0, 2):
        d = FakeDriver(rec["generated"])
        d.counters = lambda: dict(generated=tokens, done=0, start=d.start, fed_guesses=0, right=0)
        e = Engine(type("W", (), dict(vocab=d, PACE=0))(), 7, stall=0.3)
        t = time.monotonic()
        try: e.turn([1, 2, 3], 100) if tokens else e.feed([1, 2, 3])
        except Stall as x: came.append((x.args[0]["generated"] == tokens, 0.3 <= time.monotonic() - t < 3))
    return came == [(True, True)] * 2, came


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    chat, bad = Chat(a.model), []
    check = lambda name, ok, note="": (print(f"{'ok   ' if ok else 'WRONG'} {name}{': ' + str(note) if note and not ok else ''}",
        flush=True), ok or bad.append(name))
    rec = json.loads((Path(a.data) / "cpu/own/chinese_history.json").read_text())
    check("the wafer's engine (host/service.py) under the Session as main.py joins them, with a fake driver: a prompt longer than one part, streamed tokens, the next turn "
        "continues, a cancelled turn on a new conversation", *engine_under_session(chat, rec))
    check("a wafer that makes no progress: the turn ends with Stall", *stalled_turns_end(rec))
    check("a host that reads late: every token of a long reply", *late_host())
    check("logits that are no numbers: the reply ends before them", *no_numbers())
    call = dict(role="assistant", reasoning="The user wants the weather. I call the tool.", content="",
        tool_calls=[dict(id="c1", type="function", function=dict(name="get_weather",
        arguments={"city": "Bern", "zip": "3011", "days": 2}))])
    # the history's turn, without the next generation prompt
    segs = chat.segments([dict(role="user", content="q"), call], TOOLS, "high")[:-2]
    ids = chat.encode(segs)
    at = len(ids) - 1 - ids[::-1].index(chat.think_o)
    tool_reply = ids[at + 1:-1]  # after <think>, up to <|im_end|>
    with tempfile.TemporaryDirectory() as d:
        for i, g in enumerate((rec["generated"], rec["generated"], tool_reply)):
            (Path(d) / f"{i}.json").write_text(json.dumps(dict(generated=g)))
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        key = "test-key"
        (Path(d) / "key").write_text(key)
        srv = subprocess.Popen([sys.executable, str(ROOT / "models/qwen4/serve/main.py"), "--model", a.model, "--stub",
            d, "--port", str(port), "--key-file", str(Path(d) / "key")], stderr=subprocess.PIPE, text=True)
        try:
            for _ in range(200):
                try:
                    if json.loads(http(port, "/health", key=key)[1]).get("status") == "ready": break
                except (OSError, ValueError): pass
                time.sleep(0.1)
            check("health: ready", json.loads(http(port, "/health", key=key)[1])["status"] == "ready")
            check("no key: 401", http(port, "/v1/models")[0] == 401)
            check("models", json.loads(http(port, "/v1/models", key=key)[1])["data"][0]["id"] == "qwen4-35b-a3b")
            check("an image: 400", http(port, "/v1/chat/completions",
                dict(messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="x"))])]),
                key)[0] == 400)
            check("an unknown effort: 400", http(port, "/v1/chat/completions",
                dict(messages=[dict(role="user", content="x")], reasoning_effort="extreme"), key)[0] == 400)

            q1 = [dict(role="user", content="请用中文简要介绍一下丝绸之路的历史意义，并列出三个重要城市。")]
            st, txt = http(port, "/v1/chat/completions", dict(messages=q1, reasoning_effort="none", max_tokens=1000),
                key)
            r1 = json.loads(txt)
            want = chat.reply(chat.prompt(q1, reasoning_effort="off"))
            want.push(rec["generated"])
            m1 = r1["choices"][0]["message"]
            check("completion: the recorded reply's text, finish stop, usage", st == 200
                and m1["content"] == want.text("final") and r1["choices"][0]["finish_reason"] == "stop"
                and r1["usage"]["completion_tokens"] == len(rec["generated"])
                and r1["usage"]["prompt_tokens"] == len(rec["prompt"]), txt[:300])
            q2 = q1 + [dict(role="assistant", content=m1["content"], reasoning=m1.get("reasoning", "")),
                dict(role="user", content="谢谢。用一句话总结？")]
            st, txt = http(port, "/v1/chat/completions", dict(messages=q2, reasoning_effort="none", max_tokens=1000,
                stream=True, stream_options=dict(include_usage=True)), key)
            ev = events(txt)
            usage = next(e["usage"] for e in ev if e.get("usage"))
            held = len(rec["prompt"]) + len(rec["generated"]) - 1
            last = next(e for e in ev if e.get("choices") and e["choices"][0].get("finish_reason"))
            check("next turn: the wafer's tokens stay (cached = prompt and reply but its last token), though the model's reply is not canonical BPE",
                usage["prompt_tokens_details"]["cached_tokens"] == held and last["timings"]["cached_tokens"] == held,
                usage)

            st, txt = http(port, "/v1/chat/completions", dict(messages=[dict(role="user",
                content="Weather in Bern for two days?")], tools=TOOLS, reasoning_effort="high", stream=True), key)
            ev = events(txt)
            reasoning = "".join(e["choices"][0]["delta"].get("reasoning", "") for e in ev if e.get("choices"))
            content = "".join(e["choices"][0]["delta"].get("content", "") for e in ev if e.get("choices"))
            calls = [c for e in ev if e.get("choices") for c in e["choices"][0]["delta"].get("tool_calls", [])]
            fin = [e["choices"][0]["finish_reason"] for e in ev if e.get("choices")
                and e["choices"][0].get("finish_reason")]
            check("stream with tools: reasoning deltas, one call with typed arguments (zip stays a string), finish tool_calls",
                reasoning == call["reasoning"] and content == "" and len(calls) == 1
                and calls[0]["function"]["name"] == "get_weather"
                and json.loads(calls[0]["function"]["arguments"]) == {"city": "Bern", "zip": "3011", "days": 2}
                and fin == ["tool_calls"], txt[-600:])
            st, txt = http(port, "/v1/conversation/reset", {}, key)
            check("reset", st == 200 and json.loads(txt)["context"]["used"] == 0, txt)
            st, txt = http(port, "/v1/chat/completions", dict(messages=q1, reasoning_effort="none", max_tokens=5), key)
            r = json.loads(txt)
            check("max_tokens: cut, finish length", r["usage"]["completion_tokens"] == 5
                and r["choices"][0]["finish_reason"] == "length"
                and r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, txt[:300])
        finally:
            srv.terminate()
            try: err = srv.communicate(timeout=20)[1]
            except subprocess.TimeoutExpired:
                srv.kill()
                err = srv.communicate()[1]
        check("the server ended cleanly", srv.returncode == 0, err[-800:])
    print("ALL AS EXPECTED" if not bad else f"{len(bad)} NOT AS EXPECTED")
    sys.exit(bool(bad))
