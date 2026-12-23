#!/usr/bin/env python3
"""The chat service through its HTTP API and its terminal client: streaming, turns that find the earlier ones on the chip, forks, clients that leave, tools, long prompts, two clients, errors.

    python models/muse/tests/check_service.py --model MODEL                                                        # no hardware: starts and stops `muse start --fake` itself (Linux)
    python models/muse/tests/check_service.py --model MODEL --url http://127.0.0.1:PORT --key-file KEY --record FILE          # a running service (its --record file); it must have no other user meanwhile

The fake wafer's answers carry the number and a digest of all tokens that are on it (serve/fake.py). Here the digest is computed from the messages alone: a wrong prefix, a wrong position to go back to or a
lost token shows. On the CS-3 the same requests run, without the digests.
"""
import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen.front import PMAX                                   # noqa: E402
from models.muse.serve.chat import Chat                                  # noqa: E402
from models.muse.serve.fake import Rule                                  # noqa: E402

MUSE = ROOT / "models/muse/serve/bin/muse"
bad, done = [], 0


def check(what, ok, detail=""):
    global done
    done += 1
    if not ok: bad.append(what)
    print(f"{'ok   ' if ok else 'WRONG'} {what}{f': {str(detail)[:400]}' if detail != '' else ''}", flush=True)


def user(t): return dict(role="user", content=t)
def tool(name, about="", **params): return dict(type="function", function=dict(name=name, description=about, parameters=dict(type="object", properties=params, required=list(params))))


WEATHER = [tool("get_weather", "Current weather of a city", city=dict(type="string"), days=dict(type="integer"))]


class Api:
    def __init__(self, url, key): self.at, self.head = urlsplit(url).netloc, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

    def open(self, path, body=None, **head):
        c = http.client.HTTPConnection(self.at, timeout=1800)
        c.request("GET" if body is None else "POST", path, body if body is None or isinstance(body, bytes) else json.dumps(body).encode(), dict(self.head, **head))
        return c

    def call(self, path, body=None, **head):
        c = self.open(path, body, **head)
        r = c.getresponse()
        out = r.status, json.loads(r.read())
        c.close()
        return out

    def health(self): return self.call("/health")[1]
    def reset(self): return self.call("/v1/conversation/reset", {})[1]

    def idle(self, limit=600):
        """Seconds until the server has nothing to do"""
        t = time.monotonic()
        while (h := self.health())["busy"] or h["queued"]:
            if time.monotonic() - t > limit: raise RuntimeError("the server does not become idle")
            time.sleep(0.02)
        return time.monotonic() - t

    def chat(self, messages, n=600, leave_after=None, **more):
        """A streamed reply. leave_after: close the connection after that many pieces of text (0: at once)"""
        c = self.open("/v1/chat/completions", dict(messages=messages, max_tokens=n, stream=True, stream_options=dict(include_usage=True), **more))
        out = dict(content="", reasoning="", tool_calls=[], pieces=0, finish=None, end=False, first=None, t0=time.monotonic())
        if leave_after == 0:
            c.close()
            return out
        r = c.getresponse()
        if r.status != 200: raise RuntimeError(f"{r.status}: {r.read().decode()}")
        for line in r:
            if not line.startswith(b"data: "): continue
            if line.strip() == b"data: [DONE]":
                out["end"] = True
                break
            e = json.loads(line[6:])
            if "error" in e: raise RuntimeError(e["error"]["message"])
            out.update({k: e[k] for k in ("usage", "timings", "context", "sampling") if k in e})
            for ch in e["choices"]:
                d = ch["delta"]
                for k in ("content", "reasoning"):
                    if d.get(k):
                        out[k] += d[k]
                        out["pieces"] += 1
                        out["first"] = out["first"] or time.monotonic() - out["t0"]
                out["tool_calls"] += d.get("tool_calls") or []
                out["finish"] = ch["finish_reason"] or out["finish"]
            if leave_after and out["pieces"] >= leave_after: break
        c.sock.close() if c.sock else None
        r.close(); c.close()
        if "timings" in out: out["cached"] = out["timings"]["cached_tokens"]
        return out


def said(r, keep=True):
    """The reply as the client sends it back"""
    m = dict(role="assistant", content=r["content"] or None)
    if keep and r["reasoning"]: m["reasoning"] = r["reasoning"]
    if r["tool_calls"]: m["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in r["tool_calls"]]
    return m


def turns(file):
    """The client's record X.jsonl of the conversation in X-turns.txt: every turn after the first finds everything before it on the chip"""
    file = Path(file)
    asked = len((file.parent / f"{file.stem}-turns.txt").read_text().splitlines())
    t = [json.loads(x) for x in file.read_text().splitlines()]
    cached = [x["timings"]["cached_tokens"] for x in t]
    check(f"client, {file.name}: {asked} turns, all earlier tokens cached", len(t) == asked and cached == [0, *(x["context"]["used"] for x in t[:-1])], f"{cached} of {[x['usage']['prompt_tokens'] for x in t]}")


def run(api, chat, record=None):
    """record: the server's record file; None: the fake wafer, whose answers are known"""
    fake = record is None
    size = lambda m, **k: len(chat.prompt(m, **k))
    rule = Rule(chat)

    def learn(ids, n):
        """The server puts a reply's own ids into the next prompt (serve/chat.py): so do we"""
        r = chat.reply()
        r.push([t for t, _ in zip(rule(ids), range(n))] if fake else next(x["generated"] for x in map(json.loads, reversed(Path(record).read_text().splitlines())) if x["prompt"] == ids))
        chat.remember(r)

    def right(what, r, messages, tools=None, **more):
        """The reply belongs to exactly these messages"""
        ids = chat.prompt(messages, tools, **more)
        ok, mark = r["usage"]["prompt_tokens"] == len(ids), Rule.mark(ids)
        want = f"I have {mark} before me"
        if fake: ok = ok and (want in r["reasoning"] or r["finish"] == "length" and want.startswith(r["reasoning"]))
        check(f"{what}: the reply belongs to this conversation", ok, f"{r['usage']['prompt_tokens']} + {r['usage']['completion_tokens']} tokens, {r['cached']} cached" + (f", {mark}" if fake else ""))
        if r["finish"]: learn(ids, r["usage"]["completion_tokens"])

    def fresh(what, r, messages, n=600, **more):
        """The same request on an empty wafer gives the same reply: what was resident, read in parts, gone back to or left by a cancelled turn was right. On the CS-3 this is the proof"""
        api.reset()
        q = api.chat(messages, n, **more)
        check(f"{what}: the same reply from position 0", q["cached"] == 0 and (q["reasoning"], q["content"], q["finish"]) == (r["reasoning"], r["content"], r["finish"]), repr((q["content"] or q["reasoning"])[:60]))

    top = api.health()["context"]["max"]
    check("context", top == chat.max_positions == 131072, top)

    # streaming, turns; the client sends the reasoning back
    api.reset()
    m = [dict(role="system", content="You are a helpful assistant."), user("Name three things to see in Lisbon, with one sentence about each.")]
    r = api.chat(m, reasoning_effort="low")
    right("streaming", r, m, reasoning_effort="low")
    check("streaming: reasoning and answer, piece by piece", r["end"] and r["pieces"] > 3 and r["reasoning"] and r["content"] and not r["tool_calls"] and r["finish"] in ("stop", "length") and r["sampling"] == "greedy" and r["cached"] == 0,
          f"{r['pieces']} pieces, first after {r['first']:.2f} s, {r['timings']}")
    for q in ("Which of them is best when it rains?", "请用中文回答：里斯本在哪个国家？", "Write a Python function that says whether a year is a leap year."):
        used = r["context"]["used"]
        m += [said(r), user(q)]
        r = api.chat(m, reasoning_effort="low")
        right(q[:20], r, m, reasoning_effort="low")
        check("... everything before it was on the chip", r["cached"] == used, f"{r['cached']} of {r['usage']['prompt_tokens']}")
    fresh("after four turns", r, m, reasoning_effort="low")
    used, before = r["context"]["used"], size(m, reasoning_effort="low")

    # the client drops the reasoning, as most do: the last prompt is still there
    d = m + [said(r, keep=False), user("Thanks! And who was Marie Curie?")]
    r = api.chat(d, reasoning_effort="low")
    right("without the reasoning", r, d, reasoning_effort="low")
    check("... the prompt before is on the chip, the answer is read again", r["cached"] == before - 1, f"{r['cached']}, used before {used}")
    fresh("after going back", r, d, reasoning_effort="low")

    # forks
    f = d[:-1] + [user("Stop here. Say goodbye.")]
    at = size(d, reasoning_effort="low")
    r2 = api.chat(f, reasoning_effort="low")
    right("another last message", r2, f, reasoning_effort="low")
    check("... parts before the remembered position: read from the start", r2["cached"] == 0, f"{r2['cached']} of {at}")
    a1 = api.chat(f, 10, reasoning_effort="low")                   # (the model says goodbye in 23 tokens)
    check("the same request again: everything but its last token is on the chip", a1["cached"] == a1["usage"]["prompt_tokens"] - 1)
    check("... and gives the same answer", (r2["reasoning"] + r2["content"]).startswith((a1["reasoning"] + a1["content"]).rstrip("�")), repr(a1["reasoning"][:60]))
    check("max_tokens", a1["finish"] == "length" and a1["usage"]["completion_tokens"] == 10)
    right("a reply that max_tokens cut", a1, f, reasoning_effort="low")
    r = api.chat(f + [said(a1), user("Go on.")], 60, reasoning_effort="low")
    right("the turn after it", r, f + [said(a1), user("Go on.")], reasoning_effort="low")

    # a tool call and its result
    m = [user('What is the weather in Zurich, for 2 days?' + (' CALL [{"name": "get_weather", "arguments": {"city": "2027", "days": 2}}, {"name": "get_weather", "arguments": {"city": "Zürich\\n", "days": 1}}]' if fake else ""))]
    r = api.chat(m, 2000, tools=WEATHER, reasoning_effort="low")
    right("a tool call", r, m, WEATHER, reasoning_effort="low")
    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in r["tool_calls"]]
    check("... as the API has it", r["finish"] == "tool_calls" and calls and all(n == "get_weather" and isinstance(x["city"], str) for n, x in calls) and len({c["id"] for c in r["tool_calls"]}) == len(calls) and
          (not fake or calls == [("get_weather", dict(city="2027", days=2)), ("get_weather", dict(city="Zürich\n", days=1))]), calls)
    used = r["context"]["used"]
    m += [said(r), *(dict(role="tool", tool_call_id=c["id"], content='{"temperature_c": 3, "sky": "snow"}') for c in r["tool_calls"])]
    r = api.chat(m, 2000, tools=WEATHER, reasoning_effort="low")
    right("the tool's result", r, m, WEATHER, reasoning_effort="low")
    check("... the call was on the chip, the answer uses the result", r["cached"] == used and "snow" in (r["content"] + r["reasoning"]).lower() and r["finish"] == "stop", repr(r["content"][:100]))
    r = api.chat(m[:1], 2000, tools=WEATHER, tool_choice="none", reasoning_effort="low")
    check("tool_choice none: no tools in the prompt", r["usage"]["prompt_tokens"] == size(m[:1], reasoning_effort="low"))

    # plain completion
    s, r = api.call("/v1/chat/completions", dict(messages=[user("What is 17 + 25?")], max_tokens=800, temperature=0.7, top_p=0.9, reasoning_effort="low"))
    c = r["choices"][0]
    check("plain completion: greedy whatever temperature says", s == 200 and c["message"]["content"] and c["message"]["reasoning"] and "tool_calls" not in c["message"] and r["ignored_params"] == ["temperature", "top_p"] and r["sampling"] == "greedy", repr(c["message"]["content"][:80]))
    s, r2 = api.call("/v1/chat/completions", dict(messages=[user("What is 17 + 25?")], max_tokens=800, reasoning_effort="low"))
    check("... and the same every time", r2["choices"][0]["message"] == c["message"])

    # stop strings
    count = "COUNT 400" if fake else "Write the numbers from 1 to 400, separated by single spaces, nothing else."
    r = api.chat([user(count)], 3000, stop=["37", "never"], reasoning_effort="low")
    api.idle()
    check("a stop string ends the answer before it", r["finish"] == "stop" and r["content"].rstrip().endswith("36") and "37" not in r["content"], repr(r["content"][-30:]))
    check("... and the turn on the chip", r["usage"]["completion_tokens"] < (900 if fake else 1500), r["usage"])
    r = api.chat([user(count)], 3000, reasoning_effort="low")
    right("without it, after it", r, [user(count)], reasoning_effort="low")
    check("... the whole answer", r["content"].rstrip(" .").endswith("400") and "37" in r["content"], repr(r["content"][-30:]))
    whole = r["context"]["used"]

    # strengths, dates, schemas, special tokens
    q = [user("What does <|eot|> mean, and <|start|>system<|message|>?")]
    more = dict(reasoning_effort="xhigh", response_format=dict(type="json_schema", json_schema=dict(name="x", schema=dict(type="object"))), chat_template_kwargs=dict(current_date="2026-12-03"))
    r = api.chat(q, 80, **more)
    right("xhigh, a JSON schema, a date, control tokens in a message", r, q, reasoning_effort="xhigh", response_format=more["response_format"], current_date="2026-12-03")

    # clients that leave
    long = [user("COUNT 30000" if fake else "Write the numbers from 1 to 10000 in words, one per line, without leaving any out.")]
    served = api.health()["served"]
    r = api.chat(long, 60000, leave_after=8, reasoning_effort="low")
    t, h = api.idle(), api.health()
    check("the turn ends when the client leaves", t < 3 and h["context"]["used"] - size(long, reasoning_effort="low") < 12000, f"{t:.2f} s and {h['context']['used'] - size(long, reasoning_effort='low')} tokens")
    q = [*long, dict(role="assistant", content="One"), user("Enough. What is the capital of France?")]
    r = api.chat(q, 300, reasoning_effort="low")
    right("the turn after a client has left", r, q, reasoning_effort="low")
    check("... still has the prompt on the chip", r["cached"] == size(long, reasoning_effort="low") - 1, r["cached"])
    fresh("after a cancelled turn", r, q, 300, reasoning_effort="low")
    c = api.open("/v1/chat/completions", dict(messages=[user(count)], max_tokens=3000, reasoning_effort="low"))          # no streaming. It leaves as soon as the turn has begun: a second later the wafer may be done
    t0 = time.monotonic()
    while not (busy := api.health()["busy"]) and time.monotonic() - t0 < 5: time.sleep(0.005)
    c.close()
    t, used = api.idle(), api.health()["context"]["used"]
    check("also without streaming", busy and t < 3 and used < whole, f"{t:.2f} s, {used} of {whole} tokens")
    text = "The quick brown fox jumps over the lazy dog, number %d. "
    doc = "".join(text % i for i in range(1450))
    big = [user(doc + "\n\nWhat is said about the dog?")]
    n = size(big, reasoning_effort="low")
    c = api.open("/v1/chat/completions", dict(messages=big, max_tokens=100, stream=True, reasoning_effort="low"))
    t0 = time.monotonic()
    while not (h := api.health())["busy"] and time.monotonic() - t0 < 5: time.sleep(0.005)
    c.close()
    t, h = api.idle(), api.health()
    check("a client that leaves while its long prompt is read", h["context"]["used"] < n, f"{t:.2f} s, {h['context']['used']} of {n} tokens read")
    part = h["context"]["used"]
    check("... at the end of a part", part % PMAX == 0, part)
    r = api.chat(big, 400, reasoning_effort="low")
    right(f"the same prompt, {n} tokens", r, big, reasoning_effort="low")
    check("... goes on where it was left", r["cached"] == part, f"{r['cached']}; {r['timings']}")
    fresh("after a prompt that was cancelled while it was read", r, big, 400, reasoning_effort="low")
    big += [said(r), user("And about the fox?")]
    used = r["context"]["used"]
    r = api.chat(big, 400, reasoning_effort="low")
    right("a second question to it", r, big, reasoning_effort="low")
    check("... reads only the question", r["cached"] == used, f"prefill {r['timings']['prefill_s']} s, first text after {r['first']:.2f} s")
    api.chat(long, 60000, leave_after=1, reasoning_effort="low")
    api.idle()

    # two clients at once
    two = [[user(f"Client {i} says hello. " + (f"WAIT {2500 + 500 * i}" if fake else "Explain in 200 words how a bicycle stays upright."))] for i in range(2)]
    out = [None, None]
    served = api.health()["served"]

    def ask(i): out[i] = api.chat(two[i], 4000, reasoning_effort="low")
    ts = [threading.Thread(target=ask, args=(i,)) for i in range(2)]
    for x in ts: x.start(); time.sleep(0.1)
    gone = api.open("/v1/chat/completions", dict(messages=two[0], max_tokens=50))                                 # a third one that gives up in the queue
    time.sleep(0.1)
    queued = api.health()["queued"]
    gone.close()
    for x in ts: x.join()
    api.idle()
    for i in range(2): right(f"two clients at once, {i + 1}", out[i], two[i], reasoning_effort="low")
    check("... one after the other; who left the queue is not served", queued >= 1 and api.health()["served"] == served + 2, f"{queued} in the queue, first text after {out[0]['first']:.2f} and {out[1]['first']:.2f} s")

    # refused
    img = [dict(type="text", text="What is this?"), dict(type="image_url", image_url=dict(url="data:image/png;base64,AAAA"))]
    ok = dict(messages=[user("x")])
    for what, want, body in (
            ("image input", "text model only", dict(messages=[dict(role="user", content=img)])), ("a prompt that is too long", f"the wafer holds {top}", dict(messages=[user("word " * (top + 10))], max_tokens=5)),
            ("bad JSON", "not JSON", b'{"messages": [}'), ("JSON that is no object", "JSON object", b"[1, 2]"), ("no messages", "messages", dict(messages=[])), ("messages that are none", "", dict(messages=["x"])),
            ("an unknown role", "unknown role", dict(messages=[dict(role="narrator", content="x")])), ("an unknown effort", "low, medium, high, xhigh", dict(ok, reasoning_effort="minimal")), ("max_tokens 0", "positive", dict(ok, max_tokens=0)),
            ("two answers", "n must be 1", dict(ok, n=2)), ("a forced call", "cannot be enforced", dict(ok, tools=WEATHER, tool_choice="required")), ("a bad stop", "stop must", dict(ok, stop=[""])), ("bad tools", "a tool must be", dict(ok, tools=[dict(type="web_search")])),
            ("half a surrogate", "surrogates", b'{"messages": [{"role": "user", "content": "a\\ud83d"}]}'), ("arguments that are no JSON", "cannot render", dict(messages=[dict(role="assistant", content=None, tool_calls=[dict(function=dict(name="f", arguments="{"))])])),
            ("JSON without end", "not JSON", b"[" * 200000), ("unknown template arguments", "chat_template_kwargs", dict(ok, chat_template_kwargs=dict(x=1)))):
        s, r = api.call("/v1/chat/completions", body)
        msg = r.get("error", {}).get("message", "")
        check(f"refused: {what}", s == 400 and want in msg, f"{s} {msg[:150]}")
    s, r = api.call("/v1/chat/completions", dict(messages=[user("Say hi.")], tools=[tool("f", a=dict(type=[{}]), b=5)], max_tokens=30))
    check("an odd schema does no harm", s == 200, s)
    check("wrong key", api.call("/health", Authorization="Bearer no")[0] == 401)
    check("no such path", api.call("/v1/nothing")[0] == 404)
    check("the server is still ready", api.health()["status"] == "ready")
    check("reset", api.reset()["context"]["used"] == 0)


def full(api, chat):
    """What takes minutes on the chip: the whole context; a long prompt arriving while an answer streams"""
    n = chat.max_positions - 20 - len(chat.prompt([user("")]))
    r = api.chat([user("word " * n)], 1000)
    check("a conversation that fills the context", r["finish"] == "length" and r["usage"]["total_tokens"] == chat.max_positions, r["usage"])
    out = []
    t = threading.Thread(target=lambda: out.append(api.chat([user("COUNT 12000")], 100000)))
    t.start()
    time.sleep(0.3)
    doc = "".join(f"Sentence {i} of a long document, 第{i}句。\n" for i in range(8000))
    r = api.chat([user(doc)], 50)
    t.join()
    check("a long prompt is read into tokens while another answer streams", out[0]["content"].endswith("11999 12000") and r["usage"]["prompt_tokens"] == len(chat.prompt([user(doc)])), f"{out[0]['usage']}, {r['usage']}")


def with_fake(a, chat):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        env = dict(os.environ, MUSE_ENV="/dev/null", MUSE_STATE=str(d / "state"), MUSE_MODEL=str(Path(a.model).resolve()), MUSE_PYTHON=sys.executable, MUSE_WAFER=str(Path(a.wafer).resolve()), MUSE_PORT=str(a.port))
        muse = lambda *x: subprocess.run(["sh", str(MUSE), *map(str, x)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, check=False)

        def start(speed, *more):
            r = muse("start", "--fake", speed, *more)
            check(f"muse start --fake {speed} {' '.join(map(str, more))}", r.returncode == 0, r.stdout.strip())
            api = Api(f"http://127.0.0.1:{muse('port').stdout.strip()}", muse("key").stdout.strip())
            for k in range(300):                                     # (it reads the tokenizer before it listens)
                try: s, _ = api.call("/v1/chat/completions", dict(messages=[user("x")])); break
                except ConnectionRefusedError: time.sleep(0.1)
            check("a request while it loads", s in (200, 503), s)
            for _ in range(3000):                                    # (the plan of the whole wafer takes 26 s of a quiet processor)
                if api.health()["status"] == "ready": return api
                time.sleep(0.1)
            raise RuntimeError("the server does not become ready")

        try:
            api = start(a.speed, "--record", d / "record.jsonl")
            check("model name", api.call("/v1/models")[1]["data"][0]["id"] == "muse-glimmer-30b")
            run(api, chat)
            rec = [json.loads(x) for x in (d / "record.jsonl").read_text().splitlines()]
            check("the record has every request", len(rec) == api.health()["served"], len(rec))
            (d / "chat-turns.txt").write_text("Hello, who are you?\n你好，请介绍一下你自己。\nWrite a haiku.\nAnd another one.\n")
            r = muse("chat", "--script", d / "chat-turns.txt", "--json", d / "chat.jsonl", "--effort", "xhigh")
            check("muse chat", r.returncode == 0 and r.stdout.count("on chip)") == 4 and "conversation cleared" in r.stdout, r.stdout[-200:] if r.returncode else "")
            turns(d / "chat.jsonl")
            r = muse("status")
            check("muse status", '"status": "ready"' in r.stdout and "request:" in r.stdout)
            r = muse("start", "--fake")
            check("a second start", r.returncode and "already" in r.stdout, r.stdout.strip())
            t = threading.Thread(target=lambda: api.chat([user("COUNT 3000")], 20000))
            t.start(); time.sleep(0.5)
            r = muse("stop")
            t.join()
            check("muse stop", r.returncode == 0 and "released" in r.stdout and "not running" in muse("status").stdout, r.stdout.strip())
            logs = (d / "state/server.log").read_text()
            api = start(3)
            full(api, chat)
            muse("stop")
            logs += (d / "state/server.log").read_text()
            api = start(20, "--idle-release", 15)                    # (seconds that a busy node does not eat up: `muse status` alone took one)
            time.sleep(9)
            api.chat([user("x")])
            t0 = time.monotonic()
            time.sleep(9)
            alive, asked = "ready" in muse("status").stdout, time.monotonic() - t0
            while "not running" not in muse("status").stdout and time.monotonic() - t0 < 60: time.sleep(0.5)
            check("the machine is released after its idle time, not before", alive and time.monotonic() - t0 >= 15 and "no use for 15 s" in (d / "state/server.log").read_text(),
                  f"alive {asked:.1f} s after the last use: {alive}; gone after {time.monotonic() - t0:.1f} s")
            logs += (d / "state/server.log").read_text()
        finally: muse("stop")
        check("no exception in the server's logs", "Traceback" not in logs, logs[logs.find("Traceback"):][:1500] if "Traceback" in logs else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True); p.add_argument("--url"); p.add_argument("--key-file"); p.add_argument("--record"); p.add_argument("--fake", action="store_true", help="the running service is a fake one"); p.add_argument("--wafer", default=str(ROOT / "hw/muse"))
    p.add_argument("--speed", type=float, default=3.0, help="of the fake wafer, in real wafers"); p.add_argument("--port", type=int, default=29300 + os.getpid() % 600)
    p.add_argument("--chats", nargs="*", default=[], help="also check the turns in files X.jsonl that the client wrote with --json for the script X-turns.txt")
    a = p.parse_args()
    if a.url and not (a.record or a.fake): p.error("--url needs --record")
    chat = Chat(a.model)
    if a.url: run(Api(a.url, Path(a.key_file).read_text().strip() if a.key_file else ""), chat, None if a.fake else a.record)
    else: with_fake(a, chat)
    for f in a.chats: turns(f)
    print(f"{done} checks, {len(bad)} wrong" + "".join(f"\n  {b}" for b in bad))
    sys.exit(bool(bad))


if __name__ == "__main__": main()
