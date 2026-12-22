#!/usr/bin/env python3
"""Terminal chat with the CS-3 server: framework/serve/client.py with reasoning effort xhigh, and it sends the model's reasoning back with the conversation (Muse's chat template keeps
it; --forget-reasoning: not). One file, standard library only, Python 3.8+: copy it anywhere.

    python3 client.py --url http://127.0.0.1:PORT --key-file FILE
    python3 client.py --script turns.txt            # one user turn per line ("@FILE" sends that file's text), then exit

The reply streams as the wafer makes it, the model's reasoning dimmed. After each reply a table shows the tokens in and out (with the part
of the input that was on the chip already), the wafer's own times and speeds, the round trip, and the context left.
    /new   new conversation     /effort low|medium|high|xhigh   reasoning effort     /system TEXT   system prompt (from the next /new)
    /max N   tokens per reply   /quit, Ctrl-D, Ctrl-C     leave (the conversation is cleared on the chip, the server keeps running)
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


EFFORTS = ("low", "medium", "high", "xhigh")


class Server:
    def __init__(self, url, key):
        self.url, self.key = url.rstrip("/"), key

    def open(self, path, body=None):
        req = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})})
        try:
            return urllib.request.urlopen(req, timeout=1800)
        except urllib.error.HTTPError as e:
            try:
                raise SystemExit("server: " + json.loads(e.read())["error"]["message"]) from None
            except (ValueError, KeyError):
                raise SystemExit(f"server: {e}") from None
        except urllib.error.URLError as e:
            raise SystemExit(f"no server at {self.url}: {e.reason}") from None

    def call(self, path, body=None):
        with self.open(path, body) as r:
            return json.loads(r.read())

    def chat(self, body):
        with self.open("/v1/chat/completions", dict(body, stream=True, stream_options=dict(include_usage=True))) as r:
            for raw in r:
                line = raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("data: ") and line != "data: [DONE]":
                    yield json.loads(line[6:])


def table(last, usage, trip):
    t, c = last["timings"], last["context"]
    n, cached, out = usage["prompt_tokens"], t["cached_tokens"], usage["completion_tokens"]
    fed, total = n - cached, t["prefill_s"] + t["decode_s"]
    speed = lambda k, s: f"{k / s:,.0f}" if s else "-"
    inp = f"{n:,} ({cached:,} on chip)"
    rows = [("", "INPUT", "OUTPUT", "TOTAL"), ("Tokens", inp, f"{out:,}", f"{n + out:,}"),
            ("Wafer time (s)", f"{t['prefill_s']:.3f}", f"{t['decode_s']:.3f}", f"{total:.3f}"),
            ("Speed (tok/s)", speed(fed, t["prefill_s"]), speed(out - 1, t["decode_s"]), "")]
    w = [max(len(r[i]) for r in rows) for i in range(4)]
    text = "\n".join(f"{r[0]:<{w[0]}}  {r[1]:>{w[1]}}  {r[2]:>{w[2]}}  {r[3]:>{w[3]}}".rstrip() for r in rows)
    return f"{text}\nRound trip: {trip:.2f} s.  Context: {c['used']:,} of {c['max']:,} positions used, {c['left']:,} left"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("CSL_CHAT_URL", "http://127.0.0.1:8000"))
    p.add_argument("--key-file")
    p.add_argument("--script")
    p.add_argument("--effort", default="medium", choices=EFFORTS)
    p.add_argument("--system", default="")
    p.add_argument("--max", type=int, default=8192)
    p.add_argument("--forget-reasoning", action="store_true", help="send only the answers back, as most clients do: saves context, but the last answer is read again")
    p.add_argument("--json", help="append one JSON line per reply (messages, usage, timings) to this file")
    a = p.parse_args()
    s = Server(a.url, Path(a.key_file).read_text().strip() if a.key_file else os.environ.get("CSL_CHAT_KEY"))
    h = s.call("/health")
    if h["status"] != "ready":
        raise SystemExit(f"the server is {h['status']}: {h['message']}")
    s.call("/v1/conversation/reset", {})
    tty = sys.stdout.isatty()
    dim = (lambda t: f"\033[2m{t}\033[0m") if tty else (lambda t: t)
    print(f"{h['model']} on a CS-3, {h['context']['max']:,} positions. /quit to leave, /new for a new conversation.")
    turns = iter(Path(a.script).read_text().splitlines()) if a.script else None
    system, msgs = a.system, []

    def user():
        if turns is None:
            return input("\n> ")
        line = next(turns)
        print(f"\n> {line[:300]}")
        return Path(line[1:]).read_text() if line.startswith("@") else line

    try:
        while True:
            try:
                line = user().strip()
            except (EOFError, StopIteration):
                break
            word, _, rest = line.partition(" ")
            if not line:
                continue
            if word in ("/quit", "/exit"):
                break
            if word == "/new":
                s.call("/v1/conversation/reset", {})
                msgs = []
            elif word == "/system":
                system = rest
            elif word == "/max" and rest.isdigit():
                a.max = int(rest)
            elif word == "/effort" and rest in EFFORTS:
                a.effort = rest
            elif word.startswith("/") and turns is None:
                print("commands: /new /effort low|medium|high|xhigh /system TEXT /max N /quit")
            else:
                if not msgs and system:
                    msgs.append(dict(role="system", content=system))
                msgs.append(dict(role="user", content=line))
                t0, text, last, usage, mode, thought = time.time(), "", None, None, None, ""
                for c in s.chat(dict(messages=msgs, max_tokens=a.max, reasoning_effort=a.effort)):
                    if "error" in c:
                        raise SystemExit("server: " + c["error"]["message"])
                    usage = c.get("usage") or usage
                    last = c if "timings" in c else last
                    for ch in c["choices"]:
                        for kind in ("reasoning", "content"):
                            d = ch["delta"].get(kind)
                            if d:
                                if mode not in (None, kind):
                                    print("\n")
                                mode = kind
                                print(dim(d) if kind == "reasoning" else d, end="", flush=True)
                                text += d if kind == "content" else ""
                                thought += d if kind == "reasoning" else ""
                msgs.append(dict(role="assistant", content=text, **({} if a.forget_reasoning or not thought else dict(reasoning=thought))))
                print("\n\n" + dim(table(last, usage, time.time() - t0)))
                if a.json:
                    with open(a.json, "a", encoding="utf-8") as f:
                        f.write(json.dumps(dict(messages=msgs, usage=usage, timings=last["timings"], context=last["context"]), ensure_ascii=False) + "\n")
    except KeyboardInterrupt:
        print()
    s.call("/v1/conversation/reset", {})
    print("conversation cleared on the chip; the server keeps running")


if __name__ == "__main__":
    main()
