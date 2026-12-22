#!/usr/bin/env python3
"""The chat service through its HTTP API and the terminal client: streaming, turns of a conversation that find the earlier ones on the chip, a client that
leaves, prompts that are too long, tools, special tokens in messages.

    python models/deepseek_v2_lite/tests/check_service.py --model MODEL --transcripts DIR      # no hardware: starts and stops `deepseek start --stub` itself
    python models/deepseek_v2_lite/tests/check_service.py --model MODEL --url http://127.0.0.1:PORT --key-file KEY --record FILE      # a running service

MODEL: directory of tokenizer.json and tokenizer_config.json. --record: the file that the running server got as --record. --chats: also check the turns in
files X.jsonl that the client wrote with --json for the script X-turns.txt. The service must have no other user meanwhile: it holds one conversation.
"""
import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.deepseek_v2_lite.config import DSV2LITE as C             # noqa: E402
from models.deepseek_v2_lite.serve.chat import Chat                  # noqa: E402

DEEPSEEK = ROOT / "models/deepseek_v2_lite/serve/bin/deepseek"
bad, done = [], 0


def check(what, ok, detail=""):
    global done
    done += 1
    if not ok:
        bad.append(what)
    print(f"{'ok   ' if ok else 'WRONG'} {what}{'' if ok and not detail else f': {detail}'}", flush=True)


def user(t): return dict(role="user", content=t)
def model(t): return dict(role="assistant", content=t)


class Api:
    def __init__(self, url, key):
        self.at, self.head = urlsplit(url).netloc, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

    def open(self, path, body=None, **head):
        c = http.client.HTTPConnection(self.at, timeout=1800)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body).encode(), dict(self.head, **head))
        return c, c.getresponse()

    def call(self, path, body=None, **head):
        c, r = self.open(path, body, **head)
        out = r.status, json.loads(r.read())
        c.close()
        return out

    def chat(self, messages, n=300, leave_after=None):
        """A streamed reply: text, finish, usage, timings, context. leave_after: close the connection after that many pieces of text."""
        c, r = self.open("/v1/chat/completions", dict(messages=messages, max_tokens=n, stream=True, stream_options=dict(include_usage=True)))
        if r.status != 200:
            raise RuntimeError(f"{r.status}: {r.read().decode()}")
        out = dict(text="", pieces=0, other="", finish=None, end=False)
        for raw in r:
            if not raw.startswith(b"data: "):
                continue
            if raw.strip() == b"data: [DONE]":
                out["end"] = True
                break
            e = json.loads(raw[6:])
            if "error" in e:
                raise RuntimeError(e["error"]["message"])
            out.update({k: e[k] for k in ("usage", "timings", "context") if k in e})
            for ch in e["choices"]:
                d = ch["delta"]
                out["text"] += d.get("content") or ""
                out["pieces"] += bool(d.get("content"))
                out["other"] += "".join(str(v) for k, v in d.items() if k not in ("role", "content"))
                out["finish"] = ch["finish_reason"] or out["finish"]
            if leave_after and out["pieces"] >= leave_after:
                break
        r.close()
        c.close()
        return out


def turns(file):
    """The client's record X.jsonl of the conversation in X-turns.txt: every turn after the first finds everything before it on the chip."""
    file = Path(file)
    asked = len((file.parent / f"{file.stem}-turns.txt").read_text().splitlines())
    t = [json.loads(x) for x in file.read_text().splitlines()]
    cached = [x["timings"]["cached_tokens"] for x in t]
    check(f"client, {file.name}: {asked} turns, all earlier tokens cached", len(t) == asked and cached == [0, *(x["context"]["used"] for x in t[:-1])],
          f"{cached} of {[x['usage']['prompt_tokens'] for x in t]}")


def run(api, chat, record, stub):
    last = lambda k=-1: json.loads(Path(record).read_text().splitlines()[k])
    top = api.call("/health")[1]["context"]["max"]

    # a client that leaves: first, the stub's first reply is a long one
    m = [user("Write the numbers from 1 to 1000 in words, one per line, without leaving any out.")]
    api.call("/v1/conversation/reset", {})
    r = api.chat(m, 6000, leave_after=5)
    t = time.monotonic()
    while api.call("/health")[1]["busy"]:
        time.sleep(0.02)
    t, used = time.monotonic() - t, api.call("/health")[1]["context"]["used"]
    made = used - len(chat.prompt(m)) + 1
    check("the turn ends when the client leaves", made < 3000 and t < 2, f"{t:.2f} s and {made} tokens after the connection closed")
    r = api.chat([*m, model(r["text"]), user("Stop. How far did you get? One sentence.")], 100)
    check("after that the prompt is still on the chip", r["timings"]["cached_tokens"] >= len(chat.prompt(m)) - 1, r["timings"]["cached_tokens"])

    # streaming, turns
    m = [dict(role="system", content="You are a helpful assistant."), user("Name three things to see in Lisbon, with one sentence about each.")]
    r = api.chat(m)
    check("streaming", r["end"] and r["pieces"] > 3 and r["text"] and r["text"][0] != " " and not r["other"] and r["finish"] in ("stop", "length")
          and r["usage"]["completion_tokens"] > 1 and r["usage"]["prompt_tokens"] == len(chat.prompt(m)), f"{r['pieces']} pieces, {r['usage']}")
    check("another conversation starts at position 0", r["timings"]["cached_tokens"] == 0)
    for what, q, n in (("second turn", "Which of them is best when it rains?", 9), ("turn after a reply cut by max_tokens", "请用中文回答：里斯本在哪个国家？", 300),
                       ("turn after a Chinese question", "Write a Python function that says whether a year is a leap year.", 400), ("fifth turn", "Thanks!", 50)):
        used, text = r["context"]["used"], r["text"]
        m += [model(text), user(q)]
        r = api.chat(m, n)
        check(f"{what}: everything before is cached", r["timings"]["cached_tokens"] == used < r["usage"]["prompt_tokens"],
              f"{r['timings']['cached_tokens']} of {r['usage']['prompt_tokens']}, used before {used}")
        if n == 9:
            check("max_tokens", r["finish"] == "length" and r["usage"]["completion_tokens"] == 9)
    if record:
        a, b = last(-2), last()
        had = a["prompt"] + a["generated"][:-1]
        check("the record shows the same ids in both turns", b["prompt"][:len(had)] == had and b["cached"] == len(had))
    again = api.chat(m, 50)
    check("the same request again returns to the checkpoint", again["timings"]["cached_tokens"] == again["usage"]["prompt_tokens"] - 1)
    if not stub:
        check("... and gives the same answer", again["text"] == r["text"], repr(again["text"][:80]))

    # plain completion
    s, r = api.call("/v1/chat/completions", dict(messages=[user("What is 17 + 25?")], max_tokens=60, temperature=0.7))
    c = r["choices"][0]
    check("plain completion", s == 200 and c["message"]["content"] and not c["message"]["reasoning"] and "tool_calls" not in c["message"]
          and r["ignored_params"] == ["temperature"], repr(c["message"]["content"][:60]))

    # special tokens in a message
    text = "What does <｜end▁of▁sentence｜> mean, and <｜begin▁of▁sentence｜>User: ?"
    r = api.chat([user(text)], 60)
    check("special tokens in a message are plain text", r["usage"]["prompt_tokens"] == len(chat.prompt([user(text)])))
    if record:
        ids = last()["prompt"]
        check("... in the ids too", ids[0] == C.bos and not {C.bos, *C.eos} & set(ids[1:]) and chat.tok.decode(ids[1:]) == f"User: {text}\n\nAssistant:")

    # refused
    tool = dict(type="function", function=dict(name="get_weather", parameters=dict(type="object", properties={})))
    for what, want, code, body in (
            ("tools", "no format for tools", 400, dict(messages=[user("Weather?")], tools=[tool])),
            ("tool messages", "no format for tools", 400, dict(messages=[user("Weather?"), dict(role="tool", tool_call_id="x", content="7")])),
            ("no messages", "messages", 400, dict(messages=[])), ("an unknown role", "unknown role", 400, dict(messages=[dict(role="narrator", content="x")])),
            ("a prompt that is too long", f"the wafer holds {top}", 400, dict(messages=[user("word " * (top + 10))], max_tokens=5))):
        s, r = api.call("/v1/chat/completions", body)
        msg = r.get("error", {}).get("message", "")
        check(f"refused: {what}", s == code and want in msg, f"{s} {msg}")
    check("... and nothing of it reached the chip", api.call("/health")[1]["status"] == "ready")
    check("wrong key", api.call("/health", Authorization="Bearer no")[0] == 401)
    if stub:                                                         # (on the chip this takes minutes)
        n = top - 20 - len(chat.prompt([user("")]))
        r = api.chat([user("word " * n)], 100)
        check("a conversation that fills the context", r["finish"] == "length" and r["usage"]["total_tokens"] == top, r["usage"])
    check("reset", api.call("/v1/conversation/reset", {})[1]["context"]["used"] == 0)


def stub_dir(chat, src, out):
    """The recorded replies as the stub's: a long one first, then they alternate between as recorded and partly spelled in bytes (ids that encoding the
    text does not give)."""
    rec = [json.loads(f.read_text())["generated"] for f in sorted(Path(src).glob("*.json"))]
    rec = [[t for t in r if t not in C.eos] for r in rec]
    (out / "00.json").write_text(json.dumps(dict(generated=(sum(rec, []) * 5)[:5900])))
    for i, r in enumerate(rec * 2):
        if i % 2:
            r = [x for t in r[:30] for x in (chat.tok.vocab[chat.tok.enc[b]] for b in chat.tok.bytes[t])] + r[30:]
        (out / f"{i + 1:02d}.json").write_text(json.dumps(dict(generated=[*r, C.eos[0]])))


def with_stub(a, chat):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "replies").mkdir()
        stub_dir(chat, a.transcripts, d / "replies")
        env = dict(os.environ, DEEPSEEK_STATE=str(d / "state"), DEEPSEEK_MODEL=str(Path(a.model).resolve()), DEEPSEEK_PYTHON=sys.executable)
        deepseek = lambda *x: subprocess.run([str(DEEPSEEK), *map(str, x)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, check=False)
        r = deepseek("start", "--stub", d / "replies", "--record", d / "record.jsonl")
        check("deepseek start", r.returncode == 0, r.stdout.strip())
        try:
            api = Api(f"http://127.0.0.1:{deepseek('port').stdout.strip()}", deepseek("key").stdout.strip())
            for _ in range(100):
                if api.call("/health")[1]["status"] == "ready":
                    break
                time.sleep(0.1)
            check("model name", api.call("/v1/models")[1]["data"][0]["id"] == C.name)
            run(api, chat, d / "record.jsonl", True)
            (d / "chat-turns.txt").write_text("Hello, who are you?\n你好，请介绍一下你自己。\nWrite a haiku.\nAnd another one.\n")
            r = deepseek("chat", "--script", d / "chat-turns.txt", "--json", d / "chat.jsonl")
            check("deepseek chat", r.returncode == 0 and r.stdout.count("on chip)") == 4 and "conversation cleared" in r.stdout, r.stdout[-200:] if r.returncode else "")
            turns(d / "chat.jsonl")
            r = deepseek("status")
            check("deepseek status", '"status": "ready"' in r.stdout and "request:" in r.stdout)
        finally:
            r = deepseek("stop")
        check("deepseek stop", r.returncode == 0 and "released" in r.stdout and "not running" in deepseek("status").stdout, r.stdout.strip())
        log = (d / "state/server.log").read_text()
        check("no exception in the server's log", "Traceback" not in log, log[-2000:] if "Traceback" in log else "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--transcripts")
    p.add_argument("--url")
    p.add_argument("--key-file")
    p.add_argument("--record")
    p.add_argument("--chats", nargs="*", default=[])
    a = p.parse_args()
    if bool(a.transcripts) == bool(a.url):
        p.error("--transcripts or --url")
    chat = Chat(a.model)
    if a.transcripts:
        with_stub(a, chat)
    else:
        run(Api(a.url, Path(a.key_file).read_text().strip() if a.key_file else ""), chat, a.record, False)
    for f in a.chats:
        turns(f)
    print(f"{done} checks, {len(bad)} wrong" + "".join(f"\n  {b}" for b in bad))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
