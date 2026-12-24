#!/usr/bin/env python3
"""The chat service through its HTTP API and the terminal client: both channels, turns that find the earlier ones on the chip or go back to the checkpoint, a client that leaves, two requests at once, a full context, tools.

    python models/inkling2_mini/tests/check_service.py --model MODEL --transcripts $PWD/models/inkling2_mini/tests/texts            # no hardware: starts and stops `inkling start --stub` itself
    python models/inkling2_mini/tests/check_service.py --model MODEL --url http://127.0.0.1:PORT --key-file KEY --record FILE       # a running service; FILE: what it got as --record. It takes images: --pictures

The service must have no other user meanwhile: it holds one conversation.
"""
import argparse
import base64
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.inkling2_mini import images                                 # noqa: E402
from models.inkling2_mini.encoder import OnWafer                       # noqa: E402
from models.inkling2_mini.host import engine                           # noqa: E402
from models.inkling2_mini.serve.chat import Chat, dumps                # noqa: E402
from models.inkling2_mini.serve.main import NAME                       # noqa: E402
from models.inkling2_mini.serve.stub import StubStrip                  # noqa: E402
from models.inkling2_mini.vit.shape import INKLING                     # noqa: E402

BIN, HELD = ROOT / "models/inkling2_mini/serve/bin/inkling", 12000      # positions of the stand-in
bad, done = [], 0


def check(what, ok, detail=""):
    global done
    done += 1
    if not ok: bad.append(what)
    print(f"{'ok   ' if ok else 'WRONG'} {what}{'' if ok and not detail else f': {detail}'}", flush=True)


def user(t): return dict(role="user", content=t)
def model(r, thinking=True): return dict(role="assistant", content=r["content"], **(dict(reasoning=r["reasoning"]) if thinking else {}))


class Api:
    def __init__(self, url, key): self.at, self.head = urlsplit(url).netloc, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}

    def open(self, path, body=None, **head):
        c = http.client.HTTPConnection(self.at, timeout=1800)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body).encode(), dict(self.head, **head))
        return c, c.getresponse()

    def call(self, path, body=None, **head):
        c, r = self.open(path, body, **head)
        out = r.status, json.loads(r.read())
        c.close()
        return out

    def chat(self, messages, n=2000, leave_after=None, **more):
        """A streamed reply: both texts, calls, finish, usage, timings, context. leave_after: close the connection after that many pieces of text."""
        c, r = self.open("/v1/chat/completions", dict(messages=messages, max_tokens=n, stream=True, stream_options=dict(include_usage=True), **more))
        if r.status != 200: raise RuntimeError(f"{r.status}: {r.read().decode()}")
        out = dict(content="", reasoning="", pieces=0, order="", calls=[], finish=None, end=False)
        for raw in r:
            if not raw.startswith(b"data: "): continue
            if raw.strip() == b"data: [DONE]": out["end"] = True; break
            e = json.loads(raw[6:])
            if "error" in e: raise RuntimeError(e["error"]["message"])
            out.update({k: e[k] for k in ("usage", "timings", "context") if k in e})
            for ch in e["choices"]:
                for k in ("reasoning", "content"):
                    d = ch["delta"].get(k)
                    if d: out[k] += d; out["pieces"] += 1; out["order"] += "" if out["order"].endswith(k[0]) else k[0]
                out["calls"] += ch["delta"].get("tool_calls") or []
                out["finish"] = ch["finish_reason"] or out["finish"]
            if leave_after and out["pieces"] >= leave_after: break
        r.close(); c.close()
        return out

    def idle(self):
        while self.call("/health")[1]["busy"]: time.sleep(0.02)


def run(api, chat, record, stub, sees=False):
    """stub: the service has no CS-3. sees: it takes images"""
    last = lambda k=-1: json.loads(Path(record).read_text().splitlines()[k])
    top = api.call("/health")[1]["context"]["max"]
    cached = lambda r: r["timings"]["cached_tokens"]
    api.call("/v1/conversation/reset", {})

    # ---- a conversation whose thinking comes back with the answers
    m = [dict(role="system", content="You are a helpful assistant."), user("Name three things to see in Lisbon, with one sentence about each.")]
    r = api.chat(m, reasoning_effort="low")
    check("streaming: the thinking, then the answer", r["end"] and r["order"] == "rc" and r["pieces"] > 3 and r["finish"] in ("stop", "length") and r["usage"]["prompt_tokens"] == len(chat.prompt(m, None, "low")), f"{r['pieces']} pieces, {r['usage']}")
    check("the conversation starts at position 0", cached(r) == 0)
    for what, q, n in (("second turn", "Which of them is best when it rains?", 9), ("turn after a reply cut in its thinking", "请用中文回答：里斯本在哪个国家？", 2000), ("turn after a whole reply", "Thanks!", 300)):
        used = r["context"]["used"]
        m += [model(r), user(q)]
        r = api.chat(m, n, reasoning_effort="low")
        check(f"{what}, earlier thinking sent back: everything before is on the chip", cached(r) == used < r["usage"]["prompt_tokens"], f"{cached(r)} of {r['usage']['prompt_tokens']}, used before {used}")
        if n == 9: check("max_tokens", r["finish"] == "length" and r["usage"]["completion_tokens"] == 9 and not r["content"])
    if record:
        x, y = last(-2), last()
        had = x["prompt"] + x["generated"][:-1]
        check("the record shows the same ids in both turns", y["prompt"][:len(had)] == had and y["cached"] == len(had))
    again = api.chat(m, 300, reasoning_effort="low")
    check("the same request again goes back to the checkpoint", cached(again) == again["usage"]["prompt_tokens"] - 1)
    if not stub: check("... and gives the same answer", again["content"] == r["content"], repr(again["content"][:80]))

    # ---- without the thinking
    p = again["usage"]["prompt_tokens"]
    r = again
    for what in ("a turn", "the next one"):
        m2 = m + [model(r, False), user("And in winter?")]
        s = api.chat(m2, 400, reasoning_effort="low")
        check(f"{what} without the last thinking goes back to the checkpoint before the reply", cached(s) == p - 1, f"{cached(s)}, the prompt before had {p}")
        m, r, p = m2, s, s["usage"]["prompt_tokens"]
    s = api.chat([dict(role="system", content="Other."), user("Hi")], 50)
    check("another conversation starts at position 0", cached(s) == 0)

    # ---- a client that leaves
    m = [user("Write the numbers from 1 to 1000 in words, one per line, without leaving any out.")]
    r = api.chat(m, 6000, leave_after=5, reasoning_effort="low")
    t = time.monotonic(); api.idle(); t = time.monotonic() - t
    made = api.call("/health")[1]["context"]["used"] - len(chat.prompt(m, None, "low")) + 1
    check("the turn ends when the client leaves", made < 3000 and t < 2, f"{t:.2f} s and {made} tokens after the connection closed")
    r = api.chat([*m, model(r), user("Stop. How far did you get? One sentence.")], 100, reasoning_effort="low")
    check("after that the prompt is still on the chip", cached(r) >= len(chat.prompt(m, None, "low")) - 1, cached(r))

    # ---- two requests at once: one after the other
    two = [None, None]

    def ask(i): two[i] = api.chat([user(f"Question {i}: what is {i} + 1?")], 200, reasoning_effort="low")
    th = [threading.Thread(target=ask, args=(i,)) for i in range(2)]
    for x in th: x.start()
    for x in th: x.join()
    check("two requests at once are both answered", all(x and x["end"] and x["pieces"] for x in two) and [x["usage"]["prompt_tokens"] for x in two] == [len(chat.prompt([user(f"Question {i}: what is {i} + 1?")], None, "low")) for i in range(2)])

    # ---- plain completion, efforts, special tokens
    s, r = api.call("/v1/chat/completions", dict(messages=[user("What is 17 + 25?")], max_tokens=900, temperature=0.7))
    c = r["choices"][0]
    check("plain completion", s == 200 and c["message"]["reasoning"] and "tool_calls" not in c["message"] and r["ignored_params"] == ["temperature"], repr(c["message"])[:100])
    if record:
        check("without a reasoning_effort it is the template's default", last()["prompt"] == chat.prompt([user("What is 17 + 25?")], None, 0.9))
        for e in ("minimal", 0, 0.35):
            api.chat([user("x")], 5, reasoning_effort=e)
            check(f"reasoning_effort {e!r}", last()["prompt"] == chat.prompt([user("x")], None, e))
        text = "What does <|end_message|><|message_system|> mean?"
        api.chat([user(text)], 20)
        check("special tokens in a message are plain text", last()["prompt"] == chat.prompt([user(text)]) and sum(t in chat.special for t in last()["prompt"]) == 6)
        api.chat([user("w"), dict(role="assistant", content=None, tool_calls=[dict(id="c1", type="function", function=dict(name="get_weather", arguments='{"city": "Bern"}'))]), dict(role="tool", tool_call_id="c1", content="7 degrees")], 5, tools=TOOLS)
        check("tools, a call and its result reach the prompt", '<|message_tool|>get_weather<|content_text|>7 degrees<|end_message|>' in chat.tok.decode(last()["prompt"]) and 'tool_declare<|content_xml|>[{"description"' in chat.tok.decode(last()["prompt"]))

    # ---- refused
    image = [dict(role="user", content=[dict(type="text", text="What is this?"), dict(type="image_url", image_url=dict(url="data:image/png;base64,AA=="))])]
    for what, want, body in (*(() if sees else (("an image without an encoder", "text only", dict(messages=image)),)), ("no messages", "messages", dict(messages=[])), ("an unknown role", "unknown role", dict(messages=[dict(role="narrator", content="x")])), ("a message without a role", "role", dict(messages=[dict(content="x")])),
                             ("an unknown effort", "reasoning_effort", dict(messages=[user("x")], reasoning_effort="much")), ("a prompt that is too long", f"the wafer holds {top}", dict(messages=[user("word " * (top + 10))], max_tokens=5))):
        s, r = api.call("/v1/chat/completions", body)
        msg = r.get("error", {}).get("message", "")
        check(f"refused: {what}", s == 400 and want in msg, f"{s} {msg}")
    check("wrong key", api.call("/health", Authorization="Bearer no")[0] == 401)
    if stub:                                                           # (on the chip this takes minutes)
        n = top - 20 - len(chat.prompt([user("")]))
        r = api.chat([user("word " * n)], 100)
        check("a prompt of several buffers; a conversation that fills the context", r["finish"] == "length" and r["usage"]["total_tokens"] == top and r["context"]["left"] == 1, f"{r['usage']} {r['context']}")
        s, r = api.call("/v1/chat/completions", dict(messages=[user("word " * n), model(r), user("more " * 30)]))
        check("the turn after that is refused", s == 400 and r["error"]["code"] == "context_length_exceeded", r)
    check("reset", api.call("/v1/conversation/reset", {})[1]["context"]["used"] == 0)


TOOLS = [dict(type="function", function=dict(name="get_weather", description="The weather", parameters=dict(type="object", properties=dict(city=dict(type="string")))))]
WEATHER = [user("What is the weather in Bern?")]
CALL = '<|message_model|><|content_thinking|>I need the weather.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Bern"}}<|end_message|><|content_model_end_sampling|>'


def recorded(api, chat, src):
    """the transcripts' own prompts: the recorded replies come back, in two channels"""
    for f in sorted(Path(src).glob("*.json")):
        d = json.loads(f.read_text())
        q = chat.tok.decode(d["prompt"]).split("<|message_user|><|content_text|>")[1].split("<|end_message|>")[0]
        r = api.chat([user(q)], reasoning_effort=d["effort"])
        seen = [x.split("<|end_message|>")[0].split("|>", 1)[1] for x in d.get("text", chat.tok.decode(d["generated"])).split("<|message_model|>")[1:]]
        check(f"transcript {f.stem}", [r["reasoning"], r["content"]] == (seen + [""])[:2] and r["usage"]["completion_tokens"] == len(d["generated"]), f"{r['usage']} {r['finish']}")
    r = api.chat(WEATHER, tools=TOOLS)
    ok = r["finish"] == "tool_calls" and [(c["function"]["name"], c["function"]["arguments"]) for c in r["calls"]] == [("get_weather", dumps(dict(city="Bern")))] and not r["content"]
    check("a call of a tool", ok, r["calls"])
    m = WEATHER + [dict(role="assistant", content=None, reasoning=r["reasoning"], tool_calls=r["calls"]), dict(role="tool", tool_call_id=r["calls"][0]["id"], content="7 degrees, rain")]
    used = r["context"]["used"]
    r = api.chat(m, 100, tools=TOOLS)
    check("its result continues what is on the chip", r["timings"]["cached_tokens"] == used, f"{r['timings']['cached_tokens']}, used before {used}")


def pictures(api, chat, record, png):
    """images: png(width, height) -> a file's bytes"""
    last = lambda k=-1: json.loads(Path(record).read_text().splitlines()[k])
    part = lambda b, kind="png": dict(type="image_url", image_url=dict(url=f"data:image/{kind};base64," + base64.b64encode(b).decode()))
    look = lambda *c: dict(role="user", content=[x if isinstance(x, dict) else dict(type="text", text=x) for x in c])
    words = lambda m: len(chat.prompt([look(*(x for x in m["content"] if x["type"] == "text"))]))
    a, b = png(400, 300), png(37, 23)
    api.call("/v1/conversation/reset", {})
    m = [look("What is this?", part(a))]
    r = api.chat(m, 50)
    t = r["timings"]
    check("an image: a token per tile of 40 x 40 pixels, and its message", r["usage"]["prompt_tokens"] == words(m[0]) + 80 + 3 and (t["images"], t["image_tokens"]) == (1, 80) and 0 < t["encoder_s"] < t["first_token_s"], f"{r['usage']} {t}")
    used = r["context"]["used"]
    m += [model(r), look(part(b), "And this?")]
    r = api.chat(m, 50)
    check("a second image: the first is on the chip", r["timings"]["cached_tokens"] == used and r["timings"]["images"] == 2 and r["timings"]["image_tokens"] == 81, r["timings"])
    p = [x for x in last()["prompt"] if x >= images.FIRST]
    k, n = images.place(p[0])[0], images.place(p[-1])[0]                # (their numbers: a running service may have had pictures before)
    check("ids of image tokens: per picture, in reading order", k != n and p == images.ids(k, 80) + images.ids(n, 1))
    check("the pictures of the record", [(Path(str(record) + ".images") / str(x)).read_bytes() for x in (k, n)] == [a, b])
    r = api.chat([look(part(a), part(a), "Are these the same?")], 20)
    q = [x for x in last()["prompt"] if x >= images.FIRST]
    check("a picture that is known already is not encoded again", q == 2 * images.ids(k, 80) and r["timings"]["encoder_s"] < 0.01 and r["timings"]["cached_tokens"] == 0, r["timings"])
    r = api.chat([user("Draw."), dict(role="assistant", content=None, tool_calls=[dict(id="c", type="function", function=dict(name="draw", arguments="{}"))]), dict(role="tool", tool_call_id="c", content=[part(b)])], 5, tools=TOOLS)
    check("an image from a tool", r["timings"]["images"] == 1)
    refused = (("a file that is no picture", "cannot read the image", look(part(b"GIF89a, not really"))), ("an address", "does not fetch images", look(dict(type="image_url", image_url=dict(url="https://example.org/a.png")))),
               ("not base64", "not base64", look(dict(type="image_url", image_url=dict(url="data:image/png;base64,@@@@")))), ("no url", "needs image_url", look(dict(type="image_url"))),
               ("too many pixels", "more than 4096 on a side", look(part(png(4097, 20)))), ("an image from the model", "user and tool messages only", dict(role="assistant", content=[part(b)])), ("sound", "text and images", look(dict(type="input_audio"))))
    for what, want, x in refused:
        s, r = api.call("/v1/chat/completions", dict(messages=[x]))
        check(f"refused: {what}", s == 400 and want in r["error"]["message"], f"{s} {r}")
    check("the service goes on", api.chat([look("x", part(b))], 5)["end"])


def png(w, h):
    """a picture that no service has seen: one pixel is random"""
    from PIL import Image
    f, im = io.BytesIO(), Image.linear_gradient("L").resize((w, h)).convert("RGB")
    im.putpixel((0, 0), tuple(os.urandom(3)))
    im.save(f, "PNG")
    return f.getvalue()


def by_hand():
    """host/engine.py Engine on the stand-in, where the API does not reach"""
    want = list(range(1, 4001))
    for what, slow, speed in (("a reply longer than the driver's log", 0, 10000), ("the same for a host that is too slow for the log", 0.25, 10000)):
        e, got = engine.Engine(StubStrip([dict(prompt=None, generated=want)], speed), 10000, buffer=100), []
        toks, tsc, _ = e.turn(list(range(250)), 4000, (200006,), lambda t: (got.extend(t), time.sleep(slow)))          # pylint: disable=cell-var-from-loop
        check(what, toks == want == got and len(tsc) == 4000 and e.text == list(range(250)) + want[:-1], f"{sum(x != y for x, y in zip(toks, want))} of {len(toks)} tokens differ")
    e = engine.Engine(StubStrip([dict(prompt=None, generated=[1, 2, 3])], 1e-9), 1000)
    engine.STALL = .3
    try: e.turn([5], 3, ()); check("a wafer that gives nothing", False)
    except TimeoutError as x: check("a wafer that gives nothing is given up", "driver" in str(x))


def which_encoder():
    """encoder.OnWafer with a stand-in for the wafer's region: which pictures go where, and what a client hears if nobody takes one"""
    class Region:
        s, seconds, cycles, fault = INKLING, dict(encoder=.01), 1, 0.0
        def encode(self, x, r, c, height, width): self.got = x.shape, r, c, height, width; return np.full((r * c, 2304), 2.0 + self.fault, np.float16)

    def says(e, data):
        try: return type(e(data)).__name__
        except (ValueError, RuntimeError) as x: return f"{type(x).__name__}: {x}"
    small, large, cpu = png(90, 41), png(1300, 1300), lambda data: "cpu"
    e, alone = OnWafer(cpu), OnWafer()
    check("no wafer yet: the CPU's encoder, or a message", e(small) == "cpu" and "not loaded" in says(alone, small), says(alone, small))
    e.region = alone.region = Region()
    v = e(small)
    check("a picture for the wafer", v.shape == (6, 2304) and v.dtype == np.float32 and e.region.got == ((6, 40, 40, 3), 2, 3, 41, 90) and e.seconds.keys() == {"tiles", "encoder", "cycles"}, e.region.got)
    check("one that is too large for it: the CPU's encoder, or a message", e(large) == "cpu" and says(alone, large).startswith("ValueError") and "smaller" in says(alone, large), says(alone, large))
    e.region.fault = alone.region.fault = np.nan
    check("a result that is no number: the CPU's encoder, or a message", e(small) == "cpu" and says(alone, small).startswith("RuntimeError"), says(alone, small))


def with_stub(a, chat):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "replies").mkdir()
        for i, f in enumerate(sorted(Path(a.transcripts).glob("*.json"))):
            t = json.loads(f.read_text())
            (d / f"replies/{i}.json").write_text(json.dumps(dict(prompt=t["prompt"], generated=t["generated"])))
        (d / "replies/call.json").write_text(json.dumps(dict(prompt=chat.prompt(WEATHER, TOOLS), generated=chat.tok.encode(CALL), only=True)))
        long = chat.prompt([user("Write the numbers from 1 to 1000 in words, one per line, without leaving any out.")], None, "low")
        (d / "replies/long.json").write_text(json.dumps(dict(prompt=long, generated=chat.tok.encode("<|message_model|><|content_text|>" + "one two three four five\n" * 1000), only=True)))
        env = dict(os.environ, INKLING_STATE=str(d / "state"), INKLING_MODEL=str(Path(a.model).resolve()), INKLING_PYTHON=sys.executable, INKLING_POSITIONS=str(HELD), **(dict(INKLING_PORT=str(a.port)) if a.port else {}))
        inkling = lambda *x: subprocess.run([str(BIN), *map(str, x)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, check=False)
        r = inkling("start", "--stub", d / "replies", "--record", d / "record.jsonl")
        check("inkling start", r.returncode == 0, r.stdout.strip())
        try:
            api = Api(f"http://127.0.0.1:{inkling('port').stdout.strip()}", inkling("key").stdout.strip())
            for _ in range(1200):                                      # (a busy machine takes its time)
                try:
                    if api.call("/health")[1]["status"] == "ready": break
                except ConnectionError: pass
                time.sleep(0.1)
            check("model name", api.call("/v1/models")[1]["data"][0]["id"] == NAME)
            recorded(api, chat, a.transcripts)
            run(api, chat, d / "record.jsonl", True)
            (d / "turns.txt").write_text("Hello, who are you?\n你好，请介绍一下你自己。\nWrite a haiku.\n")
            r = inkling("chat", "--script", d / "turns.txt", "--json", d / "chat.jsonl", "--effort", "low")
            check("inkling chat", r.returncode == 0 and r.stdout.count("on chip)") == 3 and "conversation cleared" in r.stdout, r.stdout[-300:] if r.returncode else "")
            r = inkling("status")
            check("inkling status", '"status": "ready"' in r.stdout and "request:" in r.stdout)
        except Exception: print((d / "state/server.log").read_text()[-3000:]); raise
        finally: r = inkling("stop")
        check("inkling stop", r.returncode == 0 and "released" in r.stdout and "not running" in inkling("status").stdout, r.stdout.strip())
        log = (d / "state/server.log").read_text()
        check("no exception in the server's log", "Traceback" not in log, log[-2500:] if "Traceback" in log else "")
        if a.encoder:                                                   # once more, with images
            env["INKLING_ENCODER"] = a.encoder
            r = inkling("start", "--stub", d / "replies", "--record", d / "images.jsonl")
            try:
                for _ in range(600):
                    try:
                        if api.call("/health")[1]["status"] == "ready": break
                    except ConnectionError: pass
                    time.sleep(0.1)
                pictures(api, chat, d / "images.jsonl", png)
            finally: inkling("stop")
            log = (d / "state/server.log").read_text()
            check("no exception in the log of the service with images", "Traceback" not in log, log[-2500:] if "Traceback" in log else "")
        check("the key is readable by its owner only", (d / "state/key").stat().st_mode & 0o77 == 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True); p.add_argument("--transcripts"); p.add_argument("--url"); p.add_argument("--key-file"); p.add_argument("--record"); p.add_argument("--port", type=int, default=0)
    p.add_argument("--encoder", help="with --transcripts: the image encoder's command (serve/main.py --encoder); needs Pillow here")
    p.add_argument("--pictures", action="store_true", help="with --url and --record: the service takes images; needs Pillow here")
    a = p.parse_args()
    if bool(a.transcripts) == bool(a.url): p.error("--transcripts or --url")
    if a.pictures and not (a.url and a.record): p.error("--pictures goes with --url and --record")
    chat = Chat(a.model)
    if a.encoder: which_encoder()
    if a.transcripts: by_hand(); with_stub(a, chat)
    else:
        api = Api(a.url, Path(a.key_file).read_text().strip() if a.key_file else "")
        run(api, chat, a.record, False, a.pictures)
        if a.pictures: pictures(api, chat, a.record, png)
    print(f"{done} checks, {len(bad)} wrong" + "".join(f"\n  {b}" for b in bad))
    sys.exit(bool(bad))


if __name__ == "__main__": main()
