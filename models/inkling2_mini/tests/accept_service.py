#!/usr/bin/env python3
"""Acceptance of the running chat service (serve/bin/inkling start), through its API as a client uses it. Standard library only.

    python3 models/inkling2_mini/tests/accept_service.py --port $(inkling port) --key-file KEY --out DIR

talk-plain, talk-think   five and three turns with one thinking setting each: from the second turn on the wafer must have kept the conversation (cached tokens), also where thoughts were dropped
long                     a text of about 30,000 tokens with three notes hidden in it, and two further questions: the text must not be read again
tool                     a function call, and the answer from its result
leave                    a client that goes away in the middle of an answer; the next request must work
pictures (--pictures) two pictures in one conversation, a follow-up that does not read them again, wrong ones refused, a picture while another client's answer is being written
Everything said is written to DIR/*.json. The tokens themselves are judged by tests/gate.py from the server's --record file. Ends with OK or WRONG.
"""
import argparse
import base64
import http.client
import json
import re
import pydoc_data.topics
import sys
import sysconfig
import threading
import time
import zlib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True); p.add_argument("--key-file", required=True); p.add_argument("--out", required=True); p.add_argument("--long", type=int, default=118000, help="characters of the long text")
p.add_argument("--pictures", action="store_true"); p.add_argument("--only", default="", help="pictures: nothing else")
a = p.parse_args()
key, out, wrong = Path(a.key_file).read_text().strip(), Path(a.out), []
out.mkdir(parents=True, exist_ok=True)


def ask(messages, leave_after=None, **more):
    """A streamed request: (message, last chunk). leave_after: close the connection after so many chunks."""
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(model="x", messages=messages, stream=True, stream_options=dict(include_usage=True), **more)),
              {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200: raise SystemExit(f"{r.status}: {r.read()[:500]}")
    m, last, n = dict(role="assistant", content="", reasoning=""), {}, 0
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
        d = json.loads(line[6:]); n += 1
        for k in ("usage", "timings", "context"):
            if d.get(k): last[k] = d[k]
        for ch in d.get("choices", ()):
            for k in ("content", "reasoning"): m[k] += ch["delta"].get(k) or ""
            if ch["delta"].get("tool_calls"): m["tool_calls"] = ch["delta"]["tool_calls"]
            if ch.get("finish_reason"): last["finish"] = ch["finish_reason"]
        if leave_after and n >= leave_after: break
    c.close()
    return m, last


def check(ok, what):
    print(("  ok     " if ok else "  WRONG  ") + what, flush=True)
    if not ok: wrong.append(what)


def talk(name, questions, system="You are a precise assistant.", expect=(), **more):
    msgs, log = [dict(role="system", content=system)], []
    for i, q in enumerate(questions):
        msgs.append(dict(role="user", content=q))
        m, last = ask(msgs, **more)
        t, cached = last["timings"], last["usage"]["prompt_tokens_details"]["cached_tokens"]
        msgs.append(dict(role="assistant", content=m["content"]))
        log.append(dict(question=q[:300], answer=m["content"], reasoning=m["reasoning"], **last))
        print(f"{name} {i + 1}: {t['prompt_tokens']} tokens in, {cached} on the wafer, {last['usage']['completion_tokens']} out at {t['decode_tok_s']:.0f}/s, {last['finish']}: {m['content'][:150]!r}", flush=True)
        if i:
            fresh = t["prompt_tokens"] - cached
            check(cached > 0 and fresh <= len(before) + len(q) + 40, f"{name} {i + 1}: {fresh} tokens were read, the last answer and the new question")
        before = m["content"]
        if i < len(expect): check(all(w.lower() in m["content"].lower() for w in expect[i]), f"{name} {i + 1}: says {', '.join(expect[i])}")
        (out / f"{name}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")
    return msgs


def png(w, h, color):
    """a PNG picture as a part of a message; color(x, y) -> (r, g, b)"""
    chunk = lambda k, d: len(d).to_bytes(4, "big") + k + d + zlib.crc32(k + d).to_bytes(4, "big")
    rows = b"".join(b"\0" + bytes(v for x in range(w) for v in color(x, y)) for y in range(h))
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", w.to_bytes(4, "big") + h.to_bytes(4, "big") + bytes((8, 2, 0, 0, 0))) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(data).decode()))


def refused(url):
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(model="x", messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=url)), dict(type="text", text="What is this?")])])), {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    r = c.getresponse(); return r.status, json.loads(r.read())["error"]["message"]


def pictures():
    text = lambda t: dict(type="text", text=t)
    halves = png(600, 400, lambda x, y: (220, 20, 20) if x < 300 else (20, 40, 220))
    disc = png(400, 400, lambda x, y: (250, 200, 0) if (x - 200) ** 2 + (y - 200) ** 2 < 120 ** 2 else (255, 255, 255))
    msgs, log = [], []
    for name, content, words, new in (("halves", [halves, text("Which color is the left half of this picture, and which color is the right half?")], ("red", "blue"), 1),
                                      ("disc", [disc, text("And what shape do you see in this one, in which color?")], ("circle", "yellow"), 1), ("back", [text("Which of the two pictures had red in it, the first or the second?")], ("first",), 0)):
        msgs.append(dict(role="user", content=content))
        m, last = ask(msgs, reasoning_effort="none", max_tokens=400)
        msgs.append(dict(role="assistant", content=m["content"])); log.append(dict(name=name, answer=m["content"], **last))
        t = last["timings"]
        print(f"picture {name}: {t}: {m['content'][:200]!r}", flush=True)
        said = m["content"].lower().replace("disc", "circle").replace("disk", "circle").replace("gold", "yellow").replace("round", "circle")
        check(all(w in said for w in words), f"picture {name}: says {', '.join(words)}")
        if name == "back": check(t["prompt_tokens"] - last["usage"]["prompt_tokens_details"]["cached_tokens"] < 80, "the follow-up does not read the pictures again")
    for url, word in (("https://example.com/a.png", "fetch"), ("data:image/png;base64,!!", "base64"), ("data:image/png;base64," + base64.b64encode(b"no picture").decode(), "image")):
        status, message = refused(url)
        check(status == 400 and word in message, f"refused with {status}: {message[:120]}")
    got = {}
    other = threading.Thread(target=lambda: got.update(a=ask([dict(role="user", content="Count from 1 to 200, separated by commas.")], reasoning_effort="none", max_tokens=1200)[0]["content"]))
    other.start(); time.sleep(.3)
    m, last = ask([dict(role="user", content=[png(1000, 1000, lambda x, y: (30, 160, 60) if (x // 250 + y // 250) % 2 else (240, 240, 240)), text("Is this a photo of a person or a pattern of squares?")])], reasoning_effort="none", max_tokens=300)
    other.join()
    print(f"picture beside another answer: {last['timings']}: {m['content'][:200]!r}", flush=True)
    check("squares" in m["content"].lower() or "pattern" in m["content"].lower(), "a picture of 625 tokens, sent while another answer was being written")
    check([int(v) for v in re.findall(r"\d+", got["a"])] == list(range(1, 201)), "the other answer is whole: 1 .. 200")
    (out / "pictures.json").write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")


t0 = time.time()
if a.pictures: pictures()
if a.only == "pictures": print("OK" if not wrong else f"WRONG: {wrong}"); sys.exit(bool(wrong))
talk("talk-plain", ["Name three rivers in Europe and the sea each one flows into.", "Which of them is the longest?", "Write a Python dictionary with the three names and their lengths in km.",
                    "Sort it by length, longest first, in one line of code.", "What was the first question I asked you?"], expect=((), (), (), ("sorted",), ("three rivers",)), reasoning_effort="none", max_tokens=800)
talk("talk-think", ["A train leaves at 9:40 and arrives at 13:05. How long is the journey?", "It stops four times for six minutes. How long does it move?", "It covers 420 km. What is its average speed while it moves, in km/h, to one decimal?"],
     expect=(("25",), ("1",), ("139.2",)), reasoning_effort="high", max_tokens=4000)
topics, lib = pydoc_data.topics.topics, Path(sysconfig.get_paths()["stdlib"])
text = "\n\n".join([topics["with"]] + [topics[k] for k in sorted(topics) if k != "with"] + [(lib / f"{s}.py").read_text() for s in ("argparse", "dataclasses", "datetime", "decimal", "functools", "inspect", "typing")])[:a.long]
notes = (("north laboratory", "7319-KESTREL"), ("archive room", "2846-JUNIPER"), ("observatory", "9053-MARLIN"))
for share, (room, code) in zip((.9, .5, .1), reversed(notes)):
    at = text.index("\n", int(share * len(text))); text = text[:at] + f"\n\nLaboratory note: the access code of the {room} is {code}.\n\n" + text[at:]
talk("long", [text + "\n\n---\nThe text above contains three laboratory notes, each giving the access code of a room. List every room with its code.", "Which room has the code that ends in JUNIPER? Answer with the room alone.",
              "Summarise in two sentences what the text says about the `with` statement."], expect=([c for _, c in notes], ("archive",), ("with",)), reasoning_effort="none", max_tokens=600)
tools = [dict(type="function", function=dict(name="get_weather", description="Current weather in a city", parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"])))]
msgs = [dict(role="user", content="What is the weather in Zurich right now?")]
m, last = ask(msgs, tools=tools, reasoning_effort="none", max_tokens=400)
calls = m.get("tool_calls") or []
print("tool:", json.dumps(calls), last.get("finish"))
check(len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and json.loads(calls[0]["function"]["arguments"]).get("city") == "Zurich" and last["finish"] == "tool_calls", "a call of get_weather for Zurich")
if calls:
    msgs += [dict(role="assistant", content="", tool_calls=[{k: v for k, v in calls[0].items() if k != "index"}]), dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(dict(temperature_c=4, sky="snow")))]
    m2, last2 = ask(msgs, tools=tools, reasoning_effort="none", max_tokens=400)
    print("tool answer:", m2["content"][:200])
    check("4" in m2["content"] and "snow" in m2["content"].lower(), "the answer uses the result")
    (out / "tool.json").write_text(json.dumps([m, last, m2, last2], indent=1, ensure_ascii=False) + "\n")
ask([dict(role="user", content="Write a long story about a lighthouse keeper.")], leave_after=12, max_tokens=3000, reasoning_effort="none")
m, last = ask([dict(role="user", content="What is 17 * 23? Answer with the number alone.")], max_tokens=50, reasoning_effort="none")
check("391" in m["content"], f"after a client left: {m['content'][:60]!r}")
print(f"{time.time() - t0:.0f} s;", "OK" if not wrong else f"WRONG: {len(wrong)}")
sys.exit(bool(wrong))
