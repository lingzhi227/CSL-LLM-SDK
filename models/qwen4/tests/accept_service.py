#!/usr/bin/env python3
"""Acceptance of the running chat service (serve/bin/qwen4 start), through its API as a client uses it. Standard library
only.

    python3 models/qwen4/tests/accept_service.py --port $(sh models/qwen4/serve/bin/qwen4 port) --key-file KEY --out
      DIR [--stub]

talk-plain   five turns without thinking (reasoning_effort "none", Qwen4's "off"): from the second turn on the wafer
must have kept the conversation (cached tokens)
talk-think   three turns with reasoning_effort "high"; the client sends every answer back with its reasoning, as
      Qwen4's format keeps it in the history, so the wafer keeps the conversation here too (a history without the
      reasoning, or another effort, is another prompt: the wafer reads it again from position 0)
efforts      one question with each of Qwen4's other efforts, "low" and "xhigh": the server takes them and the model
thinks (reasoning not empty)
long         a text of about 30,000 tokens with three notes hidden in it, and two further questions: the text must
not be read again
tool         a function call, and the answer from its result
leave        a client that goes away in the middle of an answer; the next request must work
--stub: against `main.py --stub DIR` (recorded replies, no CS-3): only what the server does is checked (the
conversation kept, the protocol, the stream, the client that leaves); what the answers say is not judged. Everything
said is written to DIR/*.json. The tokens themselves are judged by tests/gate.py from the server's --record file.
Ends with OK or WRONG.
"""
import argparse
import http.client
import json
import pydoc_data.topics
import sys
import sysconfig
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True)
p.add_argument("--key-file", required=True)
p.add_argument("--out", required=True)
p.add_argument("--long", type=int, default=118000, help="characters of the long text")
p.add_argument("--stub", action="store_true", help="the server replays recorded replies")
a = p.parse_args()
key, out, wrong = Path(a.key_file).read_text().strip(), Path(a.out), []
out.mkdir(parents=True, exist_ok=True)


def ask(messages, leave_after=None, **more):
    """A streamed request: (message, last chunk). leave_after: close the connection after so many chunks."""
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(model="x", messages=messages, stream=True,
        stream_options=dict(include_usage=True), **more)),
        {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200: raise SystemExit(f"{r.status}: {r.read()[:500]}")
    m, last, n = dict(role="assistant", content="", reasoning=""), {}, 0
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
        d = json.loads(line[6:])
        n += 1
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


def says(text, words, what):
    """what an answer says: judged on a CS-3, not against recorded replies"""
    if a.stub: print("  (stub)  " + what, flush=True)
    else: check(all(w.lower() in text.lower() for w in words), what)


def history(m):
    """the assistant's turn as the client sends it back: with its reasoning, which Qwen4's format keeps in the
    conversation"""
    return dict(role="assistant", content=m["content"], **({"reasoning": m["reasoning"]} if m["reasoning"] else {}))


def talk(name, questions, system="You are a precise assistant.", expect=(), **more):
    msgs, log = [dict(role="system", content=system)], []
    for i, q in enumerate(questions):
        msgs.append(dict(role="user", content=q))
        m, last = ask(msgs, **more)
        t, cached = last["timings"], last["usage"]["prompt_tokens_details"]["cached_tokens"]
        msgs.append(history(m))
        log.append(dict(question=q[:300], answer=m["content"], reasoning=m["reasoning"], **last))
        print(f"{name} {i + 1}: {t['prompt_tokens']} tokens in, {cached} on the wafer, {last['usage']['completion_tokens']} out at {t['decode_tok_s']:.0f}/s, {last['finish']}: {m['content'][:150]!r}",
            flush=True)
        if i:
            fresh = t["prompt_tokens"] - cached
            check(cached > 0 and fresh <= len(before) + len(q) + 40,
                f"{name} {i + 1}: {fresh} tokens were read, the last answer and the new question")
        before = m["reasoning"] + m["content"]
        if i < len(expect) and expect[i]: says(m["content"], expect[i], f"{name} {i + 1}: says {', '.join(expect[i])}")
        (out / f"{name}.json").write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")
    return msgs


t0 = time.time()
talk("talk-plain", ["Name three rivers in Europe and the sea each one flows into.", "Which of them is the longest?",
    "Write a Python dictionary with the three names and their lengths in km.",
    "Sort it by length, longest first, in one line of code.", "What was the first question I asked you?"],
    expect=((), (), (), ("sorted",), ("three rivers",)), reasoning_effort="none", max_tokens=800)
talk("talk-think", ["A train leaves at 9:40 and arrives at 13:05. How long is the journey?",
    "It stops four times for six minutes. How long does it move?",
    "It covers 420 km. What is its average speed while it moves, in km/h, to one decimal?"],
    expect=(("25",), ("1",), ("139.2",)), reasoning_effort="high", max_tokens=4000)

log = []
for effort in ("low", "xhigh"):
    m, last = ask([dict(role="user", content="What is 17 * 23? Give the number at the end.")], reasoning_effort=effort,
        max_tokens=4000)
    log.append(dict(effort=effort, answer=m["content"], reasoning=m["reasoning"], **last))
    print(f"effort {effort}: {len(m['reasoning'])} characters of reasoning, {last['usage']['completion_tokens']} tokens, {last['finish']}: {m['content'][-100:]!r}",
        flush=True)
    if a.stub: check(last.get("finish") in ("stop", "length"), f"effort {effort}: taken")
    else:
        check(m["reasoning"].strip() != "" and last.get("finish") == "stop",
            f"effort {effort}: the model thought and finished")
    says(m["content"], ("391",), f"effort {effort}: says 391")
(out / "efforts.json").write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")

topics, lib = pydoc_data.topics.topics, Path(sysconfig.get_paths()["stdlib"])
text = "\n\n".join([topics["with"]] + [topics[k] for k in sorted(topics) if k != "with"]
    + [(lib / f"{s}.py").read_text() for s in ("argparse", "dataclasses", "datetime", "decimal", "functools", "inspect",
    "typing")])[:a.long]
notes = (("north laboratory", "7319-KESTREL"), ("archive room", "2846-JUNIPER"), ("observatory", "9053-MARLIN"))
for share, (room, code) in zip((.9, .5, .1), reversed(notes)):
    at = text.index("\n", int(share * len(text)))
    text = text[:at] + f"\n\nLaboratory note: the access code of the {room} is {code}.\n\n" + text[at:]
talk("long",
    [text
    + "\n\n---\nThe text above contains three laboratory notes, each giving the access code of a room. List every room with its code.",
    "Which room has the code that ends in JUNIPER? Answer with the room alone.",
    "Summarise in two sentences what the text says about the `with` statement."],
    expect=([c for _, c in notes], ("archive",), ("with",)), reasoning_effort="none", max_tokens=600)

tools = [dict(type="function", function=dict(name="get_weather", description="Current weather in a city",
    parameters=dict(type="object", properties=dict(city=dict(type="string")), required=["city"])))]
msgs = [dict(role="user", content="What is the weather in Zurich right now?")]
m, last = ask(msgs, tools=tools, reasoning_effort="none", max_tokens=400)
calls = m.get("tool_calls") or []
print("tool:", json.dumps(calls), last.get("finish"))
if a.stub:
    check(last.get("finish") in ("stop", "length", "tool_calls")
        and all(c["function"]["name"] and isinstance(c["function"]["arguments"], str) for c in calls),
        "a request with tools: answered")
else:
    check(len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
        and json.loads(calls[0]["function"]["arguments"]).get("city") == "Zurich" and last["finish"] == "tool_calls",
        "a call of get_weather for Zurich")
if calls:
    msgs += [dict(role="assistant", content="", tool_calls=[{k: v for k, v in calls[0].items() if k != "index"}],
        **({"reasoning": m["reasoning"]} if m["reasoning"] else {})),
        dict(role="tool", tool_call_id=calls[0]["id"], content=json.dumps(dict(temperature_c=4, sky="snow")))]
    m2, last2 = ask(msgs, tools=tools, reasoning_effort="none", max_tokens=400)
    print("tool answer:", m2["content"][:200])
    says(m2["content"], ("4", "snow"), "the answer uses the result")
    (out / "tool.json").write_text(json.dumps([m, last, m2, last2], indent=1, ensure_ascii=False) + "\n")

ask([dict(role="user", content="Write a long story about a lighthouse keeper.")], leave_after=12, max_tokens=3000,
    reasoning_effort="none")
m, last = ask([dict(role="user", content="What is 17 * 23? Answer with the number alone.")], max_tokens=50,
    reasoning_effort="none")
check(last.get("finish") in ("stop", "length"),
    f"after a client left, the next request is answered: {m['content'][:60]!r}")
says(m["content"], ("391",), "after a client left: says 391")
print(f"{time.time() - t0:.0f} s;", "OK" if not wrong else f"WRONG: {len(wrong)}",
    "(stub: what the answers say was not judged)" if a.stub else "")
sys.exit(bool(wrong))
