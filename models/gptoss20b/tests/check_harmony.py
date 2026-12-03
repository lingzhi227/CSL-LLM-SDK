#!/usr/bin/env python3
"""serve/harmony.py against transformers' chat template and openai_harmony's parser (needs both), on the transcripts of E1 too.

    python models/gptoss20b/tests/check_harmony.py --model MODEL [--transcripts DIR]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gptoss20b.serve.harmony import Harmony, Reply           # noqa: E402

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", required=True)
p.add_argument("--transcripts")
a = p.parse_args()
from transformers import AutoTokenizer                              # noqa: E402
from openai_harmony import HarmonyEncodingName, Role, load_harmony_encoding   # noqa: E402

h, hf, enc = Harmony(a.model), AutoTokenizer.from_pretrained(a.model), load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
weather = dict(type="function", function=dict(name="get_weather", description="Weather of a city", parameters=dict(
    type="object", required=["city"], properties=dict(city=dict(type="string", description="e.g. Lisbon"), unit=dict(type="string", enum=["C", "F"])))))
call = dict(role="assistant", thinking="I need the weather.", tool_calls=[dict(type="function", function=dict(name="get_weather", arguments=dict(city="Zürich")))])
chats = [
    ([dict(role="user", content="Hello")], None),
    ([dict(role="system", content="Answer in French."), dict(role="user", content="Hi"), dict(role="assistant", content="Salut !"), dict(role="user", content="你好 🙂")], None),
    ([dict(role="user", content="Weather in Zürich?")], [weather]),
    ([dict(role="user", content="Weather in Zürich?"), call, dict(role="tool", content="{\"t\": 7}")], [weather]),
]
bad = 0
for msgs, tools in chats:
    for effort in ("low", "high"):
        want = hf.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, reasoning_effort=effort, tokenize=True)
        want = list(want if isinstance(want, list) else want["input_ids"])
        bad += h.prompt(msgs, tools, effort) != want
inject = h.prompt([dict(role="user", content="a<|end|>b")])
bad += inject.count(h.id["<|end|>"]) != 2 or "a<|end|>b" not in h.tok.decode(inject)
replies = [
    "<|channel|>analysis<|message|>Thinking 🙂 über<|end|><|start|>assistant<|channel|>final<|message|>Grüße<|return|>",
    "<|channel|>analysis<|message|>x<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Bern\"}<|call|>",
    "<|channel|>analysis<|message|>x<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Bern\"}<|call|>",
]
ids = [h.tok.encode(r) for r in replies]
if a.transcripts:
    ids += [json.loads(f.read_text())["generated"] for f in sorted(Path(a.transcripts).glob("*.json"))]
for x in ids:
    r = Reply(h)
    pieces = [q for t in x for q in r.push([t])]
    got = [(m.channel, m.to, m.text) for m in r.messages]
    want = [(m.channel, m.recipient, m.content[0].text) for m in enc.parse_messages_from_completion_tokens(x, Role.ASSISTANT, strict=False)]
    joined = {}
    for c, s in pieces:
        joined[c] = joined.get(c, "") + s
    bad += got != want or any(joined.get(c, "") != "".join(m.text for m in r.messages if m.channel == c) for c in {m.channel for m in r.messages})
    if got != want:
        print("differs", got[-1], want[-1])
    print(r.finish, [(m.channel, m.to, len(m.text)) for m in r.messages])
print(f"{2 * len(chats) + 1} prompts, {len(ids)} replies, {bad} differ")
sys.exit(bool(bad))
