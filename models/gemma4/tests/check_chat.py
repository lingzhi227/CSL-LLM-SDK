"""serve/bpe.py and serve/chat.py against `transformers` (needs it and jinja2).

    python models/gemma4/tests/check_chat.py --model MODEL [--files a.py b.md]
"""
import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.serve.chat import Chat                              # noqa: E402
from models.gemma4.serve.bpe import Tokenizer                          # noqa: E402,F401
from transformers import AutoTokenizer                                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--files", nargs="*", default=[])
a = p.parse_args()
hf, ch = AutoTokenizer.from_pretrained(a.model), Chat(a.model)
texts = ["Hello world", "  two  spaces ", "Tabs\tand\n\nnewlines\r\n", "naïve café, Łódź, 東京 で、한국어 🙂👩‍👩‍👧 \u0000​", "x = {'a': [1, 2.5e-3]}\n" * 50, "<bos> <|turn>user", "", " ", "\n", "ᚠᛇᚻ ꙮ 𓀀"]
texts += [Path(f).read_text(errors="replace") for f in (*a.files, __file__, ROOT / "models/gemma4/csl/cell.csl")]
rng = random.Random(1)
for _ in range(300): texts.append("".join(chr(rng.choice((rng.randrange(32, 127), rng.randrange(160, 0x2000), rng.randrange(0x4E00, 0x9FFF), 32, 10))) for _ in range(rng.randrange(1, 60))))
bad = 0
for t in texts:
    want = hf.encode(t, add_special_tokens=False)
    t0 = time.time(); got = ch.tok.encode(t); dt = time.time() - t0
    if got != want: bad += 1; print("DIFFERS", repr(t[:60]), got[:10], want[:10])
    elif ch.tok.decode(got) != t: bad += 1; print("does not come back", repr(t[:60]))
    if len(t) > 20000: print(f"{len(t)} characters, {len(got)} tokens: {dt:.2f} s")
tools = [dict(type="function", function=dict(name="weather", description="Current weather", parameters=dict(type="object", properties=dict(city=dict(type="string", description="name"), days=dict(type="integer")), required=["city"])))]
talks = [([dict(role="user", content="Hi")], None), ([dict(role="system", content="Be brief."), dict(role="user", content="2 < 3?"), dict(role="assistant", content="Yes."), dict(role="user", content="Why?")], None),
         ([dict(role="user", content="Weather in Paris?")], tools),
         ([dict(role="user", content="Weather in Paris?"), dict(role="assistant", content="", tool_calls=[dict(id="1", type="function", function=dict(name="weather", arguments=dict(city="Paris", days=2)))]),
           dict(role="tool", tool_call_id="1", content="sunny")], tools)]
for msgs, tl in talks:
    for think in (False, True):
        want = hf.apply_chat_template(msgs, tools=tl, add_generation_prompt=True, tokenize=False, enable_thinking=think)
        want = hf(want, add_special_tokens=False)["input_ids"]
        got = ch.prompt(msgs, tl, "high" if think else "none")
        if got != want: bad += 1; print("TEMPLATE DIFFERS", msgs[-1], got[-20:], want[-20:])
r = ch.reply()
out = r.push(ch.tok.encode('<|channel>thought\nLet me think.\n<channel|>The answer.<|tool_call>call:weather{city:<|"|>New York<|"|>,days:3,list:[1,<|"|>b<|"|>]}<tool_call|><|tool_response>'))
print(out, r.tool_calls(), r.finish)
bad += r.text("analysis") != "Let me think." or r.text("final") != "The answer." or r.tool_calls() != [("weather", '{"city": "New York", "days": 3, "list": [1, "b"]}')] or r.finish != "tool_calls"
print("OK" if not bad else f"{bad} differences"); sys.exit(bool(bad))
