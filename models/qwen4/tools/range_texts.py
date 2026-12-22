#!/usr/bin/env python3
"""The texts for tools/region_ranges.py: what the wafer read and said, and what may follow an end of text.

    python models/qwen4/tools/range_texts.py --model M --runs evidence/wafer-hw-019/result.json .. [--texts MORE.json]
      --out texts.json

--runs: results of tests/run_wafer.py; of every reply the first PROMPT tokens of its prompt with the last 300, and up to
2,500 of its own. --texts: more texts in the form of the output, {name: {"ids": tokens}}, 512 tokens of each.
Beside them STARTS, first words of all kinds: each behind one and behind three <|endoftext|> (there the model makes its
largest streams), and each as a turn of a chat. Needs the tokenizers package and M's tokenizer.
"""
import argparse, json
from pathlib import Path

EOT, IM_START, IM_END = 248044, 248045, 248046
CONTROL = 248077                                                    # no token of a text from here on
PROMPT = 2500
STARTS = ["Human:", "User:", "Question:", "Q:", "The", "I", "1.", "#", "\n\n", "import os\n", "def main():", "<html>",
    "用户：", "问题：", "你好", "Assistant:", "Title:", "Abstract", "Chapter 1", '{"a": 1}', "Dear Sir,", "A:", "-", "(", ".",
    ":", ",", "=", "In", "What is the capital of France?"]
BODY = " This is a short text. It has two lines.\n\nAnd a list: 1, 2, 3."
BARE = "Human: hello\n\nAssistant: hi. Human: what is it? Human: again. Human: Human: :: :: \n\n\n\n .. .. ,, ,,"


def replies(run):
    for name, r in run.items():
        if not (isinstance(r, dict) and "generated" in r): continue
        p, g = r["prompt"], r["generated"]
        end = next((i for i, t in enumerate(g) if not 0 <= t < CONTROL), len(g))
        yield name, (p[:PROMPT] + p[-300:] if len(p) > PROMPT + 300 else p) + g[:end][:2500]


def starts(enc):
    for n in (1, 3):
        yield f"starts_{n}", [t for s in STARTS for t in [EOT] * n + enc(s + BODY)]
    turn = lambda who, s: [IM_START] + enc(who + "\n" + s) + [IM_END] + enc("\n")
    yield "chats", [t for s in STARTS for t in turn("user", s + BODY) + turn("assistant", s)]
    yield "bare", enc(BARE) * 3


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--texts", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model) / "tokenizer-compat/tokenizer.json"))
    out = {}
    for f in a.texts:
        out.update({f"text_{k}": v["ids"][:512] for k, v in json.loads(Path(f).read_text()).items()})
    for i, f in enumerate(a.runs):
        seen = {}                                                   # the same reply with and without drafts: once
        for k, ids in replies(json.loads(Path(f).read_text())):
            if tuple(ids) not in seen: seen[tuple(ids)] = out[f"run{i}_{k}"] = ids
    out.update(starts(lambda s: tok.encode(s, add_special_tokens=False).ids))
    Path(a.out).write_text(json.dumps({k: dict(ids=v) for k, v in out.items()}))
    print(f"{len(out)} texts, {sum(map(len, out.values()))} tokens")
