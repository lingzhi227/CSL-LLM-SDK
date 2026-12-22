#!/usr/bin/env python3
"""Long chat prompts of real text that is on every machine with Python, with codes hidden in it (needs `tokenizers`; with --model also `transformers`).

    python3 -m framework.accept.long_prompts --out DIR --model MODEL [--template reasoning_effort=low] [--sizes 8000 16000 32000 64000 130000]
    python3 -m framework.accept.long_prompts --out DIR --tokenizer tokenizer.json --before "<bos>User: " --after "\\n\\nAssistant:"

Prose of the language reference first (pydoc_data.topics), then standard-library sources, cut to the size. Three notes with codes that occur nowhere else stand at 10 %, 50 %
and 90 % of the text; the question asks for them and for a summary of one section, so an answer shows at a glance whether attention reaches every depth. A model may be too
weak to name them: framework/accept/check.py knows the difference, and the gate is what counts.

The frame around the user's message comes from the checkpoint's chat template, or is given as text (added tokens in it are themselves).
Writes long_<size>.json = {prompt: ids, notes}; the lengths are the sizes to within a few tokens. Keep the files: the text differs between Python versions.
"""
import argparse
import json
import pydoc_data.topics
import sysconfig
from pathlib import Path

NOTES = (("north laboratory", "7319-KESTREL"), ("archive room", "2846-JUNIPER"), ("observatory", "9053-MARLIN"))
CODES = tuple(code for _, code in NOTES)
QUESTION = ("\n\n---\nThe text above contains three laboratory notes, each giving the access code of a room. List every room with its code. "
            "Then summarise in four sentences what the text says about the `with` statement.")
SOURCES = ("argparse", "asyncio/base_events", "collections/__init__", "concurrent/futures/process", "dataclasses", "datetime", "_pydatetime",
           "decimal", "_pydecimal", "difflib", "email/message", "functools", "heapq", "http/client", "inspect", "json/decoder", "logging/__init__",
           "pathlib", "random", "shutil", "statistics", "subprocess", "tarfile", "threading", "typing", "zipfile", "zipfile/__init__")


def text() -> str:
    t = pydoc_data.topics.topics
    parts = [t["with"]] + [t[k] for k in sorted(t) if k != "with"]
    lib = Path(sysconfig.get_paths()["stdlib"])
    parts += [f"# file {s}.py\n" + (lib / f"{s}.py").read_text() for s in SOURCES if (lib / f"{s}.py").exists()]
    return "\n\n".join(parts)


def build(encode, before: str, after: str, sizes):
    """{size: ids}. encode: text -> ids, added tokens in it recognized, nothing added."""
    body, question, head, tail = (encode(s) for s in (text(), QUESTION, before, after))
    notes = [encode(f"\n\nLaboratory note: the access code of the {room} is {code}.\n\n") for room, code in NOTES]
    out = {}
    for size in sizes:
        n = size - sum(map(len, (head, tail, question, *notes)))
        if not 0 < n <= len(body):
            raise SystemExit(f"{size} tokens: there are only {len(body)} of text, and {size - n} around it")
        ids, at = [], 0
        for share, note in zip((0.1, 0.5, 0.9), notes):
            ids += body[at:int(share * n)] + note
            at = int(share * n)
        out[size] = head + ids + body[at:n] + question + tail
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--sizes", type=int, nargs="+", default=[8000, 16000, 32000, 64000, 130000])
    p.add_argument("--model", help="directory of the checkpoint: tokenizer and chat template")
    p.add_argument("--template", nargs="*", default=[], metavar="NAME=VALUE", help="arguments of the chat template")
    p.add_argument("--tokenizer", help="tokenizer.json, with --before and --after")
    p.add_argument("--before")
    p.add_argument("--after")
    a = p.parse_args()
    if a.model:
        from transformers import AutoTokenizer
        tok, mark = AutoTokenizer.from_pretrained(a.model), "@@BODY@@"
        before, after = tok.apply_chat_template([{"role": "user", "content": mark}], add_generation_prompt=True, tokenize=False, **dict(x.split("=", 1) for x in a.template)).split(mark)
        encode = lambda s: tok.encode(s, add_special_tokens=False)
    elif a.tokenizer and a.before is not None and a.after is not None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        before, after = (s.encode().decode("unicode_escape").encode("latin-1").decode() for s in (a.before, a.after))      # \n in an argument is a line break
        encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    else:
        p.error("--model, or --tokenizer with --before and --after")
    a.out.mkdir(parents=True, exist_ok=True)
    for size, ids in build(encode, before, after, a.sizes).items():
        (a.out / f"long_{size}.json").write_text(json.dumps(dict(prompt=ids, notes=NOTES)) + "\n")
        print(f"long_{size}: {len(ids)} tokens")


if __name__ == "__main__":
    main()
