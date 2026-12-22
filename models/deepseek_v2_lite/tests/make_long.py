#!/usr/bin/env python3
"""Long chat prompts made of real text that is on every machine with Python (needs `tokenizers`).

    python models/deepseek_v2_lite/tests/make_long.py --model MODEL --out DIR [--sizes 8000 16000 32000 64000 130000]

Prose of the language reference (pydoc_data.topics) first, then standard-library sources, cut to the size. Three notes with codes that
occur nowhere else are inserted at 10 %, 50 % and 90 % of the text; the question asks for them and for a summary of one section, so the
answer shows at a glance whether attention still reaches every depth. The gate (tests/gate.py) is what counts.
Writes long_<size>.json = {prompt: ids, notes: [...]}; prompt lengths are the sizes to within a few tokens.
"""
import argparse
import json
import pydoc_data.topics
import sysconfig
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v2_lite.config import DSV2LITE as C                   # noqa: E402

NOTES = (("north laboratory", "7319-KESTREL"), ("archive room", "2846-JUNIPER"), ("observatory", "9053-MARLIN"))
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[8000, 16000, 32000, 64000, 130000])
    a = p.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model).expanduser() / "tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    body, q = enc(text()), enc(QUESTION)
    notes = [enc(f"\n\nLaboratory note: the access code of the {room} is {code}.\n\n") for room, code in NOTES]
    before, after = [C.bos] + enc("User: "), enc("\n\nAssistant:")           # the checkpoint's chat template for one user turn
    a.out = str(Path(a.out).expanduser())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for size in a.sizes:
        n = size - len(before) - len(after) - len(q) - sum(map(len, notes))
        assert n <= len(body), f"only {len(body)} tokens of text"
        ids, at = [], 0
        for share, note in zip((0.1, 0.5, 0.9), notes):
            ids += body[at:int(share * n)] + note
            at = int(share * n)
        ids = before + ids + body[at:n] + q + after
        (Path(a.out) / f"long_{size}.json").write_text(json.dumps(dict(prompt=ids, notes=NOTES)) + "\n")
        print(f"long_{size}: {len(ids)} tokens")


if __name__ == "__main__":
    main()
