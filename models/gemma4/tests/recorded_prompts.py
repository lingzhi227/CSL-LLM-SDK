#!/usr/bin/env python3
"""The prompts of a recorded run as a prompt directory for tests/run_wafer.py, so that a new run reads exactly the same ids. Standard library only.

    python3 models/gemma4/tests/recorded_prompts.py models/gemma4/evidence/wafer-hw-004/tokens.json DIR [--min 2000]

Writes DIR/<text>.json = {"prompt": ids} for every prompt of the run that was decoded on its own (not the turns of --chat, which run_wafer.py makes again from
the chat format). --min: only prompts of at least so many tokens (the short ones are also in experiments/E1-numerics/results/transcripts).
framework/accept/long_prompts.py makes the long prompts from the Python that runs it: those of wafer-hw-004 came from Python 3.13 (`--model MODEL --sizes 8000 32000 64000 130000`
gives the same files), and another version gives another text.
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("tokens"); p.add_argument("out"); p.add_argument("--min", type=int, default=0)
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
done = {}
for r in json.loads(Path(a.tokens).read_text())["runs"]:
    name, ids = r["text"], r["prompt_ids"]
    if name.startswith("chat_turn") or len(ids) < a.min:
        continue
    if done.setdefault(name, ids) != ids:
        raise SystemExit(f"{name}: two different prompts of that name")
for name, ids in done.items():
    (out / f"{name}.json").write_text(json.dumps(dict(prompt=ids)) + "\n")
print(f"{len(done)} prompts in {out}: " + ", ".join(f"{n} ({len(i):,} tokens)" for n, i in done.items()))
