#!/usr/bin/env python3
"""Is there anything wrong with what a whole-wafer run generated? Seconds, on any machine: the first thing to run after a run, before the gate.

    python3 -m framework.accept.check tokens.json --tokenizer MODEL/tokenizer.json --context 130000 [--gate gate.json] [--reference DIR] [--prompts prompts.json]

FAIL     a prompt without tokens; output that repeats itself (below); ids that the tokenizer does not have; the same prompt decoded with and without guesses gives different tokens; a value left its number range
         while the run was read or decoded; a logit that is no number; no prompt as long as --context; a failure in the gate's verdict (--gate, framework/accept/gate.py)
WARN     a code hidden in a long prompt (framework/accept/long_prompts.py) is not in the answer. That is the wafer's fault or the model's: some models do not name them at any
         length. It becomes a FAIL if the exact model names it (--reference: its answers to the same prompts), and is no finding if the gate has passed this output.

Repeated output: some 64 tokens in a row have fewer than 12 different ids among them (the output's "variety"). In 104 outputs of three engines (chat, code, tables, JSON, Chinese) every sound one
had 18 or more, and the broken ones 1, 3 and 9. The same id over and over is only one form of it.
Exit status 0 if nothing failed. For the numbers of a run see its own log.
"""
import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.accept import results                                         # noqa: E402
from framework.accept.long_prompts import CODES                              # noqa: E402
from framework.accept.results import Run, key_of                             # noqa: E402

WINDOW, LEAST = 64, 12


def fewest_different(tokens, window=WINDOW) -> Optional[int]:
    """The smallest number of different ids in `window` tokens in a row; None: the output is shorter than that."""
    if len(tokens) < window:
        return None
    c = Counter(tokens[:window])
    least = len(c)
    for new, old in zip(tokens[window:], tokens):
        c[new] += 1
        c[old] -= 1
        if not c[old]:
            del c[old]
        least = min(least, len(c))
    return least


def longest_run(tokens) -> int:
    best = run = 0
    last = None
    for t in tokens:
        run = run + 1 if t == last else 1
        best, last = max(best, run), t
    return best


@dataclass
class Report:
    run: Run
    fails: List[str] = field(default_factory=list)
    warns: List[str] = field(default_factory=list)
    codes: str = ""                                                          # "3 of 3"
    same: bool = False                                                       # the same tokens as another decoding of the prompt, whose report says the rest


def label(r: Run) -> str:
    return r.name if r.guesses is None else f"{r.name}, {'plain' if r.guesses == 0 else 'guesses'}"


class Text:
    """Ids to text with a tokenizer.json: the framework's tokenizer, or the `tokenizers` module for files that it does not take."""

    def __init__(self, file):
        from framework.serve.bpe import Tokenizer
        try:
            t = Tokenizer(file)
            self.known, self._decode = t.bytes.__contains__, t.decode
        except ValueError as e:
            try:
                from tokenizers import Tokenizer as HF
            except ImportError:
                raise SystemExit(f"{e}; with the `tokenizers` module it would be read") from None
            t = HF.from_file(str(file))
            self.known, self._decode = (lambda i: t.id_to_token(i) is not None), (lambda ids: t.decode(ids, skip_special_tokens=False))

    def unknown(self, ids):
        return sorted({i for i in set(ids) if not self.known(i)})

    def decode(self, ids) -> str:
        return self._decode([i for i in ids if self.known(i)])


def check(runs: List[Run], text: Optional[Text] = None, reference: Optional[List[Run]] = None, gate: Optional[Dict] = None, context: int = 0):
    """(a report per run, failures of the whole file). Without `text` the ids are not looked up and the hidden codes not looked for."""
    reports, first = [], {}
    answers = {tuple(r.prompt): text.decode(r.tokens) for r in reference or ()} if text else {}
    for r in runs:
        q = Report(r)
        reports.append(q)
        if not r.tokens:
            q.fails.append("no tokens")
            continue
        if r.range_errors:
            q.fails.append(f"{r.range_errors:,} values left their number range")
        if r.logits and not all(math.isfinite(v) for v in r.logits):
            q.fails.append("a logit is not a number")
        earlier = first.setdefault((r.name, tuple(r.prompt)), r)
        if earlier is not r and earlier.tokens == r.tokens:
            q.same = True
            continue
        if earlier is not r:
            m = min(len(earlier.tokens), len(r.tokens))
            at = next((i for i in range(m) if earlier.tokens[i] != r.tokens[i]), None)
            (q.warns if at is None else q.fails).append(f"the tokens differ from those of the first decoding: {f'lengths {len(earlier.tokens)} and {len(r.tokens)}' if at is None else f'from token {at} on'}")
        n = fewest_different(r.tokens)
        if n is not None and n < LEAST or n is None and longest_run(r.tokens) >= 16:
            q.fails.append(f"repeated output: {n} different ids in {WINDOW} tokens in a row" if n else f"repeated output: the same id {longest_run(r.tokens)} times")
        verdict = (gate or {}).get("runs", {}).get(key_of(r.prompt, r.tokens))
        if verdict and verdict["fails"]:
            q.fails.append(f"the gate: {verdict['fails']} of {verdict['tokens']} tokens are not the exact model's")
        if text:
            strange = text.unknown(r.tokens)
            if strange:
                q.fails.append(f"ids that the tokenizer does not have: {', '.join(map(str, strange[:5]))}{' ..' if len(strange) > 5 else ''}")
            asked = text.decode(r.prompt)
            hidden = [c for c in CODES if c in asked]
            if hidden:
                out = text.decode(r.tokens)
                missing = [c for c in hidden if c not in out]
                q.codes = f"{len(hidden) - len(missing)} of {len(hidden)}"
                known = answers.get(tuple(r.prompt))
                if missing and known is not None and any(c in known for c in missing):
                    q.fails.append(f"hidden codes not named, but the exact model names them: {', '.join(c for c in missing if c in known)}")
                elif missing and known is None and not (verdict and not verdict["fails"]):
                    q.warns.append(f"hidden codes not named: {', '.join(missing)}. The wafer or the model? The gate decides")
    whole = []
    longest = max((len(r.prompt) for r in runs), default=0)
    if not runs:
        whole.append("no runs in the file")
    elif longest < context:
        whole.append(f"the longest prompt has {longest:,} tokens, {context:,} are asked for")
    if gate is not None and not gate.get("complete"):
        whole.append("the gate has not judged everything")
    return reports, whole


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="what the run script wrote (framework/accept/results.py), or a service's record")
    p.add_argument("--tokenizer", help="tokenizer.json, to look for the hidden codes")
    p.add_argument("--prompts", help="the prompts, if the results have only their names")
    p.add_argument("--reference", help="the exact model's answers: a result file, or a directory of transcripts")
    p.add_argument("--gate", help="the gate's verdict on the same results")
    p.add_argument("--context", type=int, default=0, help="the longest prompt must have at least so many tokens")
    p.add_argument("--json", help="write the findings")
    a = p.parse_args()
    runs = results.read(a.results, a.prompts)
    reports, whole = check(runs, Text(a.tokenizer) if a.tokenizer else None, results.read(a.reference) if a.reference else None,
                           json.loads(Path(a.gate).read_text()) if a.gate else None, a.context)
    for q in reports:
        n = fewest_different(q.run.tokens)
        print(f"{'FAIL' if q.fails else 'WARN' if q.warns else 'same' if q.same else 'ok  '} {label(q.run):28} {len(q.run.prompt):7,} + {len(q.run.tokens):5,} tokens"
              + (" as above" if q.same else (f", variety {n:2}" if n else "") + (f", codes {q.codes}" if q.codes else "")))
        for x in q.fails + q.warns:
            print(f"         {x}")
    for x in whole:
        print(f"FAIL {x}")
    fails, warns = sum(bool(q.fails) for q in reports) + len(whole), sum(bool(q.warns and not q.fails) for q in reports)
    uncounted = sum(r.range_errors is None for r in runs)
    print(f"{len(runs)} runs: {fails} failures, {warns} warnings" + (f"; range errors not known for {uncounted} of them" if uncounted else "") + ("" if a.tokenizer else "; hidden codes not looked for (--tokenizer)"))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(passed=not fails, failures=whole, runs=[dict(name=label(q.run), prompt=len(q.run.prompt), tokens=len(q.run.tokens), fails=q.fails, warns=q.warns, codes=q.codes) for q in reports]), indent=1) + "\n")
    sys.exit(bool(fails))


if __name__ == "__main__":
    main()
