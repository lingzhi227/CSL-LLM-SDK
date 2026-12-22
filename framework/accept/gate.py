"""The token gate: are the wafer's greedy tokens those of the exact model? The part that is the same for every model; a model adds its reference (below).

The exact model reads the prompt and the wafer's OWN tokens; at every step it says which token it would have chosen. A step is
    equal        the wafer's token is the exact model's first choice
    tie          it is its second choice, at most --margin logits below the first
    fail         anything else
The gate passes if every run of the file has been judged and no step fails.

A model's gate (models/<model>/tests/gate.py) is its reference and one call:

    class Exact:
        name = "golden-bf16"                     # arithmetic and weights: a state kept for one is never used for another
        where = "mps, torch 2.12"                # optional: the device and software that judge, recorded with every verdict
        def reset(self): ..                      # position 0
        def read(self, ids): ..                  # go on over these tokens
        def logits(self, ids): ..                # the same, and the logits behind every one of them, [len(ids), vocabulary], an array or a tensor on any device
        def save(self, file): ..                 # the state after what has been read, with its tensors on the CPU: another machine may go on with it
        def load(self, file): ..
    gate.main(lambda p: p.add_argument("--model", required=True), lambda a: Exact(a.model))

    python models/<model>/tests/gate.py --tokens tokens.json --out gate.json --keep STATES --model MODEL

Long prompts take hours on a CPU, so nothing is done twice and nothing is claimed that has not happened:
  * --keep: the state after a long prompt is kept, and while it is read every 16,000 tokens. A file gets its name only when it is complete. The next run takes the longest
    state whose tokens the prompt starts with (the turns of a conversation share most of theirs).
  * the verdicts are written after every run of the file, and taken over by the next start if prompt, tokens, reference and margin are the same.
  * OUT.done is written only when everything is judged, with PASS or FAIL in it. A job that was killed leaves none.
  * the exit status is 0 for a pass only: 1 if a step fails, 2 if something has not been judged.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from framework.accept import results
from framework.accept.results import digest, key_of

SAVE = 16000                                                                 # tokens between two saved states while a prompt is read
LONG = 2000                                                                  # shorter readings are not worth a file


class States:
    """Saved states of one reference: {name}-{number of tokens}-{their digest}.state after a prompt, .mid in the middle of one (removed when the prompt is read)"""

    def __init__(self, ref, folder):
        self.ref, self.folder = ref, Path(folder) if folder else None

    def best(self, ids):
        """(tokens read, file) of the longest state that `ids` starts with."""
        found = (0, None)
        files = [f for end in ("state", "mid") for f in self.folder.glob(f"{self.ref.name}-*.{end}")] if self.folder and self.folder.exists() else []
        for f in files:
            n, d = f.stem[len(self.ref.name) + 1:].split("-")
            if found[0] < int(n) <= len(ids) and digest(ids[:int(n)]) == d:
                found = (int(n), f)
        return found

    def save(self, ids, end="state"):
        self.folder.mkdir(parents=True, exist_ok=True)
        f = self.folder / f"{self.ref.name}-{len(ids)}-{digest(ids)}.{end}"
        part = f.with_suffix(".part")
        self.ref.save(part)
        os.replace(part, f)
        return f


def read_prompt(ref, states: States, ids, chunk, say=print):
    """The reference after these tokens."""
    at, f = states.best(ids)
    ref.reset()
    if f:
        ref.load(f)
        say(f"  state after {at:,} tokens taken from {f.name}")
    start, t0, last = at, time.time(), f if f and f.suffix == ".mid" else None
    for a in range(at, len(ids), chunk):
        b = min(a + chunk, len(ids))
        ref.read(ids[a:b])
        if states.folder and b < len(ids) and b // SAVE > a // SAVE:
            new = states.save(ids[:b], "mid")
            if last:
                last.unlink()
            last = new
        if (a - start) // chunk % 4 == 3:
            dt = time.time() - t0
            say(f"  {b:,} of {len(ids):,} tokens read, {dt:.0f} s, about {dt * (len(ids) - b) / (b - start):.0f} s to go at this speed or longer")
    if states.folder and (last or len(ids) - start >= LONG):
        states.save(ids)
        if last:
            last.unlink()


def to_numpy(z):
    """f32 array of logits; a tensor is fetched from its device."""
    return np.asarray(z.detach().to("cpu").float().numpy() if hasattr(z, "detach") else z, np.float32)


def judge(ref, states, run, margin, chunk, say=print):
    """The verdict on one run. Steps count generated tokens from 0."""
    read_prompt(ref, states, run.prompt[:-1], chunk, say)
    ids, tokens, diff, close = [run.prompt[-1]] + list(run.tokens[:-1]), np.asarray(run.tokens), [], 0
    for a in range(0, len(ids), chunk):
        z = to_numpy(ref.logits(ids[a:a + chunk]))
        tok, n = tokens[a:a + chunk], np.arange(len(z))
        if not np.isfinite(z).all():
            raise SystemExit(f"{run.name}: the reference itself gives logits that are no numbers, at step {a} or after")
        first, own = z.argmax(-1), z[n, tok]
        below = z[n, first] - own
        rank = (z > own[:, None]).sum(-1) + ((z == own[:, None]) & (np.arange(z.shape[1]) < tok[:, None])).sum(-1)            # 0: first choice; equal logits: the smaller id first
        best = np.partition(z, -2, -1)[:, -2:]
        close += int((best[:, 1] - best[:, 0] <= margin).sum())
        diff += [dict(step=int(a + i), wafer=int(tok[i]), exact=int(first[i]), below=round(float(below[i]), 4), choice=int(rank[i]) + 1, ok=bool(rank[i] == 1 and below[i] <= margin))
                 for i in np.flatnonzero(rank)]
    ties = sum(d["ok"] for d in diff)
    return dict(tokens=len(ids), equal=len(ids) - len(diff), ties=ties, fails=len(diff) - ties, close_calls=close, differences=diff)


def put(path, text):
    tmp = Path(f"{path}.part")
    tmp.write_text(text)
    os.replace(tmp, path)


def gate(runs, ref, out, keep=None, margin=0.5, chunk=1024, only=None, say=lambda m: print(m, flush=True)) -> int:
    """Judge the runs (one verdict for equal outputs), write `out` and, at the end, `out`.done. Returns the exit status."""
    out, done, states = Path(out), Path(f"{out}.done"), States(ref, keep)
    done.unlink(missing_ok=True)
    old = json.loads(out.read_text()) if out.exists() else {}
    known = old.get("runs", {}) if (old.get("reference"), old.get("margin")) == (ref.name, margin) else {}
    wanted = {key_of(r.prompt, r.tokens): r for r in reversed(runs) if r.tokens}                                             # the first run with this output gives the name
    verdicts = {k: v for k, v in known.items() if k in wanted}
    empty = [r.name for r in runs if not r.tokens]

    def report():
        total = {k: sum(v[k] for v in verdicts.values()) for k in ("tokens", "equal", "ties", "fails")}
        complete = bool(wanted) and not empty and len(verdicts) == len(wanted)
        put(out, json.dumps(dict(complete=complete, passed=complete and total["fails"] == 0, reference=ref.name, margin=margin, total=total, empty=empty, runs=verdicts), indent=1) + "\n")
        return complete, total

    for k, r in reversed(wanted.items()):
        if (only and r.name not in only) or k in verdicts:
            if k in verdicts: say(f"{r.name}: judged before")
            continue
        t0 = time.time()
        v = verdicts[k] = dict(name=r.name, prompt=len(r.prompt), where=getattr(ref, "where", ""), **judge(ref, states, r, margin, chunk, say))
        say(f"{r.name}: {len(r.prompt):,} + {v['tokens']} tokens: {v['equal']} equal, {v['ties']} ties, {v['fails']} fails ({time.time() - t0:.0f} s)")
        for d in v["differences"][:20]:
            say(f"    step {d['step']}: wafer {d['wafer']}, exact {d['exact']}; the wafer's is choice {d['choice']}, {d['below']} below{'' if d['ok'] else '   FAIL'}")
        report()
    complete, total = report()
    word = "PASS" if complete and total["fails"] == 0 else "FAIL" if total["fails"] else "INCOMPLETE"
    say(f"{json.dumps(total)} {word}" + (f"; runs without tokens: {empty}" if empty else "") + (f"; judged: {len(verdicts)} of {len(wanted)} outputs" if len(verdicts) < len(wanted) else ""))
    if complete:
        put(done, word + "\n")
    return dict(PASS=0, FAIL=1, INCOMPLETE=2)[word]


def main(options, reference):
    """options(parser): the model's own arguments; reference(args): its exact model."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", required=True, help="what the run script wrote, or a service's record (framework/accept/results.py)")
    p.add_argument("--prompts", help="the prompts, if the results have only their names")
    p.add_argument("--out", required=True)
    p.add_argument("--keep", help="directory for the states after long prompts (gigabytes each)")
    p.add_argument("--only", nargs="*", help="judge only these prompts now")
    p.add_argument("--prompts-only", action="store_true", help="read the prompts and keep their states (--keep); nothing is judged")
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--chunk", type=int, default=1024, help="tokens read at once; a reference that converts its weights on every call is slow with small ones")
    options(p)
    a = p.parse_args()
    runs, ref = results.read(a.tokens, a.prompts), reference(a)
    if a.prompts_only:
        for r in {tuple(r.prompt): r for r in runs if not a.only or r.name in a.only}.values():
            print(f"{r.name}: {len(r.prompt):,} tokens", flush=True)
            read_prompt(ref, States(ref, a.keep), r.prompt[:-1], a.chunk, lambda m: print(m, flush=True))
        sys.exit(0)
    sys.exit(gate(runs, ref, a.out, a.keep, a.margin, a.chunk, a.only))
