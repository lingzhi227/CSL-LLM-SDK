#!/usr/bin/env python3
"""The token gate: are the wafer's greedy tokens those of the exact model? (needs torch and about 45 GB of RAM; 60 GB at 130,000 tokens)

    python models/gptoss20b/tests/gate.py --model MODEL --tokens tokens.json --out gate.json

The golden chain (the model's formulas, f32 everywhere) reads the prompt and the wafer's OWN tokens; at every step it says which token
it would have chosen. A step is
    equal        the wafer's token is golden's argmax
    tie          it is golden's runner-up, at most --margin logits below: the two are closer than the official chain's own rounding
    fail         anything else
The gate passes if no step fails. Strict equality is reported as well, with the list of the steps that differ.
tokens.json: {name: {"prompt": [...], "generated": [...]}} (tests/run_wafer.py), or the service's record (.jsonl, serve/main.py --record), or a
directory of transcripts (experiments/E1-numerics) to see where the official chain stands against the same yardstick.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gptoss20b.ref.model import Model, Trace, Weights              # noqa: E402


def digest(ids):
    return hashlib.sha256(str(list(ids)).encode()).hexdigest()[:16]


def read_prompt(m: Model, prompt, chunk: int, keep: Path, log=print):
    """Bring the model to the state before the prompt's last token. keep: directory of states of earlier runs, or None; the longest one
    whose tokens the prompt starts with is taken up (the turns of a conversation share most of their prompts)."""
    n, at = len(prompt) - 1, 0
    for f in keep.glob(f"{m.numerics}-*.pt") if keep and keep.exists() else ():
        _, k, h = f.stem.split("-")
        if at < int(k) <= n and digest(prompt[:int(k)]) == h:
            at, best = int(k), f
    m.reset()
    if at:
        m.restore(torch.load(best))
    if at == n:
        return
    tr, t = Trace(), time.time()
    for a in range(at, n, chunk):
        m.forward(prompt[a:min(a + chunk, n)], tr, last_only=True)
        tr.experts.clear(); tr.router.clear()
        if (a - at) // chunk % 4 == 3:
            log(f"  prompt {a + chunk}/{n}, {time.time() - t:.0f} s, largest score - sink {max(tr.stats['score_minus_sink_max']):.1f} nats", flush=True)
    log(f"  prompt read from {at} to {n}, {time.time() - t:.0f} s; " + ", ".join(f"{k} {max(v):.4g}" for k, v in tr.stats.items() if k.endswith("max")), flush=True)
    if keep and n - at >= 2000:
        keep.mkdir(parents=True, exist_ok=True)
        torch.save(m.state(), keep / f"{m.numerics}-{n}-{digest(prompt[:n])}.pt")


def judge(m: Model, prompt, gen, margin: float, chunk: int, keep=None):
    """One conversation turn. Returns the report (positions count generated tokens from 0)."""
    read_prompt(m, prompt, chunk, keep)
    ids = [prompt[-1]] + list(gen[:-1])
    diff, gaps = [], []
    for a in range(0, len(ids), chunk):
        z = m.forward(ids[a:a + chunk])
        for i in range(a, min(a + chunk, len(ids))):
            row, tok = z[i - a], gen[i]
            top = torch.topk(row, 2)
            gaps.append(float(top.values[0] - top.values[1]))
            if int(top.indices[0]) != tok:
                below = float(top.values[0] - row[tok])
                diff.append(dict(step=i, wafer=tok, golden=int(top.indices[0]), below=round(below, 4),
                                 runner_up=int(top.indices[1]) == tok, ok=int(top.indices[1]) == tok and below <= margin))
    return dict(tokens=len(gen), equal=len(gen) - len(diff), ties=sum(d["ok"] for d in diff), fails=sum(not d["ok"] for d in diff),
                close_calls=sum(g <= margin for g in gaps), differences=diff)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--numerics", default="golden")
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--keep", type=Path, help="directory for the states after the prompts (6 GB for 131,072 tokens)")
    p.add_argument("--prompts-only", action="store_true", help="read the prompts and keep their states; nothing is judged")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    src = Path(a.tokens)
    if src.is_dir():
        runs = {f.stem: json.loads(f.read_text()) for f in sorted(src.glob("*.json"))}
    elif src.suffix == ".jsonl":
        runs = {f"request {i + 1}": json.loads(x) for i, x in enumerate(src.read_text().splitlines())}
    else:
        runs = json.loads(src.read_text())
    m, rep = Model(Weights(a.model, verbose=False), a.numerics), {}
    for name, r in runs.items():
        if a.only and name not in a.only:
            continue
        t = time.time()
        if a.prompts_only:
            print(name, len(r["prompt"]), "tokens", flush=True)
            read_prompt(m, r["prompt"], a.chunk, a.keep)
            continue
        rep[name] = judge(m, r["prompt"], r["generated"], a.margin, a.chunk, a.keep)
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in rep[name].items() if k != "differences") + f"  ({time.time() - t:.0f} s)", flush=True)
        for d in rep[name]["differences"]:
            print("   ", d, flush=True)
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    n = {k: sum(r[k] for r in rep.values()) for k in ("tokens", "equal", "ties", "fails")}
    print(json.dumps(n), "PASS" if n["fails"] == 0 else "FAIL", flush=True)
    sys.exit(n["fails"] != 0)


if __name__ == "__main__":
    main()
