#!/usr/bin/env python3
"""The token gate: are the wafer's greedy tokens those of the exact model? (needs torch; memory: ref/model.py)

    python models/deepseek_v2_lite/tests/gate.py --model MODEL --tokens tokens.json --out gate.json

The golden chain (the model's formulas, f32 everywhere) reads the prompt and the wafer's OWN tokens; at every step it says which token
it would have chosen. A step is
    equal        the wafer's token is golden's argmax
    tie          it is golden's runner-up, at most --margin logits below: the two are closer than the official chain's own rounding
    fail         anything else
The gate passes if no step fails. Strict equality is reported as well, with the list of the steps that differ.
tokens.json: {name: {"prompt": [...], "generated": [...]}} (tests/run_wafer.py), or the service's record (.jsonl, serve/main.py --record), or a
directory of transcripts (experiments/E1-numerics) to see where another chain stands against the same yardstick.
--dev mps (or cuda) does the same on a GPU in minutes instead of hours; same formulas, checked against the CPU while it runs.
--quant int8cb judges against the exact model with the wafer's 8-bit weights (int8c: those up to 22 December 2026): that separates the wafer's arithmetic from the weights' rounding.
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
from models.deepseek_v2_lite.ref.model import Model, Trace, Weights              # noqa: E402
from models.deepseek_v2_lite.ref.reader import Reader                            # noqa: E402


SAVE = 16000                                          # tokens between two saved states while a prompt is read


def digest(ids):
    return hashlib.sha256(str(list(ids)).encode()).hexdigest()[:16]


def read_prompt(m: Model, prompt, chunk: int, keep: Path, log=print):
    """Bring the model to the state before the prompt's last token. keep: directory of states of earlier runs, or None; the longest one
    whose tokens the prompt starts with is taken up (the turns of a conversation share most of their prompts)."""
    n, at = len(prompt) - 1, 0
    for f in keep.glob(f"{m.numerics}{m.w.quant}-*.pt") if keep and keep.exists() else ():
        _, k, h = f.stem.split("-")
        if at < int(k) <= n and digest(prompt[:int(k)]) == h:
            at, best = int(k), f
    m.reset()
    if at:
        m.restore(torch.load(best))
    if at == n:
        return
    def save(upto):
        keep.mkdir(parents=True, exist_ok=True)
        f = keep / f"{m.numerics}{m.w.quant}-{upto}-{digest(prompt[:upto])}.pt"
        torch.save(m.state(), f.with_suffix(".part"))
        f.with_suffix(".part").rename(f)                                 # a killed job leaves no half file under a name that is read
        return f

    tr, t, last = Trace(), time.time(), None
    for a in range(at, n, chunk):
        m.forward(prompt[a:min(a + chunk, n)], tr, last_only=True)
        tr.experts.clear(); tr.router.clear()
        if keep and a + chunk < n and (a + chunk) // SAVE > a // SAVE:     # long readings can be taken up again
            f = save(a + chunk)
            if last:
                last.unlink()
            last = f
        if (a - at) // chunk % 4 == 3:
            log(f"  prompt {a + chunk}/{n}, {time.time() - t:.0f} s, {len(tr.stats)} statistics", flush=True)
    top = [max(max(x) for x in tr.stats[k]) if k == "top_score_max" else min(min(x) for x in tr.stats[k]) for k in ("top_score_max", "top_score_min")]
    log(f"  prompt read from {at} to {n}, {time.time() - t:.0f} s; largest score of a head between {top[1]:.1f} and {top[0]:.1f} nats", flush=True)
    if keep and n - at >= 2000:
        save(n)
        if last:
            last.unlink()


def judge(m: Model, prompt, gen, margin: float, chunk: int, keep=None):
    """One conversation turn. Returns the report (positions count generated tokens from 0)."""
    read_prompt(m, prompt, chunk, keep)
    ids = [prompt[-1]] + list(gen[:-1])
    return verdict((row for a in range(0, len(ids), chunk) for row in m.forward(ids[a:a + chunk])), gen, margin)


def verdict(rows, gen, margin: float):
    """rows: golden's logits at every step, gen: the wafer's tokens."""
    diff, gaps = [], []
    for i, (row, tok) in enumerate(zip(rows, gen, strict=True)):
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
    p.add_argument("--quant", default="none")
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--keep", type=Path, help="directory for the states after the prompts (6 GB for 131,072 tokens)")
    p.add_argument("--dev", help="cuda, mps: that GPU reads all texts together, layer by layer (ref/reader.py); --chunk and --keep have no meaning then")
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
    runs = {name: r for name, r in runs.items() if not a.only or name in a.only}
    rep = {}
    if a.dev:
        assert a.numerics == "golden" and not a.prompts_only
        rows = Reader(a.model, a.dev, a.quant).read([r["prompt"] + r["generated"][:-1] for r in runs.values()], [len(r["prompt"]) - 1 for r in runs.values()])
    else:
        m = Model(Weights(a.model, quant=a.quant), a.numerics)
    for name, r in runs.items():
        t = time.time()
        if a.prompts_only:
            print(name, len(r["prompt"]), "tokens", flush=True)
            read_prompt(m, r["prompt"], a.chunk, a.keep)
            continue
        rep[name] = verdict(next(rows), r["generated"], a.margin) if a.dev else judge(m, r["prompt"], r["generated"], a.margin, a.chunk, a.keep)
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in rep[name].items() if k != "differences") + f"  ({time.time() - t:.0f} s)", flush=True)
        for d in rep[name]["differences"]:
            print("   ", d, flush=True)
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    n = {k: sum(r[k] for r in rep.values()) for k in ("tokens", "equal", "ties", "fails")}
    print(json.dumps(n), "PASS" if n["fails"] == 0 else "FAIL", flush=True)
    sys.exit(n["fails"] != 0)


if __name__ == "__main__":
    main()
