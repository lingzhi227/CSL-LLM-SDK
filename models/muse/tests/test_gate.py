"""The gate against texts whose verdict is known: python models/muse/tests/test_gate.py GGUF TRANSCRIPTS WORKDIR [--only chat,code] [--new 48]

Runs as tests/run_wafer.py would write them, made from the golden transcripts, with logits from the emulation of the wafer's arithmetic (experiments/E1-numerics/emulate.py, everything on):
  1. the golden tokens themselves, twice (guesses 0 and 24): 0 failures, identical, exit 0, a small logit difference
  2. tampered: golden's third choice in one place, golden's second choice at more than 0.5 in the last place: both must be failures with the right rank and gap, nothing before them; NOT identical; exit 1
  3. the last token replaced by a second choice at most 0.5 behind (where a text has one): near tie, no failure
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "models/muse/experiments/E1-numerics")]
from emulate import Wafer                                                # noqa: E402
from models.muse.gen.pack import EH                                      # noqa: E402
from models.muse.ref.model import F32, GGUFWeights, cap                  # noqa: E402

ap = argparse.ArgumentParser()
for n in ("gguf", "transcripts", "work"): ap.add_argument(n)
ap.add_argument("--only", default="chat,code"); ap.add_argument("--new", type=int, default=48)
a = ap.parse_args()
work = Path(a.work)
work.mkdir(parents=True, exist_ok=True)
w, z = GGUFWeights(a.gguf), {n: np.load(Path(a.transcripts) / f"{n}.npz") for n in a.only.split(",")}


def wafer_logits(prompt, tokens):
    """2^EH times the head's sums on f16(h w), as the device logs them, for the wafer's own tokens"""
    m = Wafer(w, "all")
    ids = list(prompt) + list(tokens[:-1])
    s = m.new(1); s.cap = len(ids)
    h = m.forward([(s, ids)], logits=None).hidden[len(prompt) - 1:]
    x = m.f16(h * w.scale("norm.weight"), "head")
    return (m.product("lm_head.weight", x)[np.arange(len(tokens)), tokens] * F32(2.0 ** EH)).tolist()


def gate(name, runs):
    f = work / f"{name}.json"
    f.write_text(json.dumps(runs))
    (work / "prompts.json").write_text(json.dumps([dict(name=n, tokens=t["prompt"].tolist()) for n, t in z.items()]))
    r = subprocess.run([sys.executable, str(ROOT / "models/muse/tests/gate.py"), str(f), "--gguf", a.gguf, "--prompts", str(work / "prompts.json"), "--out", str(work / f"{name}.gate.json")], capture_output=True, text=True)
    print(f"---- {name}: exit {r.returncode}\n{r.stdout}{r.stderr}", flush=True)
    return r.returncode, json.loads((work / f"{name}.gate.json").read_text())


run = lambda n, tokens, g, logits: dict(name=n, prompt=len(z[n]["prompt"]), guesses=g, tokens=[int(t) for t in tokens], logits=logits)
gold = {n: t["generated"][:a.new].tolist() for n, t in z.items()}
gl = {n: wafer_logits(z[n]["prompt"], gold[n]) for n in z}
rc, j = gate("golden", [run(n, gold[n], g, gl[n]) for n in z for g in (0, 24)])
assert rc == 0 and j["passed"] and j["total"] == dict(tokens=a.new * len(z), equal=a.new * len(z), near=0, failures=0), "the golden tokens must pass"
assert all(r["identical"] for r in j["runs"] if "identical" in r) and sum("identical" in r for r in j["runs"]) == len(z)
assert max(r["logit_difference"]["largest"] for r in j["runs"] if "logit_difference" in r) < 0.5, "the logits of the emulation are far from golden: wrong factor?"

runs, want = [], {}
for n, t in z.items():
    v = cap(t["top_values"][:a.new], 20.0)
    mid = a.new // 2
    last = a.new - 1
    while v[last, 0] - v[last, 1] <= 0.5: last -= 1                      # a place where the second choice is no near tie
    tok = gold[n][:last + 1]
    tok[mid], tok[last] = int(t["top_ids"][mid, 2]), int(t["top_ids"][last, 1])
    want[n] = (mid, float(v[mid, 0] - v[mid, 2]), last)
    runs += [run(n, gold[n][:last + 1], 0, None), run(n, tok, 24, None)]
rc, j = gate("tampered", runs)
assert rc == 1 and not j["passed"]
for n, (mid, gap, last) in want.items():
    bad = [r for r in j["runs"] if r["name"] == n and r.get("failures")][0]["unequal"]
    first = bad[0]
    assert first["index"] == mid and first["kind"] == "failure" and first["rank"] == 3 and abs(first["gap"] - gap) < 2e-2, (first, gap)
    assert bad[-1]["index"] == last and bad[-1]["kind"] == "failure", bad[-1]        # (golden's choice there may differ now: the text before it has changed)
    cmp = [r for r in j["runs"] if r["name"] == n and "identical" in r][0]
    assert not cmp["identical"] and cmp["differs_at"] == mid

runs, k = [], 0
for n, t in z.items():
    v = cap(t["top_values"], 20.0)
    near = [i for i in range(8, a.new * 4) if 0.02 < v[i, 0] - v[i, 1] < 0.48]
    if near:
        tok = t["generated"][:near[0] + 1].tolist()
        tok[-1] = int(t["top_ids"][near[0], 1])
        runs.append(run(n, tok, 0, None)); k += 1
if runs:
    rc, j = gate("near", runs)
    assert rc == 0 and j["total"]["near"] == k and j["total"]["failures"] == 0
rc, j = gate("empty", [])
assert rc == 1 and not j["passed"], "no runs must not pass"
print("test_gate: all as expected")
