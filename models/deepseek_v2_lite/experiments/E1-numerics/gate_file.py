"""A gate file like evidence/gate.json: the wafer's greedy tokens judged with the exact model, and with the exact formulas on the wafer's own 8-bit weights.

    python gate_file.py OUT none.pt int8cb.pt [none2.pt int8cb2.pt ...]        (evidence/gate.json: the prompts' pair, then the service's)

Pairs of topk.py chains on the same token file: golden (--quant none) and the same formulas with the wafer's weights (--quant int8cb, or int8c for
runs before 23 December). original_weights / <quant>_weights: per text and group (prompts, service) by the rule of tests/gate.py; differ: every step
where the second chain's first choice is not the wafer's token [text, step, wafer, chain, how far above]. judge.py gives the chains against golden.
"""
import json
import sys

import torch

MARGIN = 0.5


def judge(ref, gen):
    """The rule of tests/gate.py: equal = ref's first choice; tie = ref's runner-up at most MARGIN below; otherwise a fail."""
    ids, val = ref["indices"], ref["values"]
    eq = gen == ids[:, 0]
    tie = ~eq & (gen == ids[:, 1]) & (val[:, 0] - val[:, 1] <= MARGIN)
    fail = ~(eq | tie)
    steps = []
    for i in fail.nonzero().flatten().tolist():
        hit = (ids[i] == gen[i]).nonzero()
        below = round(float(val[i, 0] - val[i, int(hit[0])]), 4) if len(hit) else f"> {float(val[i, 0] - val[i, -1]):.3f}"
        steps.append(dict(step=i, wafer=int(gen[i]), golden=int(ids[i, 0]), below=below, runner_up=bool(gen[i] == ids[i, 1])))
    return dict(tokens=len(gen), equal=int(eq.sum()), ties=int(tie.sum()), fails=int(fail.sum()), failed_steps=steps)


def add(tot, n):
    for k in ("tokens", "equal", "ties", "fails"):
        tot[k] = tot.get(k, 0) + n[k]
    return tot


out_path, pts = sys.argv[1], sys.argv[2:]
OWN = torch.load(pts[1])["quant"] + "_weights"                     # int8cb_weights: the wafer judged on its own weights
res = {"original_weights": dict(prompts={}, service={}), OWN: dict(prompts={}, service={}), "differ": []}
n_steps = 0
for gold_f, cb_f in zip(pts[::2], pts[1::2]):
    G, C = torch.load(gold_f), torch.load(cb_f)
    assert G["quant"] == "none" and C["quant"] != "none"
    for t, g in G["texts"].items():
        c = C["texts"][t]
        gen = g["generated"]
        assert torch.equal(c["generated"], gen), t
        grp = "service" if t.startswith("service") else "prompts"
        res["original_weights"][grp][t] = judge(g, gen)
        res[OWN][grp][t] = judge(c, gen)
        n_steps += len(gen)
        for i in (c["indices"][:, 0] != gen).nonzero().flatten().tolist():
            hit = (c["indices"][i] == gen[i]).nonzero()
            res["differ"].append([t, i, int(gen[i]), int(c["indices"][i, 0]), round(float(c["values"][i, 0] - c["values"][i, int(hit[0])]), 4) if len(hit) else None])
for w in ("original_weights", OWN):
    r = res[w]
    for grp in ("prompts", "service"):
        r[grp + "_total"] = dict(tokens=0, equal=0, ties=0, fails=0)
        for n in r[grp].values():
            add(r[grp + "_total"], n)
    r["total"] = add(add({}, r["prompts_total"]), r["service_total"])
res["differ_summary"] = dict(steps=n_steps, differ=len(res["differ"]), largest_gap=max((d[4] for d in res["differ"] if d[4] is not None), default=None))
json.dump(res, open(out_path, "w"), indent=1)
for w in ("original_weights", OWN):
    print(w, {k: res[w][k] for k in ("prompts_total", "service_total", "total")})
print("differ", res["differ_summary"])
