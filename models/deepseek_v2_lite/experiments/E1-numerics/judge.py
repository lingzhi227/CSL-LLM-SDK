"""Each chain's first choice against golden's at the same steps, by the rule of tests/gate.py; the wafer's own tokens are judged too, as a check.

    python judge.py --golden none.pt --chains int8c.pt int8cb.pt ... --out judge.json

A step is equal (golden's first choice), a tie (golden's runner-up, at most --margin logits below) or a fail. The steps are those of the wafer's
answers (topk.py reads them with teacher forcing), so a chain is judged as if it had written the wafer's text up to that step.
"""
import argparse
import json
from pathlib import Path

import torch


def judge(g, choice, margin):
    ids, val = g["indices"], g["values"]
    eq = choice == ids[:, 0]
    tie = ~eq & (choice == ids[:, 1]) & (val[:, 0] - val[:, 1] <= margin)
    return eq, tie, ~(eq | tie)


def below(g, i, tok):
    hit = (g["indices"][i] == tok).nonzero()
    return round(float(g["values"][i, 0] - g["values"][i, int(hit[0])]), 3) if len(hit) else f"> {float(g['values'][i, 0] - g['values'][i, -1]):.3f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--golden", required=True)
    p.add_argument("--chains", nargs="+", required=True)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--out")
    a = p.parse_args()
    G = torch.load(a.golden)
    assert G["quant"] == "none"
    out = {}
    for name, f in [("wafer", None)] + [(None, f) for f in a.chains]:
        X = torch.load(f) if f else None
        name = name or X["quant"]
        tot, groups, failed = dict(tokens=0, equal=0, ties=0, fails=0), {}, []
        for text, g in G["texts"].items():
            choice = g["generated"] if X is None else X["texts"][text]["indices"][:, 0]
            assert X is None or torch.equal(X["texts"][text]["generated"], g["generated"]), text
            eq, tie, fail = judge(g, choice, a.margin)
            n = dict(tokens=len(choice), equal=int(eq.sum()), ties=int(tie.sum()), fails=int(fail.sum()))
            grp = groups.setdefault("service" if text.startswith("service") else "prompts", dict.fromkeys(tot, 0))
            for k in tot:
                tot[k] += n[k]; grp[k] += n[k]
            failed += [[text, i, int(choice[i]), int(g["indices"][i, 0]), below(g, i, int(choice[i]))] for i in fail.nonzero().flatten().tolist()]
        out[name] = dict(total=tot, **groups, failed=failed)
        print(f"{name:10} {tot}  prompts {groups.get('prompts')}  service {groups.get('service')}", flush=True)
    steps = {k: {(t, i) for t, i, *_ in v["failed"]} for k, v in out.items()}
    for k in out:
        out[k]["fails_shared_with_wafer"] = len(steps[k] & steps["wafer"])
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
