"""The token gate (memory gate-decision; docs/design.md): is every token the wafer generated the reference's choice on
the wafer's own prefix?

    python models/qwen4/tests/gate.py --model M --spec "e=dir:Q,s=dir:Q,t=dir:T,k=e4m3,b=..,h=.." --runs result.json
      --out gate.json [--threads 12]

result.json: {name: {"prompt": ids, "generated": ids}} as the host wrote it, or the service's record (serve/main.py
--record, a .jsonl file: one request a line, named request01, request02, ..).
--longest N: only the texts of at most N positions (prompt and reply); a longer one is listed for tests/gate_long.py,
whose reference chooses the blocks as the pool does (the pool reads every block up to 2,048 positions, so up to there
both references are the same). The reference is ref/model.py with the weights in the wafer's formats (ref/formats.py
`spec`), so that only the order of the arithmetic differs; with
--spec "" it is the exact model (then the share of other choices measures the formats, not the engine). One pass of
  teacher forcing per text.
A step passes if the wafer's token is among the reference's tied maxima (strict), or is within GATE_DELTA logits of
the maximum (near tie). Both are reported, and every step that fails, with its margin and rank.
--expert-ties EPS: a step that fails is tried again with, in one layer whose router gap between the 8th and the 9th
expert is below EPS at that position, the 9th expert in the place of the 8th (one layer at a time, the closest first,
at most 6); if that brings the wafer's token within GATE_DELTA, the step is an "expert near tie": the engine's
arithmetic, not bit-equal to the reference's, chose the other expert. Reported apart, with the layer and its router
gap; it does not hide a fault that moves tokens by whole logits everywhere.
"""
import argparse, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref.formats import Rounded                       # noqa: E402
from models.qwen4.ref.model import Model, Weights                  # noqa: E402

GATE_DELTA = 0.5
import torch.nn.functional as F                                    # noqa: E402
TOKENS = 248077  # real tokens; the checkpoint's further rows are padding (gen/strip.py)


def judge(z, tok):
    """z [T][vocab] logits after each prefix, tok [T] the wafer's tokens"""
    z = z[:, :TOKENS]
    top = z.max(-1).values
    mine = z.gather(1, tok[:, None])[:, 0]
    gap = (top - mine).tolist()
    rank = (z > mine[:, None]).sum(-1).tolist()
    return [dict(step=i, token=int(t), gap=round(g, 4), rank=int(r), strict=g == 0, near=g <= GATE_DELTA)
        for i, (t, g, r) in enumerate(zip(tok.tolist(), gap, rank))]


class Forced:
    """ref/model.Model.moe with, per layer, positions whose 8th expert is replaced by the 9th; records the router
    gaps"""
    def __init__(self, m): self.m, self.force, self.gaps = m, {}, {}
    def __call__(self, model, l, p, x):
        w = model.w
        z = F.linear(x, w(p + "gate.weight"))
        pr = torch.softmax(z, -1)
        s = z.sort(-1, descending=True)
        self.gaps[l] = s.values[:, 7] - s.values[:, 8]
        top = s.indices[:, :8].clone()
        for pos in self.force.get(l, ()): top[pos, 7] = s.indices[pos, 8]
        p8 = pr.gather(1, top)
        p8 = p8 / p8.sum(-1, keepdim=True)
        sh = F.linear(F.silu(F.linear(x, w(p + "shared_expert.gate_proj.weight"))) * F.linear(x,
            w(p + "shared_expert.up_proj.weight")), w(p + "shared_expert.down_proj.weight"))
        y = torch.sigmoid(F.linear(x, w(p + "shared_expert_gate.weight"))) * sh
        for e in top.unique().tolist():
            t, k = torch.where(top == e)
            y.index_add_(0, t, w.expert_out(l, e, x[t]) * p8[t, k, None])
        return y


def expert_ties(m, ids, n0, fails, eps, most=6):
    """fails: steps of judge() that failed; returns those that pass with one 8th/9th swap"""
    f = Forced(m)
    orig = Model.moe
    Model.moe = lambda self, l, p, x: f(self, l, p, x)
    out = []
    try:
        for s in fails:
            pos = n0 - 1 + s["step"]
            f.force = {}
            m.forward(ids[:pos + 1])
            cand = sorted((float(f.gaps[l][pos]), l) for l in f.gaps if float(f.gaps[l][pos]) < eps)[:most]
            for g, l in cand:
                f.force = {l: [pos]}
                z = m.forward(ids[:pos + 1])[pos, :TOKENS]
                gap = float(z.max() - z[s["token"]])
                if gap <= GATE_DELTA:
                    out.append(dict(s, layer=l, router_gap=round(g, 5), gap_after=round(gap, 4)))
                    break
    finally: Model.moe = orig
    return out


def load_runs(path):
    """{name: {"prompt": ids, "generated": ids}} of a result.json, or of a service's record (.jsonl, one request a line:
    request01, ..)"""
    t = Path(path).read_text()
    if str(path).endswith(".jsonl"):
        return {f"request{i:02}": json.loads(l) for i, l in enumerate((l for l in t.splitlines() if l.strip()), 1)}
    return json.loads(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--spec", default="")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--expert-ties", type=float, default=0.0)
    ap.add_argument("--longest", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    base = Weights(a.model)
    m = Model(Rounded(base, a.spec) if a.spec else base)
    res = {}
    t0 = time.time()
    runs = load_runs(a.runs)
    longer = [k for k, r in runs.items() if a.longest and len(r["prompt"]) + len(r["generated"]) > a.longest]
    if longer:
        print(f"longer than {a.longest} positions, for tests/gate_long.py --names {','.join(longer)}", flush=True)
    for name, r in runs.items():
        if name in longer: continue
        ids = r["prompt"] + r["generated"]
        n0 = len(r["prompt"])
        st = m.new_state()
        if hasattr(m.w, "first_reply"): m.w.first_reply = n0 - 1
        z = m.forward(ids[:-1], st)[n0 - 1:]  # logits after each prefix that ends at a prompt's last token or later
        steps = judge(z, torch.tensor(r["generated"]))
        res[name] = dict(steps=len(steps), strict=sum(s["strict"] for s in steps), near=sum(s["near"] for s in steps),
            fails=[s for s in steps if not s["near"]], near_ties=[s for s in steps if s["near"] and not s["strict"]])
        if a.expert_ties and res[name]["fails"]:
            et = expert_ties(m, ids, n0, res[name]["fails"], a.expert_ties)
            done = {s["step"] for s in et}
            res[name]["expert_ties"] = et
            res[name]["fails"] = [s for s in res[name]["fails"] if s["step"] not in done]
        print(f"{name}: {len(steps)} tokens, strict {res[name]['strict']}, with near ties {res[name]['near']}, expert near ties {len(res[name].get('expert_ties', []))}, failed {len(res[name]['fails'])}; {time.time() - t0:.0f} s",
            flush=True)
    n = sum(v["steps"] for v in res.values())
    f = sum(len(v["fails"]) for v in res.values())
    et = sum(len(v.get("expert_ties", [])) for v in res.values())
    Path(a.out).write_text(json.dumps(dict(spec=a.spec, delta=GATE_DELTA, expert_ties_below=a.expert_ties, texts=res,
        tokens=n, failed=f, expert_near_ties=et), indent=1))
    print(f"GATE: {f} of {n} tokens failed (near ties within {GATE_DELTA} pass"
        + (f"; {et} more are expert near ties, router gap below {a.expert_ties})" if a.expert_ties else ")"))
