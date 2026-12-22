"""The token gate (tests/gate.py) for long prompts: the prompt is read once, in chunks, with the reference's cache (K,
V, index blocks, GDN states), then the reply is judged by teacher forcing from the state at the prompt's end. The
reference chooses a position's blocks as the wafer's pool does.

    python -m models.qwen4.tests.gate_long --model M --spec "e=..,s=..,t=..,k=e4m3,b=..,h=.." --runs result.json
      --names long_8000@0,long_32000@0 --out gate_long.json [--threads 12] [--chunk 4096] [--expert-ties 0.01]

--select pool (the default): the blocks of a position are those ref/qsa_engine.pool_choice picks with
host/pool.production_constants of the layer (one histogram, interpolated threshold, at most 40 per page), so that a
step where the exact top 512 and the pool's choice differ by the blocks at the threshold is no false failure;
--select exact: the exact top 512 (gate.py's reference). A step passes as in gate.py: the wafer's token is among the
reference's tied maxima (strict) or within GATE_DELTA logits (near tie); --expert-ties: a failure is tried again with
one 8th/9th expert swap, from a copy of the state at the prompt's end.
Results are written after every text.
A text that starts with the whole text judged before it (the next turn of a conversation in a service's record) goes
on from that one's state instead of being read again; --reread: every text from position 0.
"""
import argparse, copy, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.host.pool import production_constants             # noqa: E402
from models.qwen4.ref.formats import Rounded                       # noqa: E402
from models.qwen4.ref.model import Model, Weights                  # noqa: E402
from models.qwen4.ref.qsa_engine import pool_choice                # noqa: E402
from models.qwen4.tests.gate import GATE_DELTA, TOKENS, Forced, judge, load_runs   # noqa: E402


def pool_select(p, s):
    """ref/model.Model's `select`: the pool's choice in the layer whose prefix is p ("layers.3.self_attn.",
    "mtp.layers.0.self_attn.")"""
    width, limit = production_constants(int(p.split(".")[1]) if p.startswith("layers.") else "M")
    return torch.from_numpy(pool_choice(s.float().numpy(), width, limit)).long()


def read_prompt(m, ids, n, chunk, st=None):
    """the state after positions 0 .. n - 1; st: a state to go on from if its positions are the first ones of ids
    (changed in place)"""
    if st is None or st["n"] > n or st["ids"] != ids[:st["n"]]: st = m.new_state()
    for a in range(st["n"], n, chunk): m.forward(ids[a:min(a + chunk, n)], st, last_only=True)
    return st


def expert_ties(m, st0, ids, n0, fails, eps, most=6):
    """gate.expert_ties, each try from a copy of the state at position n0 - 2 (the reply's teacher forcing starts at the
    prompt's last token, n0 - 1)"""
    f = Forced(m)
    orig = Model.moe
    Model.moe = lambda self, l, p, x: f(self, l, p, x)
    out = []
    try:
        for s in fails:
            i = s["step"]
            f.force = {}
            m.forward(ids[n0 - 1:n0 + i], copy.deepcopy(st0))
            cand = sorted((float(f.gaps[l][i]), l) for l in f.gaps if float(f.gaps[l][i]) < eps)[:most]
            for g, l in cand:
                f.force = {l: [i]}
                z = m.forward(ids[n0 - 1:n0 + i], copy.deepcopy(st0))[i, :TOKENS]
                gap = float(z.max() - z[s["token"]])
                if gap <= GATE_DELTA:
                    out.append(dict(s, layer=l, router_gap=round(g, 5), gap_after=round(gap, 4)))
                    break
    finally: Model.moe = orig
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--spec", default="")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--expert-ties", type=float, default=0.0)
    ap.add_argument("--select", choices=("pool", "exact"), default="pool")
    ap.add_argument("--reread", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    base = Weights(a.model)
    m = Model(Rounded(base, a.spec) if a.spec else base, select=pool_select if a.select == "pool" else None)
    runs = load_runs(a.runs)
    res = {}
    t0 = time.time()
    st = None
    for name in a.names.split(","):
        r = runs[name]
        ids = r["prompt"] + r["generated"]
        n0 = len(r["prompt"])
        if hasattr(m.w, "first_reply"): m.w.first_reply = n0 - 1
        had = st
        st = read_prompt(m, ids, n0 - 1, a.chunk, None if a.reread else st)
        print(f"{name}: {n0 - 1} prompt positions read{' (going on from the text before)' if st is had else ''}, {time.time() - t0:.0f} s",
            flush=True)
        st0 = copy.deepcopy(st) if a.expert_ties else None
        z = m.forward(ids[n0 - 1:-1], st)  # logits after each prefix that ends at the prompt's last token or later
        steps = judge(z, torch.tensor(r["generated"]))
        v = res[name] = dict(prompt=n0, steps=len(steps), strict=sum(s["strict"] for s in steps),
            near=sum(s["near"] for s in steps), fails=[s for s in steps if not s["near"]],
            near_ties=[s for s in steps if s["near"] and not s["strict"]])
        if a.expert_ties and v["fails"]:
            et = expert_ties(m, st0, ids, n0, v["fails"], a.expert_ties)
            done = {s["step"] for s in et}
            v["expert_ties"] = et
            v["fails"] = [s for s in v["fails"] if s["step"] not in done]
        print(f"{name}: {len(steps)} tokens, strict {v['strict']}, with near ties {v['near']}, expert near ties {len(v.get('expert_ties', []))}, failed {len(v['fails'])} "
            f"{[(s['step'], s['gap'], s['rank']) for s in v['fails']]}; {time.time() - t0:.0f} s", flush=True)
        n = sum(x["steps"] for x in res.values())
        f = sum(len(x["fails"]) for x in res.values())
        et = sum(len(x.get("expert_ties", [])) for x in res.values())
        Path(a.out).write_text(json.dumps(dict(spec=a.spec, select=a.select, delta=GATE_DELTA,
            expert_ties_below=a.expert_ties, texts=res, tokens=n, failed=f, expert_near_ties=et), indent=1))
    print(f"GATE: {f} of {n} tokens failed (near ties within {GATE_DELTA} pass"
        + (f"; {et} more are expert near ties, router gap below {a.expert_ties})" if a.expert_ties else ")"))
