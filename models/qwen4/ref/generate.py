"""Greedy replies of the exact model, several prompts side by side (they share the reading of the weights). Continues
where it stopped.

    python models/qwen4/ref/generate.py --model MODEL --out OWN --new 500 [--prompts p.json] [--threads 12]

Writes <out>/<name>.json: {"prompt": ids, "generated": ids, "margin": first minus second logit of every generated
token, "text": reply}; "done" when the model ended its turn.
"""
import argparse, json, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref.chat import Chat, PROMPTS                    # noqa: E402
from models.qwen4.ref.model import Model, Weights                  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--new", type=int, default=500)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chat = Chat(a.model)
    m = Model(Weights(a.model))
    END = (chat.end, chat.eos)
    runs = {}
    for n, (effort, text) in PROMPTS.items():
        if a.only and n not in a.only: continue
        f = out / f"{n}.json"
        ids = chat.prompt(text, effort)
        old = json.loads(f.read_text()) if f.exists() else {"generated": [], "margin": []}
        if old.get("done") or len(old["generated"]) >= a.new: continue
        runs[n] = dict(prompt=ids, gen=old["generated"], margin=old["margin"], st=m.new_state(), feed=ids
            + old["generated"], f=f)
    t0, steps = time.time(), 0
    while runs:
        names = list(runs)
        hs = {n: m.embed(runs[n]["feed"]) for n in names}
        for n in names: runs[n]["st"]["ids"] += runs[n]["feed"]
        for l in range(m.n_layers):
            for n in names:
                r = runs[n]
                hs[n] = m.first(l, hs[n], r["st"]["layers"][l], r["feed"], r["st"], r["st"]["n"])
            for n, h in zip(names, m.second(l, torch.cat([hs[n] for n in names])).split([len(runs[n]["feed"])
                    for n in names])):
                hs[n] = h
        for n in names:
            r = runs[n]
            r["st"]["n"] += len(r["feed"])
            z = m.head(hs[n][-1:])[0]
            v, i = z.topk(2)
            r["gen"].append(int(i[0]))
            r["margin"].append(round(float(v[0] - v[1]), 4))
            r["feed"] = [int(i[0])]
        steps += 1
        if steps % 10 == 0 or steps == 1:
            print(f"step {steps}: {time.time() - t0:.0f} s, {len(names)} running", flush=True)
        for n in names:
            r = runs[n]
            end = r["gen"][-1] in END
            if end or len(r["gen"]) >= a.new or steps % 25 == 0:
                r["f"].write_text(json.dumps(dict(prompt=r["prompt"], generated=r["gen"], margin=r["margin"], done=end,
                    text=chat.decode(r["gen"])), ensure_ascii=False))
            if end or len(r["gen"]) >= a.new:
                print(f"{n}: {len(r['gen'])} tokens, ended by itself: {end}; {chat.decode(r['gen'])[:150]!r}",
                    flush=True)
                del runs[n]
    print("ALL DONE", flush=True)
