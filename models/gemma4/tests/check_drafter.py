"""The cut of Google's drafter for its array, at full size, on real steps: does the array's reference (ref/drafter_array.py, on the packed 4-bit matrices) compute what the original does? CPU, no device.

    python models/gemma4/tests/check_drafter.py --drafter model.safetensors --q4 Q --probe probe3.npz [--write]          --write: ref/drafter_sizes.json, the sizes from which the scales are chosen
                                                                                                 --export FILE: chains with all their numbers, for tests/run_drafter.py

probe (tests/make_drafter_probe.py): per step k the text's tokens from the chain's start on (ids k), its position (p k), the target's vector of the position before (h k), keys and values of the 1,100 positions before (K0k V0k: window
layer 28, K1k V1k: full layer 29).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.config import G                                                          # noqa: E402
from models.gemma4.host.drafter import SHAPE, Grid, sizes                                   # noqa: E402
from models.gemma4.ref.checkpoint import Q4                                                 # noqa: E402
from models.gemma4.ref.drafter import Drafter                                               # noqa: E402
from models.gemma4.ref.drafter_array import Array, seen                                     # noqa: E402
from models.gemma4.tools.pack_drafter import SIZES, tensors                                 # noqa: E402
from convert import bf16_round                                                              # noqa: E402 (tools/, on the path since pack_drafter)

p = argparse.ArgumentParser()
for k in ("drafter", "q4", "probe"): p.add_argument("--" + k, required=True)
p.add_argument("--write", action="store_true"); p.add_argument("--export"); p.add_argument("--procs", type=int, default=8); p.add_argument("--slots", type=int, default=16)
a = p.parse_args()
T, own = tensors(a.drafter, a.procs)
print("4-bit grids exact", flush=True)
full = lambda g: bf16_round(g.full) if isinstance(g, Grid) else g                           # (as the original rounds code x step; the device takes them as they are)
real = {k: [full(g) for g in v] if isinstance(v, list) else full(v) for k, v in T.items()}
arr, exact, q4, head = Array(SHAPE, real), Drafter(a.drafter), Q4(a.q4), full(own).astype(np.float32)
pr = np.load(a.probe)
embed = lambda t: q4.weight("embed_tokens.weight", "golden", t, t + 1)[0].astype(np.float64) * G.embed_scale
rel = lambda u, v: float(np.sqrt(np.mean((u - v) ** 2) / np.mean(np.square(v))))
bring = lambda y: y[:SHAPE.D]                                                               # what HEAD's unit matrix brings to the vocabulary PEs
all_sizes, ok, out = [], True, {}
for k in range(sum(n.startswith("ids") for n in pr)):
    ids, pos, h, N = pr[f"ids{k}"].tolist(), int(pr[f"p{k}"]), pr[f"h{k}"].astype(np.float64), 1000
    kv = {f: tuple(pr[f"{c}{int(f)}{k}"][-N:].astype(np.float64) for c in "KV") for f in (False, True)}
    tk = {f: tuple(torch.from_numpy(v.astype(np.float32)) for v in x) for f, x in kv.items()}
    e = embed(ids[0])
    v = arr.step(e, h, pos, kv, {f: np.arange(N) for f in kv})
    z, nh = exact.step(torch.from_numpy(e[None].astype(np.float32)), torch.from_numpy(h[None].astype(np.float32)), torch.tensor([pos]), tk, start=pos - N)
    mine = head @ v["y"].astype(np.float32)
    got = np.concatenate([v["head"][64 * c:64 * c + 24] for c in range(SHAPE.LANES)])[:SHAPE.D]
    errs = rel(mine, z[0].numpy()), rel(v["next"], nh[0].numpy()), rel(got, v["y"])
    ok &= max(errs) < 1e-4
    all_sizes.append(sizes(v, e, h))
    chain, last, x = [], ids[0], h                                                          # a chain with the array's view: the last 1,024 positions but for the slots about to be overwritten
    see = {f: seen(SHAPE.COLS, a.slots, pos) - (pos - 1100) for f in kv}
    kv = {f: tuple(pr[f"{c}{int(f)}{k}"].astype(np.float64) for c in "KV") for f in kv}
    out.update({f"pos{k}": np.array(pos), f"h{k}": h.astype(np.float32), **{f"{c}{int(f)}{k}": kv[f][i][-1024:].astype(np.float32) for f in kv for i, c in enumerate("KV")}})
    for i in range(5):
        v = arr.step(embed(last), x, pos, kv, see)
        out.update({f"e{k}{i}": embed(last).astype(np.float32), f"x{k}{i}": np.array(v["x"], np.float32), f"y{k}{i}": v["y"].astype(np.float32)})
        last, x = int((head @ v["y"].astype(np.float32)).argmax()), v["next"]
        chain.append(last)
    out[f"guesses{k}"] = np.array(chain)
    print(json.dumps(dict(position=pos, error_logits=errs[0], error_next=errs[1], error_head_lanes=errs[2], guesses=chain, text=ids[1:])), flush=True)
mean = {k: float(np.exp(np.mean(np.log([s[k] for s in all_sizes])))) if np.isscalar(all_sizes[0][k]) else np.exp(np.mean(np.log(np.maximum([s[k] for s in all_sizes], 1e-30)), 0)).tolist() for k in all_sizes[0]}
print(json.dumps(mean))
if a.write: SIZES.write_text(json.dumps(mean, indent=1) + "\n")
if a.export: np.savez(a.export, **out)
print("PASS" if ok else "FAIL"); sys.exit(not ok)
