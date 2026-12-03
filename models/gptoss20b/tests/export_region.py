"""Real inputs for a region test: run a transcript through the first layers with torch, save tokens, embeddings, the KV cache and
the hidden states after the last of those layers (engine, golden and official chain). Needs torch.

    python export_region.py --model ~/gptoss20b/model --transcript ~/gptoss20b/e1/transcripts/code_lru.json --layers 6 --out region0.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ref.model import Model, Trace, Weights   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--transcript", required=True)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.set_num_threads(14)
w = Weights(a.model, layers=range(a.layers), verbose=False)
tr = json.loads(Path(a.transcript).read_text())
ids = tr["prompt"] + tr["generated"][:-1]
out = dict(tokens=np.array(ids, np.int32), embed=w.embed[torch.tensor(ids)].float().numpy())
for num in ("engine", "golden", "official"):
    m, t = Model(w, num), Trace(keep_hidden=True)
    with torch.inference_mode():                                  # the layer stack only (no head)
        h = w.embed[torch.tensor(ids)].float()
        for l in range(a.layers):
            h = m.moe(l, m.attention(l, h, t), t)
    out[f"h_{num}"] = h.numpy()
    if num == "engine":
        out["K"] = torch.stack(m.k).numpy().astype(np.float16) if all(x is not None for x in m.k[:a.layers]) and len(m.k) == a.layers \
            else np.stack([m.k[l].numpy() for l in range(a.layers)]).astype(np.float16)
        out["V"] = np.stack([m.v[l].numpy() for l in range(a.layers)]).astype(np.float16)
np.savez_compressed(a.out, **out)
print({k: v.shape for k, v in out.items()})
for n in ("engine", "official"):
    d = np.linalg.norm(out[f"h_{n}"] - out["h_golden"], axis=1) / np.linalg.norm(out["h_golden"], axis=1)
    print(n, "against golden after the last layer: relative L2 median", float(np.median(d)), "max", float(d.max()))
