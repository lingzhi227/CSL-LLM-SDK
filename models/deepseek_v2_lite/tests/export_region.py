"""Real inputs for a region test: the golden chain of a real text up to the region's first layer, and what the region's pool holds of the text's earlier
positions. Needs torch.

    python models/deepseek_v2_lite/tests/export_region.py --model MODEL --text TEXT.txt --first 7 --layers 7 --out region1.npz

npz: tokens [T]; h [T, 2048] f32, the hidden vector before layer --first, and h_after behind the region's last layer; N [layers, T, 518] f16, the normalised
latents (without gamma) and K [layers, T, 5, 14] f16, the rotated rotary keys, as ref/region_engine.Cache keeps them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.deepseek_v2_lite.config import DSV2LITE as C                                     # noqa: E402
from models.deepseek_v2_lite.gen.shape import D, PROD                                        # noqa: E402
from models.deepseek_v2_lite.ref.model import F16, Model, Weights, rope_tables               # noqa: E402


def cache_rows(w, h, pos):
    """Latents and rotary keys of one layer for the hidden vectors h [T, 2048] before its attention block (the published formulas in f32, then f16)."""
    r = torch.rsqrt((h * h).mean(-1, keepdim=True) + C.norm_eps)
    cp = ((h * r) * w.norm1) @ w.kva.float().T
    c, k = cp[:, :C.latent], cp[:, C.latent:]
    n = c * torch.rsqrt((c * c).mean(-1, keepdim=True) + C.norm_eps)
    cos, sin = rope_tables(pos)
    a, b = k[:, 0::2], k[:, 1::2]
    k = torch.stack((a * cos - b * sin, b * cos + a * sin), -1).reshape(len(h), -1)          # the pairs stay side by side
    pad = lambda x, m: torch.nn.functional.pad(x, (0, m - x.shape[1])).to(F16).numpy()
    return pad(n, D * PROD.nl), pad(k, D * PROD.nr).reshape(len(h), PROD.nr, D)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--text", required=True, help="a text file, or a json list of token ids")
    p.add_argument("--first", type=int, default=7)
    p.add_argument("--layers", type=int, default=7)
    p.add_argument("--positions", type=int, default=1003)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=14)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    root = Path(a.model).expanduser()
    text = Path(a.text).expanduser()
    if text.suffix == ".json":
        import json
        ids = json.loads(text.read_text())
    else:
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(str(root / "tokenizer.json")).encode(text.read_text(), add_special_tokens=False).ids
    ids = ([C.bos] if ids[0] != C.bos else []) + list(ids)
    assert len(ids) >= a.positions, f"the text has {len(ids)} tokens"
    ids = ids[:a.positions]
    last = a.first + a.layers
    w = Weights(root, layers=range(last), verbose=True)
    m = Model(w, "golden")
    pos = torch.arange(len(ids))
    N, K = [], []
    with torch.inference_mode():
        h = w.embed[torch.tensor(ids)].float()
        for l in range(last):
            if l == a.first:
                before = h.clone()
            if l >= a.first:
                n, k = cache_rows(w.layers[l], h, pos)
                N.append(n); K.append(k)
            h = m.moe(l, m.attention(l, h, None), None)
            print(f"layer {l}", flush=True)
    out = dict(tokens=np.array(ids, np.int32), first=a.first, h=before.numpy(), h_after=h.numpy(), N=np.stack(N), K=np.stack(K))
    np.savez_compressed(Path(a.out).expanduser(), **out)
    print({k: getattr(v, "shape", v) for k, v in out.items()})
