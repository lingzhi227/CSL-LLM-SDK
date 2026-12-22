"""The drafter's twin with the real weights against the reference in f32, on the first positions of a transcript (position 0 with its large values included). No wafer needed.

    python models/muse/tests/check_draft_real.py GGUF_DIR TRANSCRIPTS [--text chat --context 36 --passes 2:6,3:6,6:4 --threads 8]
Passes of six context positions first, then rounds C:P. About 5 minutes per block of 6 with 8 threads, 1.5 per context pass, 25 GB. Both see the same context from position 0 and choose from the same short list."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import draft_pack as dp                                              # noqa: E402
from models.muse.gen.draft import DraftPlan                                               # noqa: E402
from models.muse.gen.draft_shape import PROD, PROD_PLACES                                 # noqa: E402
from models.muse.ref.dflash import Drafter                                                # noqa: E402
from models.muse.ref.draft_engine import Engine                                           # noqa: E402
from models.muse.ref.model import GGUFWeights                                             # noqa: E402

F32 = np.float32
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("gguf"); p.add_argument("transcripts"); p.add_argument("--text", default="chat"); p.add_argument("--context", type=int, default=36); p.add_argument("--passes", default="2:6,3:6,6:4")
p.add_argument("--threads", type=int, default=8); p.add_argument("--list", default="", help="ids of the short list, .npy (default: gen/draft_pack.short_list)")
a = p.parse_args()
np.seterr(over="raise", invalid="raise")
t0 = time.time()
say = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
target, w = GGUFWeights(Path(a.gguf) / "KQuant-Dynamic-Q4_K_XL.gguf"), GGUFWeights(Path(a.gguf) / "dflash-Q4_K_M.gguf", drafter=True)
ref = Drafter(w, target)
ids = np.load(a.list) if a.list else dp.short_list(PROD)
E_RMS = 0.0625
M, z = dp.model_from(target.g, w.g, ids, ref.c.mask_token_id, E_RMS), dp.Scales()
say(f"weights read, {len(ids)} tokens in the list")
e = Engine(DraftPlan(PROD, PROD_PLACES), M, z, chunk=26, threads=a.threads)
q = np.load(Path(a.transcripts) / f"{a.text}.npz")
text = np.concatenate((q["prompt"], q["generated"]))
h = np.load(Path(a.transcripts) / f"{a.text}.features.npy", mmap_mode="r")
emb = target.embedding(text[:a.context + 40])
P0 = fed = 0
worst = 0.0
for C, P in [(6, 0)] * (a.context // 6) + [tuple(int(v) for v in r.split(":")) for r in a.passes.split(",")]:
    P0 += C
    for i in range(fed, P0 + 1): e.feed(emb[i] / np.sqrt((emb[i] ** 2).mean()), np.asarray(h[i]))
    fed = P0 + 1
    got = e.run(C, P, P0, P0 - C, P0)
    if not P: say(f"context up to {P0 - 1}"); continue
    x = ref.hidden([(ref.context(np.asarray(h[:P0])), P0, text[P0])], P)[0, 1:]
    full = target.product("lm_head.weight", x)
    want = ids[full[:, ids].argmax(-1)]
    g = e.last_hidden()
    err = np.linalg.norm(g - x, axis=1) / np.linalg.norm(x, axis=1)
    worst = max(worst, float(err.max()))
    say(f"anchor at {P0}, context {C}, block {P}: relative error of the last hidden state {', '.join(f'{v:.1e}' for v in err)}")
    say(f"   text {text[P0 + 1:P0 + P].tolist()}, reference {full.argmax(-1).tolist()}, with the short list {want.tolist()}, twin {got.tolist()}")
    big = {k: max(float(np.abs(v).max()) for n, v in e.rec.items() if isinstance(n, tuple) and n[0] == k) for k in ("h", "x", "qkv", "mlp", "act", "o")}
    say(f"   largest: " + ", ".join(f"{k} {v:.0f}" for k, v in big.items()))
say(f"worst {worst:.1e}")
