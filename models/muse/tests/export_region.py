"""Real layers of the GGUF as a region's cell words and constants, and what the region must answer (the twin), for tests/run_region.py. No wafer needed.

    python models/muse/tests/export_region.py --gguf KQuant-Dynamic-Q4_K_XL.gguf --layers 11 22 --nw 16368 --out DIR [--positions 3]
Writes DIR/words.npy [208, 624, nw] u16, DIR/region.npz. About 15 minutes for 11 layers, one core; needs about 12 GB."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack, qtile                                     # noqa: E402
from models.muse.gen.region import RegionPlan                            # noqa: E402
from models.muse.gen.shape import PROD                                   # noqa: E402
from models.muse.ref import region_engine as ref                         # noqa: E402
from models.muse.ref.gguf import GGUF                                    # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--gguf", required=True); p.add_argument("--layers", type=int, nargs=2, required=True); p.add_argument("--nw", type=int, required=True); p.add_argument("--out", required=True)
p.add_argument("--positions", type=int, default=3); p.add_argument("--model", default="CS3"); p.add_argument("--seed", type=int, default=11)
p.add_argument("--words-only", action="store_true", help="only words.npy: after a change of the packing the twin's answers (region.npz of another DIR) stay what they are")
p.add_argument("--answers-only", action="store_true", help="only region.npz: after a change of the reduces the words of another DIR stay what they are")
a = p.parse_args()
t0 = time.time()
say = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
g, s, z = GGUF(a.gguf), PROD, pack.Scales()
F32 = np.float32
B = {"Q4_K": 4, "Q5_K": 5, "Q6_K": 6}


def light(l):
    """bits and norms of a layer, without its matrices"""
    b = f"blk.{l}."
    m = lambda n: pack.Mat(B[g.type(b + n + ".weight")], None, None, None)
    return pack.Layer(l % 4 == 3, m("ffn_gate"), m("ffn_up"), m("ffn_down"), m("attn_q"), m("attn_gate"), m("attn_k"), m("attn_v"), m("attn_output"),
                      *(g.vector(b + n + ".weight").astype(F32) for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")))


ls = list(range(*a.layers))
info = [light(l) for l in ls]
plan = RegionPlan(len(ls), a.nw, s, a.model)
roles = {r: pack.fmt_of(info, r) for r in range(3)}
say(f"layers {ls[0]}..{ls[-1]}: words per cell {[roles[r][1] for r in range(3)]} of {a.nw}")
assert max(v[1] for v in roles.values()) <= a.nw
w = None if a.answers_only else np.lib.format.open_memmap(out / "words.npy", "w+", np.uint16, (s.H, s.W, a.nw))
consts = dict(stream=pack.stream_constants(s, info, z), norm=pack.norm_constants(info, z), mid=pack.mid_constants(info, z))
rng = np.random.default_rng(a.seed)
h = [rng.normal(0, 2.0, (s.H, 32)).astype(F32) for _ in range(a.positions)]
if a.positions > 1: h[1][5, 7] = 900.0; h[1][77, 0] = -700.0                          # massive activations, as first tokens have
h0 = np.stack(h); r = [ref.first_r(plan, x) for x in h]
first = None
for l, (n, L0) in enumerate(zip(ls, info)):
    L = pack.layer_from(g, n)
    cells = pack.layer_cells(s, L)
    if w is not None: pack.put_layer(w, s, info, l, L)
    say(f"layer {n} packed")
    if a.words_only: continue
    for k in range(a.positions):
        for kind in "am":
            h[k], r[k], rec = ref.block(plan, l, L, kind, h[k], z, r[k], consts, None, cells)
            if l == 0 and k == 0:
                first = first or {}
                first[kind] = rec
    say(f"layer {n} twin: |h| max {max(np.abs(x).max() for x in h):.1f}")
if not a.words_only: np.savez(out / "region.npz", h0=h0, h1=np.stack(h), r_last=np.array(r, F32), fmt=np.stack([roles[r][0] for r in range(3)]), role=np.array([pack.role_of(s, j) for j in range(s.W)]),
         stream=consts["stream"], norm=consts["norm"], mid=consts["mid"], sums_a=first["a"]["sums"], sums_m=first["m"]["sums"], packet_m=first["m"]["packet"], layers=np.array(ls))
if w is not None: w.flush()
say("done")
