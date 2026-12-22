"""The GGUF as the wafer's weights: cell words per region, embedding table, vocabulary head, norms. numpy only; some minutes with several processes, about 24 GB on disk.

    python models/muse/tools/pack_wafer.py --gguf KQuant-Dynamic-Q4_K_XL.gguf --out DIR [--procs 6]
DIR/r0.npy .. r4.npy [208, 624, words] u16; emb.npy [208, 125, 16170] u16; meta.npz: norms (as 1 + w), bits, roles. The powers of two of the f16 formats are applied by the host when it loads (gen/pack.Scales)."""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import pack                                         # noqa: E402
from models.muse.gen.shape import LAYERS, PROD, REGIONS, VOCAB           # noqa: E402
from models.muse.ref.gguf import GGUF                                    # noqa: E402

F32 = np.float32
B = {"Q4_K": 4, "Q5_K": 5, "Q6_K": 6}
HEAD, NE, NT = 324, 125, 1617
NAMES = ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")
t0 = time.time()
def say(m): print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)


def light(g, l):
    """bits and norms of a layer, without its matrices"""
    b = f"blk.{l}."
    m = lambda n: pack.Mat(B[g.type(b + n + ".weight")], None, None, None)
    return pack.Layer(l % 4 == 3, m("ffn_gate"), m("ffn_up"), m("ffn_down"), m("attn_q"), m("attn_gate"), m("attn_k"), m("attn_v"), m("attn_output"), *(g.vector(b + n + ".weight").astype(F32) for n in NAMES))


def region_info(g, r):
    a, b, _ = REGIONS[r]
    info = [light(g, l) for l in range(a, b)]
    at = pack.head_size(HEAD) if r == len(REGIONS) - 1 else 0
    nw = max(pack.fmt_of(info, role, at)[1] for role in range(3))
    return info, at, nw + (nw & 1)


def one(job):
    path, gguf, r, l = job
    g = GGUF(gguf)
    info, at, nw = region_info(g, r)
    out = np.load(path, mmap_mode="r+")
    if l == "head":
        m = pack.head_mat(pack.mat(g, "output.weight"), PROD, HEAD)
        out[:, :, :at] = pack.head_words(PROD, m, HEAD)
        return f"region {r} head"
    pack.put_layer(out, PROD, info, l, pack.layer_from(g, REGIONS[r][0] + l), at)
    return f"region {r} layer {REGIONS[r][0] + l}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True); p.add_argument("--out", required=True); p.add_argument("--procs", type=int, default=6); p.add_argument("--skip-cells", action="store_true")
    a = p.parse_args()
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    g = GGUF(a.gguf)
    jobs, meta = [], {}
    for r, (first, end, _) in enumerate(REGIONS):
        info, at, nw = region_info(g, r)
        say(f"region {r}: layers {first}..{end - 1}, {nw} words per cell")
        meta[f"bits{r}"] = np.array([[m.bits for m in (L.gate, L.up, L.down, L.q, L.ag, L.o, L.k, L.v)] for L in info])
        meta[f"norms{r}"] = np.stack([np.stack([L.n_in, L.n_pa, L.n_ff, L.n_pf]) for L in info])
        meta[f"nw{r}"] = nw
        if a.skip_cells: continue
        path = d / f"r{r}.npy"
        np.lib.format.open_memmap(path, "w+", np.uint16, (PROD.H, PROD.W, nw)).flush()
        jobs += [(str(path), a.gguf, r, l) for l in range(end - first)] + ([(str(path), a.gguf, r, "head")] if at else [])
    meta.update(out_norm=g.vector("output_norm.weight").astype(F32), head=HEAD, ne=NE, nt=NT, vocab=VOCAB)
    np.savez(d / "meta.npz", **meta)
    if not a.skip_cells:
        with mp.get_context("spawn").Pool(a.procs) as pool:
            for m in pool.imap_unordered(one, jobs): say(m)
    w = pack.embedding_words(pack.mat(g, "token_embd.weight"), PROD, NE, NT)
    np.save(d / "emb.npy", w)
    say(f"embedding {w.shape}; done")
