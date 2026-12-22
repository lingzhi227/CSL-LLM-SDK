"""QAT checkpoint (BF16) -> 4-bit codes and steps, exactly: bf16(code * step) == weight for every weight, or the converter stops.

    python convert.py MODEL_DIR OUT_DIR [--procs 24] [--layers 0,1,..]

The checkpoint stores BF16 values that lie on a grid: 32 consecutive inputs of one output row share a step (experiments/E0-grid). For every quantized
tensor T [rows, inputs] (experts: [128 x outputs, inputs]) two files:
    T.codes.npy  u8 [rows, inputs / 2]: two codes per byte, input 2i in the low half; a code is a 4-bit two's complement integer, -8 .. 7
    T.step.npy   f32 [rows, inputs / 32]: the step, at most 12 significant bits, 11 (exact in f16) where the interval of valid steps allows it;
                 negative where the block's largest weight is +8 steps
meta.json: per tensor the shape, the steps that need 12 bits, and the number of blocks.
"""
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from numpy.lib.format import open_memmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "E0-grid"))
from check import Checkpoint, P, bf16_round          # noqa: E402

LAYER = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
         "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "experts.gate_up_proj", "experts.down_proj")


def grid(w):
    """w [blocks, 32] f32 -> codes i8, steps f32, needs12 bool; raises if a block has no grid"""
    sg = np.sign(w)
    a = np.abs(w).astype(np.float64)
    m = a.max(1)
    f, e = np.frexp(np.where(a == 0, 1.0, a))
    u = np.ldexp(0.5, e - 8)
    u = u * np.where((f * 256).astype(np.int64) % 2 == 0, 1 + 1e-9, 1 - 1e-9)
    ul = np.where(f == 0.5, u / 2, u)
    codes = np.zeros(w.shape, np.int8)
    step = np.zeros(len(w), np.float32)
    n12 = np.zeros(len(w), bool)
    left = np.flatnonzero(m > 0)
    for p in (11, 12):
        for k in (8, 7, 6, 5, 4, 3, 2, 1):
            if not len(left): break
            aa = a[left]
            c = np.rint(aa * (k / m[left])[:, None])
            nz = aa > 0
            c1 = np.where(nz, np.maximum(c, 1), 1)
            lo = np.where(nz, (aa - ul[left]) / c1, 0).max(1)
            hi = np.where(nz, (aa + u[left]) / c1, np.inf).min(1)
            q = np.ldexp(1.0, np.frexp(hi)[1] - p)
            sc = c * sg[left]
            both = (sc == 8).any(1) & (sc == -8).any(1)        # not a 4-bit integer with one step: a coarser grid fits too
            done = np.zeros(len(left), bool)
            for s in (np.rint((lo + hi) / 2 / q) * q, np.ceil(lo / q) * q, np.floor(hi / q) * q):
                ok = ~done & (s >= lo) & (s <= hi) & ((c >= 1) | ~nz).all(1) & ~both
                ok[ok] = (bf16_round(c[ok] * s[ok, None]) == aa[ok]).all(1)
                i = left[ok]
                cs = (c[ok] * sg[i]).astype(np.int8)
                flip = (cs == 8).any(1)
                codes[i] = np.where(flip[:, None], -cs, cs)
                step[i] = np.where(flip, -s[ok], s[ok])
                n12[i] = p == 12
                done |= ok
            left = left[~done]
    if len(left): raise ValueError(f"{len(left)} blocks without a 4-bit grid")
    rec = bf16_round(codes.astype(np.float64) * step[:, None].astype(np.float64)).astype(np.float32)
    if not np.array_equal(rec, w): raise ValueError("reconstruction differs")
    return codes, step, n12


def job(a):
    model, out, name, r0, n, C = a
    w = Checkpoint(model).bf16(name, (r0, n)).reshape(-1, 32)
    c, s, n12 = grid(w)
    c = c.reshape(n, C) & 15
    open_memmap(out / f"{name[len(P):]}.codes.npy", "r+")[r0:r0 + n] = (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)
    open_memmap(out / f"{name[len(P):]}.step.npy", "r+")[r0:r0 + n] = s.reshape(n, C // 32)
    return name, int(n12.sum()), len(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out", type=Path)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--layers", default=",".join(map(str, range(30))))
    a = ap.parse_args()
    ck = Checkpoint(a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    names = [P + "embed_tokens.weight"] + [P + f"layers.{l}.{t}" for l in map(int, a.layers.split(",")) for t in LAYER]
    names = [n for n in names if n in ck.map]
    jobs, meta = [], {}
    for n in names:
        _, _, sh, _ = ck.find(n)
        C, R = sh[-1], int(np.prod(sh[:-1]))
        meta[n[len(P):]] = dict(shape=sh, rows=R, inputs=C, blocks=0, steps12=0)
        open_memmap(a.out / f"{n[len(P):]}.codes.npy", "w+", np.uint8, (R, C // 2))
        open_memmap(a.out / f"{n[len(P):]}.step.npy", "w+", np.float32, (R, C // 32))
        st = max(1, 3_000_000 // C)
        jobs += [(a.model, a.out, n, r, min(st, R - r), C) for r in range(0, R, st)]
    print(len(names), "tensors", len(jobs), "jobs", flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (n, n12, b) in enumerate(pool.imap(job, jobs)):
            t = meta[n[len(P):]]; t["blocks"] += b; t["steps12"] += n12
            if i % 400 == 0: print(f"{i}/{len(jobs)} {n[len(P):]} {time.time() - t0:.0f} s", flush=True)
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    B, x = sum(t["blocks"] for t in meta.values()), sum(t["steps12"] for t in meta.values())
    print(f"DONE blocks {B}, all exact; steps that need 12 bits {x} ({x / B:.2%})")
