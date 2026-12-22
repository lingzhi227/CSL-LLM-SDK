"""Is every weight of the QAT checkpoint a 4-bit integer times a step, one step per 32 inputs? How many bits does a step need?

    python check.py MODEL_DIR OUT.json [--layers 0,5] [--procs 24]

For every block of 32 consecutive inputs of one output row: the interval [lo, hi] of steps s with bf16(k s) = w for all 32 weights, k integer, |k| <= 8.
A block is `grid` if one exists; `p` = the fewest significant bits of a step inside the interval (bf16 has 8, f16 has 11).
"""
import argparse, json, struct, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

P = "model.language_model."


class Checkpoint:
    def __init__(self, d):
        self.dir = Path(d)
        self.map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.hdr = {}

    def find(self, name):
        f = self.map[name]
        if f not in self.hdr:
            with open(self.dir / f, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                self.hdr[f] = (8 + n, json.loads(h.read(n)))
        base, h = self.hdr[f]
        t = h[name]
        return self.dir / f, base + t["data_offsets"][0], t["shape"], t["dtype"]

    def bf16(self, name, rows=None):
        """rows = (first, count) of the leading axes taken together as rows of the last axis"""
        path, at, shape, dt = self.find(name)
        assert dt == "BF16", (name, dt)
        C = shape[-1]
        r0, n = rows or (0, int(np.prod(shape[:-1])))
        u = np.fromfile(path, np.uint16, n * C, offset=at + 2 * r0 * C).reshape(n, C)
        return (u.astype(np.uint32) << 16).view(np.float32)


def bf16_round(x):                                   # f64 -> nearest bf16 (ties to even), as f64
    m, e = np.frexp(x)
    return np.ldexp(np.rint(m * 256), e - 8)


def analyse(w):
    """w [blocks, 32] f32 -> dict of counts"""
    w = np.abs(w).astype(np.float64)
    B = len(w)
    m = w.max(1)
    zero = m == 0
    f, e = np.frexp(np.where(w == 0, 1.0, w))
    u = np.ldexp(0.5, e - 8)                         # half a bf16 ulp; a tie rounds to the even mantissa, so the ends count only there
    u = u * np.where((f * 256).astype(np.int64) % 2 == 0, 1 + 1e-9, 1 - 1e-9)
    ul = np.where(f == 0.5, u / 2, u)                # below a power of two the spacing is half
    left = np.flatnonzero(~zero)
    best_p = np.full(B, 99)
    kmax = np.zeros(B, int)
    for k in range(8, 0, -1):                        # every k is tried: the one that needs the shortest step wins
        s = m[left] / k
        ww, uu, ll = w[left], u[left], ul[left]
        c = np.rint(ww / s[:, None])
        nz = ww > 0
        good = ((c >= 1) | ~nz).all(1)
        c1 = np.where(nz, c, 1.0)
        lo = np.where(nz, (ww - ll) / np.maximum(c1, 1), 0).max(1)
        hi = np.where(nz, (ww + uu) / np.maximum(c1, 1), np.inf).min(1)
        good &= lo <= hi
        for p in range(1, 25):
            q = np.ldexp(1.0, np.frexp(hi)[1] - p)
            hit = np.zeros(len(left), bool)
            for cand in (np.ceil(lo / q) * q, np.floor(hi / q) * q):
                ok = good & (cand >= lo) & (cand <= hi)
                hit |= ok & (bf16_round(c * cand[:, None]) == ww).all(1)      # verified by reconstruction, not by the interval
            idx = left[hit]
            better = p < best_p[idx]
            best_p[idx[better]] = p
            kmax[idx[better]] = k
            good &= ~hit
            if not good.any(): break
    ps = np.bincount(np.minimum(best_p[~zero], 30), minlength=31)
    return dict(blocks=B, zero=int(zero.sum()), bits=ps, kmax=np.bincount(kmax[~zero], minlength=9))


def job(a):
    d, name, r0, n = a
    w = Checkpoint(d).bf16(name, (r0, n))
    return name, analyse(w.reshape(-1, 32))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--layers", default=",".join(map(str, range(30))))
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--rows", type=int, default=0, help="only the first N rows of each tensor (0: all)")
    a = ap.parse_args()
    ck = Checkpoint(a.model)
    names = [P + "embed_tokens.weight"]
    for l in map(int, a.layers.split(",")):
        for t in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                  "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "experts.gate_up_proj", "experts.down_proj"):
            if P + f"layers.{l}.{t}" in ck.map: names.append(P + f"layers.{l}.{t}")
    jobs = []
    for n in names:
        _, _, sh, _ = ck.find(n)
        assert sh[-1] % 32 == 0, (n, sh)
        R = int(np.prod(sh[:-1]))
        if a.rows: R = min(R, a.rows)
        step = max(1, 4_000_000 // sh[-1])
        jobs += [(a.model, n, r, min(step, R - r)) for r in range(0, R, step)]
    print(len(names), "tensors", len(jobs), "jobs", flush=True)
    tot = {}
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (n, r) in enumerate(pool.imap_unordered(job, jobs)):
            t = tot.setdefault(n, dict(blocks=0, zero=0, bits=np.zeros(31, int), kmax=np.zeros(9, int)))
            for k in t: t[k] = t[k] + r[k]
            if i % 500 == 0: print(i, f"{time.time() - t0:.0f} s", flush=True)
    res = {}
    for n in names:
        t = tot[n]
        b = t["bits"]
        res[n] = dict(blocks=int(t["blocks"]), zero=int(t["zero"]), none=int(b[30]), bits={str(i): int(x) for i, x in enumerate(b[:30]) if x},
                      kmax=[int(x) for x in t["kmax"]])
    Path(a.out).write_text(json.dumps(res, indent=1))
    B = sum(r["blocks"] for r in res.values()); none = sum(r["none"] for r in res.values())
    print("blocks", B, "without a 4-bit grid", none)
    for lim in (7, 8, 9, 10, 11, 12):
        over = sum(c for r in res.values() for p, c in r["bits"].items() if int(p) > lim)
        print(f"steps that need more than {lim} significant bits: {over}  ({over / B:.2e})")
