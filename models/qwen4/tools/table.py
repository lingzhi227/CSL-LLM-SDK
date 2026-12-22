"""The n-gram table in its 2-bit form (docs/ngram.md): 4 values -> 8 bits, one codebook per hash head.

    python models/qwen4/tools/table.py --model M --out DIR [--train 2000000] [--heads 0 16] [--threads 8]
      writes DIR/codebooks.npy f32 [16][256][4], DIR/H<h>.npy u8 [rows of head h][32], DIR/info.json

Needs 5.1 GB for the result and reads 41 GB. A head whose file is complete is not done again."""
import argparse, ctypes, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.ref import ngram                                 # noqa: E402
from models.qwen4.ref.checkpoint import Checkpoint                 # noqa: E402
from models.qwen4.ref.model import kernel                          # noqa: E402

LIB = kernel("pq")
V = ctypes.c_void_p
LIB.assign.argtypes = [V, ctypes.c_long, V, V, V, V]
LIB.lloyd.argtypes = [V, ctypes.c_long, V, V, V]
LIB.lloyd.restype = ctypes.c_double
P = "layers.1.ple.ple_embedding.ngram_embedding.shard_"
p = lambda a: a.ctypes.data


def train(x, rounds=60, seed=0):
    """k-means; x f32 [n][4]. Start: random vectors of x. An entry that nobody uses is put next to the most used one."""
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), 256, replace=False)].T.copy()
    s, n = np.empty((4, 256)), np.empty(256)
    last = np.inf
    for r in range(rounds):
        e = LIB.lloyd(p(x), len(x), p(c), p(s), p(n))
        new = (s / np.maximum(n, 1)).astype(np.float32)
        for k in np.flatnonzero(n == 0): new[:, k] = new[:, n.argmax()] * 1.01
        c = np.ascontiguousarray(new)
        if last - e < 1e-6 * e: break
        last = e
    return c, e / len(x) / 4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=2_000_000, help="vectors of 4 per codebook")
    ap.add_argument("--heads", type=int, nargs=2, default=(0, 16))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--only-train", action="store_true")
    a = ap.parse_args()
    LIB.omp_set_num_threads(a.threads)
    ck = Checkpoint(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = ck.raw(P + "0.weight").shape[0]
    t0 = time.time()
    info = json.loads((out / "info.json").read_text()) if (out / "info.json").exists() else {}
    books = np.load(out / "codebooks.npy") if (out / "codebooks.npy").exists() else np.zeros((16, 256, 4), np.float32)

    def pieces(g0, g1):
        """(shard, first, end) of the global rows g0 .. g1 - 1"""
        while g0 < g1:
            s, r = divmod(g0, R)
            n = min(R - r, g1 - g0)
            yield s, r, r + n
            g0 += n

    for h in range(*a.heads):
        g0, n = ngram.OFFSETS[h], ngram.SIZES[h]
        f = out / f"H{h}.npy"
        if f.exists() and str(h) in info: continue
        # rows for training: 64 runs spread over the head (hashed rows have no order, runs read faster than single rows)
        rng = np.random.default_rng(100 + h)
        m = a.train // 32
        blocks = 64
        xs = []
        for b in range(blocks):
            g = g0 + int(rng.integers(0, n - m // blocks))
            for s, r0, r1 in pieces(g, g + m // blocks):
                xs.append((ck.raw(P + f"{s}.weight")[r0:r1].astype(np.uint32) << 16).view(np.float32))
        x = np.ascontiguousarray(np.concatenate(xs).reshape(-1, 4))
        c, e = train(x)
        sig = float((x ** 2).mean())
        books[h] = c.T
        np.save(out / "codebooks.npy", books)
        print(f"{time.time() - t0:5.0f} s  head {h}: codebook from {len(x):,} vectors, error {10 * np.log10(e / sig):.2f} dB",
            flush=True)
        if a.only_train: continue
        o = np.lib.format.open_memmap(out / f".H{h}.npy", mode="w+", dtype=np.uint8, shape=(n, 32))
        at, E, S = 0, 0., 0.
        for s, r0, r1 in pieces(g0, g0 + n):
            w = np.ascontiguousarray(ck.raw(P + f"{s}.weight")[r0:r1])
            q = np.empty((r1 - r0, 32), np.uint8)
            ee, ss = ctypes.c_double(), ctypes.c_double()
            LIB.assign(p(w), (r1 - r0) * 32, p(c), p(q), ctypes.addressof(ee), ctypes.addressof(ss))
            o[at:at + r1 - r0] = q
            at += r1 - r0
            E += ee.value
            S += ss.value
        assert at == n
        o.flush()
        del o
        (out / f".H{h}.npy").rename(f)
        info[str(h)] = dict(rows=n, error_db=10 * np.log10(E / S))
        (out / "info.json").write_text(json.dumps(info))
        print(f"{time.time() - t0:5.0f} s  head {h}: {n:,} rows written, error {info[str(h)]['error_db']:.2f} dB",
            flush=True)
    print("TABLE DONE" if len(info) == 16 else f"{len(info)} heads done", flush=True)
