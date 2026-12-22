"""csl/qsa/att.csl against ref/qsa_engine.py, bit for bit, on one PE with the production number of slots (the layout's
    SF), all slots filled with different numbers; cycles:
    python3 framework/tools/sim.py micro qsa_att --node NODE --model models/qwen4 --seconds 600"""
import argparse, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.ref import qsa_engine as E                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
F16, F32, U16 = np.float16, np.float32, np.uint16
def put(n, v):
    u = np.ascontiguousarray(v).ravel().view(np.uint32)
    r.memcpy_h2d(sym(n), u, 0, 0, 1, 1, len(u), streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR,
        nonblock=False)

def get(n, k, t=F32):
    o = np.zeros(k * np.dtype(t).itemsize // 4, np.uint32)
    r.memcpy_d2h(o, sym(n), 0, 0, 1, 1, len(o), streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR,
        nonblock=False)
    return o.view(t)
bad = 0
def check(name, got, want, cyc):
    global bad
    w = int((got.ravel().view(U16 if got.dtype == F16 else np.uint32) != want.ravel().view(U16 if got.dtype == F16
        else np.uint32)).sum())
    bad += w
    print(f"{name}: {w} of {want.size} wrong, {cyc} cycles", flush=True)

def run(what, n, fresh=4):
    r.launch("f_run", np.int16(what), np.int16(n), np.int16(fresh), nonblock=False)
    t = get("tm", 2, np.uint32).astype(int)
    return int(t[1] - t[0]) - base
base = 0
r.launch("f_init", nonblock=False)
base = run(0, 0)
SF = 212
SG = (SF + 3) >> 2
rng = np.random.default_rng(3)
n16 = lambda *s: rng.normal(0, 1.5, s).astype(F16)
# (half 0, row 0 is the PE)
P = E.Pool(SimpleNamespace(W=1, HR=2, GR=1, SF=SF, SG=SG, RS=SG, N=32))
P.fill(np.array([[[77], [0]], [[0], [0]]]))
X = np.array([0])
p1, p2, rq = n16(84), n16(160), rng.uniform(.1, .4, 8).astype(F16)
iq = p1[:80].reshape(8, 10)[:, :8].reshape(16, 4)
q = p2.reshape(8, 20)[:, :16].reshape(16, 8)
for n, v in (("p1", p1), ("p2", p2), ("rq", rq)): put(n, v)
def hash16(v):
    h = 0
    for w in v.ravel().view(U16).tolist(): h = (h * 25173 + w) & 0xFFFF
    return h

def stored(name, c):
    r.launch("f_run", np.int16(9), np.int16(0), np.int16(0), nonblock=False)
    check(name + " (hashes of the whole storage)", get("tm", 3, np.uint32)[1:],
        np.array([hash16(P.kv[0, 0]) << 16 | hash16(P.ex[0, 0]), hash16(P.ix[0, 0]) << 16 | hash16(P.isc[0, 0])],
        np.uint32), c)
stored("contents", 0)
for what, L in ((1, SG), (8, 16)):
    c = run(what, 0)
    check(f"index sums of {L} slots", get("score", 4 * L),
        E.index_sums(np.concatenate(E.unpack(P.ix[0, 0, 0]), 0), P.isc[0, 0, 0], iq)[:, :L].T, c)
for blocks, n, fresh in (([211, 3, 131, 200], 16, 4), ([129, 64, 210, 7], 16, 2), ([128, 64, 209, 0], 10, 2),
        ([7, 0, 0, 0], 2, 0)):
    tab = np.array([blocks])
    put("blk", np.array(blocks, U16))
    nb = (n + 3) // 4
    c = run(2, nb, fresh)
    K = P.block(0, 0, X, tab, 0)
    V = P.block(0, 0, X, tab, 1)
    if fresh < 4:
        K[0, :, fresh] = P.rk[0, 0, 0]
        V[0, fresh] = P.rv[0, 0, 0]
    check(f"scores of {nb} blocks, the newest one: {fresh}", get("score", 128).reshape(8, 16)[:, :4 * nb],
        E.score_chunk(K.reshape(16, 16), q, rq)[:, :4 * nb], c)
    y = np.where(np.arange(16) < n, rng.normal(20, 4, (8, 16)), -1e9).astype(F32)
    p, k8, _ = E.weights(y)
    put("w", np.concatenate([(k8 << 7).astype(np.int16), p.ravel().view(np.int16)]))
    a0 = E.value_chunk(V.reshape(16, 16), p, k8, n)
    c = run(3, n, fresh)
    check(f"values of {n} positions", get("acc", 128), a0, c)
    c = run(4, n, fresh)
    check("  added to the sums", get("acc", 128), a0 + a0, c)
for slot in (211, 130, 1):
    k = p2.reshape(8, 20)[:, 16:18].ravel()
    v = p2.reshape(8, 20)[:, 18:].ravel()
    for qp in range(4):
        f = F32(1.2345 - .3 * qp)
        put("ctl", np.array([f, 0], F32))
        c = run(5, 4 * slot + qp)
        P.rk[0, 0, 0, :, qp] = (k.astype(F32) * f).astype(F16)
        P.rv[0, 0, 0, qp] = v
    check("f16 block", get("raw", 128, F16), np.concatenate([P.rk[0, 0, 0].ravel(),
        P.rv[0, 0, 0].reshape(4, 2, 8).transpose(1, 0, 2).ravel()]), c)
    c = run(6, 4 * slot)
    P.p.place = lambda t, s=slot: (0, s)
    P.settle(3)
    stored(f"storage after encoding slot {slot}", c)
for slot in (208, 9):
    for qp in range(4): c = run(7, 4 * slot + qp)
    x = np.tile(p1[:80].reshape(8, 10)[:, 8:].ravel(), (4, 1))
    b, e = E.encode((((x[0] + x[1]) + x[2]) + x[3]) * F16(.25))
    P.ix[0, 0, 0, :, slot >> 2] = (b[:8] << U16(8)) | b[8:]
    P.isc[0, 0, 0, slot >> 2] = E.power(e)
    stored(f"index keys after block {slot}", c)
r.stop()
print("EXACT" if not bad else f"{bad} WRONG")
