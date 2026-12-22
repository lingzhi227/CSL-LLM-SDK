"""csl/qsa/rank.csl against ref/qsa_engine.py, bit for bit, for the 8 slots a slice ranks, some of them not there;
    cycles:
    python3 framework/tools/sim.py micro qsa_rank --node NODE --model models/qwen4"""
import argparse, sys
from pathlib import Path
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
F32, U32 = np.float32, np.uint32
def put(n, v):
    u = np.ascontiguousarray(v).ravel().view(U32)
    r.memcpy_h2d(sym(n), u, 0, 0, 1, 1, len(u), streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR,
        nonblock=False)

def get(n, k, t=F32):
    o = np.zeros(k, U32)
    r.memcpy_d2h(o, sym(n), 0, 0, 1, 1, k, streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR, nonblock=False)
    return o.view(t)

def run(what, n):
    r.launch("f_run", np.int16(what), np.int16(n), nonblock=False)
    t = get("tm", 2, U32).astype(int)
    return int(t[1] - t[0]) - base
base = 0
r.launch("f_init", nonblock=False)
base = run(0, 0)
SG = 8
rng = np.random.default_rng(1)
bad = 0
for ne in (8, 7, 3, 1, 0):
    S = rng.normal(0, 12, (4, SG)).astype(F32)
    rb = rng.uniform(.5, 1.5, SG).astype(F32)
    riq = rng.uniform(.5, 1.5, 4).astype(F32)
    lo, inv = F32(0), F32(1.7)
    first = int(rng.integers(190))
    s = E.Pool.scores(S[None], riq, rb[None])[0]
    th = F32(np.median(s[:ne])) if ne else F32(1)
    put("si", S.T)
    put("rb", rb)
    put("ctl", np.concatenate([np.array([first], U32), np.array([*riq, lo, inv, th], F32).view(U32)]))
    c = [run(1, ne)]
    e = [int((get("s", SG)[:ne] != s[:ne]).sum())]
    for what, cap in ((2, 63), (3, 64)):
        c.append(run(what, ne))
        e.append(int((get("hist", 64) != E.Pool.bins(s[None], np.array([ne]), lo, inv, F32(cap))).sum()))
    c.append(run(4, ne))
    o = get("out", 14, U32)
    w = np.zeros(14, U32)
    for i in range(ne):
        if s[i] >= th: w[(first + 4 * i) >> 4] |= U32(1 << ((first + 4 * i) & 15))
    e.append(int((o != w).sum()))
    bad += sum(e)
    print(f"{ne} slots: wrong scores, histogram 1, 2, chosen {e};  cycles {c}", flush=True)
r.stop()
print("EXACT" if not bad else f"{bad} WRONG")
