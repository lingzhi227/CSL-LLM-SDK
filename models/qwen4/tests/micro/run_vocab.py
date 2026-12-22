"""The vocabulary's tables on one PE at the production size, bit for bit against the twin: csl/vocab/logits.csl and
    csl/vocab/values.csl.
    python3 framework/tools/sim.py micro vocab --node NODE --model models/qwen4 --params KIND:0,NT:768,NB:1,BITS:4
    head;        --params KIND:1,NT:4000,NB:1,BITS:4        embedding"""
import argparse, json, sys
from pathlib import Path
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.ref import strip_engine as ref                                                        # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
P = {k: int(v) for k, v in json.loads((Path(a.dir) / "out/out.json").read_text())["params"].items()}
KIND, NT, NB, B = (P[k] for k in ("KIND", "NT", "NB", "BITS"))
n = NT // NB
r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
kw = dict(streaming=False, order=O.ROW_MAJOR, nonblock=False, data_type=T.MEMCPY_32BIT)
U32, f32, f16 = np.uint32, np.float32, np.float16
def put(name, v):
    v = np.ascontiguousarray(v)
    v = v if v.nbytes % 4 == 0 else np.r_[v, np.zeros(1, v.dtype)]
    v = v.view(U32)
    r.memcpy_h2d(sym(name), v, 0, 0, 1, 1, len(v), **kw)

def get(name, k):
    o = np.zeros(k, U32)
    r.memcpy_d2h(o, sym(name), 0, 0, 1, 1, k, **kw)
    return o
r.launch("f_init", nonblock=False)
rng = np.random.default_rng(1)
bad = 0
for name, spread, xs in (("normal", 0, rng.normal(0, 1, 64)),
        ("rows of very different size, large x", 1.2, rng.normal(0, 60, 64)), ("tiny x", 0, rng.normal(0, 1e-6, 64))):
    w = rng.normal(0, .02, (NT, 64 if KIND == 0 else 16)) * np.exp(rng.normal(0, spread, (NT, 1)))
    if KIND == 0:
        # (all codes occur, the first and the last too)
        h = ref.Table.fitted(w, B, 64)
        x = xs.astype(f16)
        h.u[::7] = rng.integers(0, 1 << B, h.u[::7].shape)
        put("w", ref.head_words(h, 0, NT, NB, 0))
        put("x", x)
        put("f", np.array([ref.start(x, B)], f32))
        want = ref.partial(h.u[:, 0], h.s16[:, 0], x, B)
        m = 0
        for b in range(NB):
            r.launch("f_run", np.int16(b), nonblock=False)
            m += int((get("acc", n) != want[b * n:(b + 1) * n].view(U32)).sum())
        ideal = (h.values().astype(np.float64) @ x.astype(np.float64)) * 2. ** (h.k - 24)
        assert (h.s16 < 0).any()
        print(f"{name:40} wrong: {m} of {NT}; largest difference to the exact sums {np.abs(want - ideal).max() / np.abs(ideal).max():.1e} of the largest",
            flush=True)
    else:
        e = ref.Table.fitted(w, B, 16)
        put("w", ref.embed_words(e, 0, NT, 0))
        put("f", np.array([2. ** (24 - e.k)], f32))
        v = e.values()
        m = 0
        for t in (0, 1, 2, NT // 2 + 1, NT - 2, NT - 1, *rng.integers(0, NT, 6)):
            r.launch("f_run", np.int16(t), nonblock=False)
            m += int((get("e", 16) != v[t].view(U32)).sum())
        print(f"{name:40} wrong: {m} of {12 * 16}", flush=True)
    bad += m
t = np.diff(get("tm", 3).astype(np.int64))
print(f"bits {B}, NT {NT}, batches {NB}; cycles: "
    + (f"a batch's products {t[0]} ({t[0] / 64 / n:.3f} per weight), scales {t[1]}; all batches {NB * (t[0] + t[1])}"
    if KIND == 0 else f"{t[0]}"))
r.stop()
print("ALL EQUAL" if not bad else f"{bad} WRONG")
