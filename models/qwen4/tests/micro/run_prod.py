"""csl/experts.csl with 256 experts and csl/topk.csl with 256 logits against numpy, bit for bit: python3
framework/tools/sim.py micro prod --node NODE --model models/qwen4 The region tests run at N = 16, where the router
knows 128 experts and the cells hold fewer: addresses and lengths of these two tables reach their production values
only here."""
import argparse
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
EX, S = 256, 9
f32, f16, U32 = np.float32, np.float16, np.uint32
rng = np.random.default_rng(3)
u = 2. ** -20
OFF = f32(-8 * u)
A = rng.integers(0, 16, (EX + 1, 4, 8, 4))
B = rng.integers(0, 16, (EX + 1, 16, 4))
sc = (rng.uniform(.5, 2, (EX + 1, 3)) * 2. ** 12).astype(f16)
w = np.concatenate([sum(A[..., i] << (12 - 4 * i) for i in range(4)).reshape(-1),
    sum(B[..., c] << (12 - 4 * c) for c in range(4)).reshape(-1), sc.view(np.uint16).reshape(-1),
    [0]]).astype(np.uint16)


def tagged(z): return ((z.view(U32) & U32(0xFFFFFF00)) | (255 - np.arange(256)).astype(U32)).view(f32)
def top8(key): return np.argsort(-key, kind="stable")[:8]
def chain(acc, cols, x):
    for c, v in zip(cols, x): acc = acc + c.astype(f32) * f32(v)
    return acc

def sum16(x):
    s = x.astype(f32)
    for n in (8, 4, 2, 1): s = s[:n] + s[n:2 * n]
    return s[0]

def block(ids, xs, ps):
    sl = np.concatenate([[0], 1 + ids])
    ta = (A[sl].transpose(1, 3, 0, 2).reshape(16, -1) * u).astype(f16)
    acc = chain(np.full(8 * S, sum16(xs) * OFF, f32), ta, xs).reshape(S, 8)
    acc = np.concatenate([acc[:, :4] * sc[sl, :1].astype(f32), acc[:, 4:] * sc[sl, 1:2].astype(f32)], 1)
    tb = (B[sl].transpose(2, 0, 1).reshape(4 * S, 16) * u).astype(f16)
    ac = (ps.reshape(4, S) * sc[sl, 2]).astype(f16)
    s = ac.reshape(-1).astype(f32)
    s = s[:18] + s[18:]
    s = s[:9] + s[9:]
    t = s[0]
    for v in s[1:]: t = t + v
    return acc, chain(np.full(16, t * OFF, f32), tb, ac.reshape(-1))


r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
kw = dict(streaming=False, order=O.ROW_MAJOR, nonblock=False)
def put(n, v, t=T.MEMCPY_16BIT):
    r.memcpy_h2d(sym(n), np.asarray(v).astype(U32) if t == T.MEMCPY_16BIT else v, 0, 0, 1, 1, len(v), data_type=t, **kw)

def get(n, k):
    o = np.zeros(k, U32)
    r.memcpy_d2h(o, sym(n), 0, 0, 1, 1, k, data_type=T.MEMCPY_32BIT, **kw)
    return o
r.launch("f_init", nonblock=False)
put("w", w)
bad = 0
# the chosen experts by construction: both ends of the table, around its middle, then random ones; logits of both signs;
# equal logits
cases = [("ends and middle", [255, 0, 254, 1, 128, 127, 129, 2]), ("last eight", list(range(255, 247, -1))),
    ("first eight", list(range(8)))] + [(f"random {i}", None) for i in range(3)] + [("all negative", "neg"),
    ("equal positive logits", "tie")]
for name, want in cases:
    z = rng.normal(0, 3, 256).astype(f32)
    if want == "neg": z = -np.abs(z) - f32(1)
    elif want == "tie":
        z = np.zeros(256, f32)
        z[[200, 17, 90, 255, 3, 64, 128, 250, 99, 31]] = 5
    elif want: z[want] = 20 - np.arange(8, dtype=f32)
    xs, ps = rng.normal(0, 1, 16).astype(f16), rng.normal(0, 1, 4 * S).astype(f16)
    z = tagged(z)
    put("z", z.view(U32), T.MEMCPY_32BIT)
    put("xs", xs.view(np.uint16))
    put("ps", ps.view(np.uint16))
    r.launch("f_run", nonblock=False)
    ids = top8(z)
    if want and not isinstance(want, str): assert ids.tolist() == want
    acc, out = block(ids, xs, ps)
    s = get("sel", 8)
    m = (int((s != ids).sum()), int((get("acc", 8 * S) != acc.reshape(-1).view(U32)).sum()),
        int((get("out", 16) != out.view(U32)).sum()))
    bad += sum(m)
    print(f"{name:22} wrong: {m[0]} of 8 choices, {m[1]} of {8 * S} gate and up sums, {m[2]} of 16 down sums"
        + (f"   {s.tolist()} {ids.tolist()}" if m[0] else ""))
t = np.diff(get("tm", 4).astype(np.int64))
print(f"cycles: the 8 largest of 256 {t[0]}, gate and up {t[1]}, down {t[2]}")
r.stop()
print("ALL EQUAL" if not bad else f"{bad} WRONG")
