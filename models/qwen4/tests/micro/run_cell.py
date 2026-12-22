"""csl/tiles.csl against numpy (bit for bit) and its cycles: python3 framework/tools/sim.py micro cell --node NODE
--model models/qwen4"""
import argparse
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
EX, S = 16, 9
rng = np.random.default_rng(3)
# u: [slice][g][o][i], [slice][r][c]
A = rng.integers(0, 16, (EX + 1, 4, 8, 4))
B = rng.integers(0, 16, (EX + 1, 16, 4))
sc = (rng.uniform(.5, 2, (EX + 1, 3)) * 2. ** 12).astype(np.float16)                                    # scale 2^20
w = np.concatenate([sum(A[..., i] << (12 - 4 * i) for i in range(4)).reshape(-1),
    sum(B[..., c] << (12 - 4 * c) for c in range(4)).reshape(-1), sc.view(np.uint16).reshape(-1)]).astype(np.uint16)
ids = rng.permutation(EX)[:8].astype(np.uint16)
xs = rng.normal(0, 1, 16).astype(np.float16)
ps = rng.normal(0, 1, 4 * S).astype(np.float16)

f32, f16 = np.float32, np.float16
def chain(acc, cols, x):  # acc += col x, every add rounded to f32 (products of two f16 are exact in f32)
    for c, v in zip(cols, x): acc = (acc.astype(np.float64) + c.astype(np.float64) * np.float64(v)).astype(f32)
    return acc

def sum16(x):
    s = x.astype(f32)
    s = s[:8] + s[8:]
    s = s[:4] + s[4:]
    s = s[:2] + s[2:]
    return f32(s[0] + s[1])
OFF = f32(-8 * 2. ** -20)
sl = np.concatenate([[0], 1 + ids])
u = 2. ** -20
# [input][slice][o]
ta = A[sl].transpose(1, 3, 0, 2).reshape(16, -1).astype(f16) * f16(1)
ta = (ta.astype(np.float64) * u).astype(f16)
acc = chain(np.full(8 * S, f32(sum16(xs) * OFF)), ta, xs).reshape(S, 8)
acc = np.concatenate([acc[:, :4] * sc[sl, 0].astype(f32)[:, None], acc[:, 4:] * sc[sl, 1].astype(f32)[:, None]],
    1).astype(f32)
tb = (B[sl].transpose(2, 0, 1).reshape(4 * S, 16).astype(np.float64) * u).astype(f16)  # [channel][slice][r]
ac = (ps.reshape(4, S).astype(f32) * sc[sl, 2].astype(f32)).astype(f16)
s = ac.astype(f32)
s = f32(f32(f32(s[0] + s[1]) + s[2]) + s[3])
t = f32(0)
for v in s: t = f32(t + v)
out = chain(np.full(16, f32(t * OFF)), tb, ac.reshape(-1))

r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
def put(n, v, t=T.MEMCPY_16BIT):
    r.memcpy_h2d(sym(n), np.asarray(v).astype(np.uint32), 0, 0, 1, 1, len(v), streaming=False, data_type=t,
        order=O.ROW_MAJOR, nonblock=False)

def get(n, k):
    o = np.zeros(k, np.uint32)
    r.memcpy_d2h(o, sym(n), 0, 0, 1, 1, k, streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR, nonblock=False)
    return o
r.launch("f_init", nonblock=False)
put("w", w)
put("ids", ids)
put("xs", xs.view(np.uint16))
put("ps", ps.view(np.uint16))
r.launch("f_run", nonblock=False)
A_, O_, tm = get("acc", 8 * S), get("out", 16), get("tm", 8).astype(np.int64)
r.stop()
print("A sums equal:", bool((A_ == acc.reshape(-1).view(np.uint32)).all()), " B sums equal:",
    bool((O_ == out.view(np.uint32)).all()))
if not (A_ == acc.reshape(-1).view(np.uint32)).all(): print(A_.view(f32)[:8], acc.reshape(-1)[:8])
if not (O_ == out.view(np.uint32)).all(): print(O_.view(f32)[:6], out[:6])
d = np.diff(tm[:5])
print(f"cycles: prepare A {d[0]}, products A {d[1]}, prepare B {d[2]}, products B {d[3]}; block {d.sum()} for {S * 192} weights")
