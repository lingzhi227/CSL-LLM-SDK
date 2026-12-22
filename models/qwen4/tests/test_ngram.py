"""The n-gram table with its hash PEs, from tokens to the 128 words, against ref/ngram.py. From the repository root,
with cslc and cs_python of SDK 2.10.1 on PATH:
    python3 models/qwen4/gen/ngram.py --w 6 --bh 2 --rows 5 --k 40 --out build/ngram
    cslc build/ngram/layout.csl --arch=wse3 --fabric-dims=14,35 --fabric-offsets=4,1 --memcpy --channels=1 -o
      build/ngram/out           (fabric: w + 8, 16 bh + 3, with --top one row more)
    cs_python models/qwen4/tests/test_ngram.py --dir build/ngram --w 6 --bh 2 --rows 5 --k 40
      (also --w 6 --bh 3 --rows 5 --k 24 --top: requests from the north)
The text has end-of-text tokens, places that are fed twice with different tokens (as after a wrong draft), messages
for the drafting layer (ignored), and starts anew in the middle. It is fed three times, and every token's words are
compared as they come out where region 1 would take them:
    one by one;
    back to back, --gap cycles apart;
    piled up: as fast as the hash PEs go, while the receiver takes nothing after the first token until all the others
      have been asked for, as when region 1 is held up. Nothing may depend on how fast the words are taken.
--passes one,back,piled: only some of them (the simulator needs some minutes for each)."""
import argparse, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.qwen4.config import C                                    # noqa: E402
from models.qwen4.gen.ngram import alone                             # noqa: E402
from models.qwen4.ref import ngram                                   # noqa: E402
p = argparse.ArgumentParser()
p.add_argument("--dir", default="")
p.add_argument("--mode", default="sim")
p.add_argument("--artifact")
p.add_argument("--top", action="store_true")
p.add_argument("--gap", type=int, default=6000)
p.add_argument("--passes", default="one,back,piled")
for k in ("w", "bh", "rows", "k"): p.add_argument("--" + k, type=int, required=True)
a = p.parse_args()
HW = a.mode == "hw"
if HW:
    from cerebras.sdk.client import SdkRuntime  # pylint: disable=import-error
    # pylint: disable=import-error
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType as T, MemcpyOrder as O
else:
    # pylint: disable=import-error,no-name-in-module
    from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
K, BW = a.k, 8
t, _, _ = alone(a.w, a.bh, a.rows, K, "", a.top)
rng = np.random.default_rng(4)
ngram.SIZES, ngram.OFFSETS = t.sizes, [0] * 16
data = [rng.integers(0, 1 << 32, (n, BW), dtype=np.uint64).astype(np.uint32) for n in t.sizes]
# what is fed: (token, position); a new text starts at position 0; every seventh step goes back one to three places, as
# after a wrong draft
feed, text, want = [], [], []
while len(feed) < K:
    if len(feed) == K // 2: text = []
    if len(feed) % 7 == 6 and len(text) > 4: text = text[:-int(rng.integers(1, 4))]
    x = int(rng.choice([C.eos, int(rng.integers(0, C.vocab))], p=[.15, .85]))
    # for the drafting layer
    if len(feed) % 11 == 5:
        feed.append((x, 1 << 31 | len(text)))
        continue
    feed.append((x, len(text)))
    r = ngram.rows([x], text)[0]
    text.append(x)
    want.append(np.concatenate([data[h][r[h]] for h in range(16)]))
want = np.array(want)
n_real = len(want)
if HW:
    ctx = SdkRuntime(a.artifact, simulator=False, disable_version_check=True)
    r = ctx.__enter__()
else:
    r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
    r.load()
    r.run()
print("runtime up", flush=True, file=sys.stderr)
s = r.get_id
x0, y0, W, H = t.x0, t.y0, t.w, t.H
put = lambda n, v, x, y, w, h, l: r.memcpy_h2d(s(n), np.ascontiguousarray(v).ravel().astype(np.uint32), x, y, w, h, l,
    streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR, nonblock=False)

def get(n, x, y, w, h, l):
    o = np.zeros(w * h * l, np.uint32)
    r.memcpy_d2h(o, s(n), x, y, w, h, l, streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR, nonblock=False)
    return o.reshape(h, w, l)
r.launch("f_init", np.int16(0), nonblock=False)
me, row = t.numbers()
rows = np.concatenate([t.band(h, data[h]) for h in range(16)])
put("rows", rows, x0 + 1, y0, W, H, a.rows * BW)
put("me", me, x0 + 1, y0, W, H, 2)
put("row", row, x0, y0, 1, H, 2)
# A launch runs on the feeder as soon as it gets there; uploads to other PEs may still be on their way on the CS-3 (not
# in the simulator). So read back what the table needs before the first token.
print("uploads arrived:", bool((get("me", x0 + 1, y0, W, H, 2) == me).all()
    and (get("row", x0, y0, 1, H, 2) == row).all() and (get("rows", x0 + 1, y0, W, H, a.rows * BW) == rows).all()),
    flush=True)
fx, fy = 5, t.hash_at[0][1]
sx, sy = t.sink
taken = lambda: int(get("taken", sx, sy, 1, 1, 1)[0, 0, 0])
start = done = wrong = 0        # start: tokens of the passes before


def words_right(n):  # the first n tokens of this pass
    g = get("got", sx, sy, 1, 1, K * 16 * BW).reshape(K, 16, BW)
    ok = 0
    for i in range(n):
        heads = (g[(start + i) % K] == want[i].reshape(16, BW)).all(1)
        ok += bool(heads.all())
        if not heads.all(): print(f"  token {i}: heads right: {heads.astype(int).tolist()}", flush=True)
    return ok


def wait_for(n, polls):  # until n tokens of this pass have come out, or nothing has for `polls` looks
    last, same = -1, 0
    while same < polls:
        now = taken() - start
        if now >= n: return now
        same = same + 1 if now == last else 0
        last = now
        time.sleep(1)
    return last


passes = a.passes.split(",")
if "one" in passes:
    for x, q in feed:
        put("tok", np.array([x, q]), fx, fy, 1, 1, 2)
        put("go", np.array([1, a.gap]), fx, fy, 1, 1, 2)
        r.launch("f_run", nonblock=False)
        if q >> 31: continue
        if wait_for(done + 1, 30) != done + 1: break
        done += 1
    ok = words_right(done)
    print(f"one by one: {ok} of {n_real} tokens right; cycles of a hash PE per token: {[int(get('stats', x, y, 1, 1, 2)[0, 0, 1]) for x, y in t.hash_at]}",
        flush=True)
    wrong += n_real - ok
    start += n_real
for key, name, gap, hold in (("back", f"back to back, {a.gap} cycles apart", a.gap, 0), ("piled", "piled up", 0, 6000 * K)):
    if wrong or key not in passes: continue
    put("hold", np.array([0, start + 1, hold]), sx, sy, 1, 1, 3)
    put("tok", np.array(feed), fx, fy, 1, 1, 2 * K)
    put("go", np.array([K, gap]), fx, fy, 1, 1, 2)
    if HW: get("hold", sx, sy, 1, 1, 3)
    r.launch("f_run", nonblock=False)
    came = wait_for(n_real, 300)
    ok = words_right(came)
    print(f"{name}: {came} of {n_real} tokens came out, {ok} right; tokens that waited in a root at once, at most: {[int(get('cnt', x, y, 1, 1, 3)[0, 0, 2]) for x, y in t.root]}",
        flush=True)
    wrong += n_real - ok
    start += n_real
n = len(passes) * 16 * n_real
c = get("cnt", x0 + 1, y0, W, H, 2)
if HW: ctx.__exit__(None, None, None)
else: r.stop()
print(f"every table PE saw {c[..., 0].min()} .. {c[..., 0].max()} requests, {c[..., 1].sum()} answers (expected {n} both)")
bad = wrong or c[..., 0].min() != n or c[..., 0].max() != n or c[..., 1].sum() != n
print("FAILED" if bad else "ALL OK", flush=True)
raise SystemExit(int(bool(bad)))
