#!/usr/bin/env cs_python
"""The drafter's array alone (gen/drafter.py) with a random model of its size: chains of steps, every value the relay and hidden PEs hold against ref/drafter_array.py.

    cs_python models/gemma4/tests/test_drafter.py --dir build/drafter
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.drafter import BITS, plan_from_json          # noqa: E402
from models.gemma4.host.device import Device, log                   # noqa: E402
from models.gemma4.host.drafter import DrafterArray, Grid, Weights, sizes  # noqa: E402
from models.gemma4.ref.drafter_array import FULL, Array, Shape, seen          # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--threads", type=int, default=8); p.add_argument("--times", action="store_true"); p.add_argument("--no-unpacking", action="store_true", help="time without it; the numbers are wrong then"); p.add_argument("--empty", action="store_true", help="no matrices, no keys and values: only the times are right"); p.add_argument("--early", type=int, default=1, help="1: the first keys and values are written before the start"); p.add_argument("--steps", type=int, default=4); p.add_argument("--reads", type=int, default=60); p.add_argument("--limit", type=float, default=.02); p.add_argument("--look", type=int, default=0, help="after a stall, the PEs' states from the core: 1 after the first keys and values, 2 after the first step's inputs")
a = p.parse_args()
j = json.loads((Path(a.dir) / "plan.json").read_text())
plan = plan_from_json(j)
S = Shape(plan.cols, plan.rows, plan.lanes)
rng = np.random.default_rng(3)
U32, F32, F16 = np.uint32, np.float32, np.float16


def grid(n_out, n_in, size):
    """random 4-bit matrix whose products with inputs of rms 1 have rms `size`"""
    st = rng.uniform(.7, 1.4, (n_out, -(-n_in // 32))) * size / np.sqrt(n_in) / 4.2
    return Grid(rng.integers(-7, 8, (n_out, n_in)), st.astype(F16).astype(np.float64))


near = lambda n, c, w: rng.normal(c, w, n)
dims = [(2 if f else 1) * 0 + S.kv_heads(f) * S.per(f) * S.dim(f) for f in FULL]
T = dict(pre=grid(S.D, 2 * S.IN, 1.5), q=[grid(d, S.D, 9.) for d in dims], o=[grid(S.D, d, 3.) for d in dims], gate=[grid(S.C, S.D, 1.) for _ in FULL], up=[grid(S.C, S.D, 5.) for _ in FULL],
         down=[grid(S.D, S.C, 2.) for _ in FULL], head=grid(S.IN, S.D, 3.), next=grid(S.IN, S.D, 2.), norm=near(S.D, 5, 1), q_norm=[.992, .992, .992, 1.023], scalar=[.297, .516, .535, .426],
         **{k: [near(S.D, c, .2 * c) for _ in FULL] for k, c in (("in_norm", 8.), ("after_norm", .6), ("before_norm", 12.), ("behind_norm", .8))})
real = {k: v.full if isinstance(v, Grid) else [g.full if isinstance(g, Grid) else g for g in v] if isinstance(v, list) else v for k, v in T.items()}
ref = Array(S, real)
NP = 60                                                              # positions of keys and values
kv = {}
for full in (False, True):
    sh = (NP, S.kv_heads(full), S.dim(full))
    kv[full] = (rng.normal(0, 1, sh) * .125, rng.normal(0, 1, sh))
raw = {f: (rng.uniform(.5, 2, (NP, S.kv_heads(f), 1)), rng.uniform(.5, 2, (NP, S.kv_heads(f), 1))) for f in kv}             # the trains bring unnormalised vectors and factors
if True: raw[True] = (raw[True][0], raw[True][0])                     # the full layer has one factor for both
visible = {f: (lambda q, n=plan.slots[int(f)]: seen(plan.cols, n, q)) for f in kv}


def train(full, t):
    """The target's keys and values of position t as the array gets them, and where a row finds its part"""
    (K, V), (fk, fv) = kv[full], raw[full]
    kd, vd, n = S.kdims(full), S.vdims(full), 16 if full is False else 8
    out, at = [], []
    for g in range(S.kv_heads(full)):
        base = sum(len(o) for o in out)
        x = np.concatenate([(K[t, g] / fk[t, g])[kd], (V[t, g] / fv[t, g])[vd]], 1).astype(F16)               # [slices, k n | v n]
        out += [np.ascontiguousarray(x).view(U32).ravel(), np.array([t], U32), np.array([fk[t, g, 0]], F32).view(U32)] + ([] if full else [np.array([fv[t, g, 0]], F32).view(U32)])
        at += [[base + n * s, base + n * s + n // 2, base + n * len(kd)] for s in range(len(kd))]
    return np.concatenate(out), np.array(at, U32)


es, hs = rng.normal(0, 1, (8, S.IN)), rng.normal(0, 3, (8, S.IN))
steps = [(1, 20, 0), (0, 20, 1), (1, 41, 2), (0, 41, 3)]                                       # (a chain starts?, its position, which e)
probe = ref.step(es[0], hs[0], 20, kv, {f: visible[f](20) for f in kv})
w = Weights(S, T, sizes(probe, es[0], hs[0]))
w.at[:, :3], w.at[:, 3:] = train(False, 0)[1], train(True, 0)[1]
log("model packed")
dev = Device(Path(a.dir) / "out", threads=a.threads, core=a.look)
arr = DrafterArray(dev, plan, S, at=(0, 1))
arr.load(w, matrices=not a.empty)
if a.look: log(f"read back {arr.get_relays('c32', 9)[0]}")
if a.empty: arr.put_kv = lambda *_: None
if a.no_unpacking: arr.controls(unpack=False)
if a.early: arr.put_kv(kv, steps[0][1] - 2)
dev.launch("f_init", 0)
if a.look: log(f"started, {arr.get_relays('c32', 9)[0]}")
log("weights loaded")
xs, yr = plan.RW, [y for y in plan.cell_y]                           # stubs
stub = dict(id=(xs, plan.yx + 1), kf=(plan.xr, 0), kw=(plan.xr, plan.RH + 1), e=(xs, 1), h=(xs, 1 + yr[S.ROWS - S.LANES]))


def feed(**d):
    """Let the named stubs send"""
    for k, (x, y) in stub.items():
        n = S.LANES if k in "eh" else 1
        dev.put("sn", np.full((n, 1), k in d, U32), x, y, 1, n)
        if k in d: dev.put("sx", d[k].reshape(n, -1), x, y, 1, n)
    dev.launch("f_init", 6 if a.look else 5)


def look():
    """The programs' states some time after the inputs were sent"""
    for _ in range(a.reads): dev.get("sn", xs, 0, 1, 1, 1, U32)            # (a PE that has nothing to do: a stalled one would not answer)
    log("looking")
    dev.stop()
    from cerebras.sdk.debug.debug_util import debug_util              # pylint: disable=import-error,no-name-in-module
    u = debug_util(str(Path(a.dir) / "out"))
    def show(name, x, y, *syms):
        o = []
        for v, ty in syms:
            try: o.append(f"{v} {np.ravel(u.get_symbol(x + 4, y + 1 + 1, v, np.dtype(ty))).tolist()}")
            except Exception as e: o.append(f"{v}: {str(e)[:60]}")        # pylint: disable=broad-except
        print(f"{name} ({x}, {y}):", ", ".join(o))
    show("root", plan.xr, plan.yx, ("token", "u4"), ("cmd", "u4"), ("r", "u2"), ("q_in", "u2"))
    for y in (0, 1, 31, 33, plan.RH - 1): show("relay", plan.xr, y, ("s", "u2"), ("busy", "u1"), ("have_cm", "u1"), ("have_e", "u1"), ("want", "u2"), ("sending", "u1"), ("hn", "u2"), ("half_kv", "u1"), ("cw", "u4"))
    for x in (0, 3, 5, plan.RW - 1): show("hidden", x, plan.yx, ("r", "u2"), ("scores", "u1"), ("back", "u4"))
    for y in (0, 15, 16, 31, 33, 48, 49, plan.RH - 1):
        for x in (0, plan.RW - 1): show("cell", x, y, ("i", "u2"), ("got", "u1"), ("ready", "u1"), ("m_of", "u2"), ("m_done", "u2"), ("full", "u1"), ("f_in", "u4") if x < 0 else ("lay", "u2"))
    sys.stdout.flush(); import os; os._exit(1)


def lanes(v): return np.ascontiguousarray(v.reshape(S.LANES, 64).astype(F16)).view(U32)


def settled():
    """The trains travel on their own (on the wafer long before the target's vector comes): wait until the cells hold the keys and values of every position, and the right ones"""
    want = arr.pack_kv(kv, have)
    for _ in range(20):
        off = max(float(np.abs(arr.get_cells(n, v.shape[-1] // 2, U32).view(F16).astype(F32) - v).max() / np.abs(v).max()) for n, v in want.items())
        if off < 2e-3: return
    raise SystemExit(f"FAIL: keys and values off by {off:.3f}")


have, h, n_h, bad = steps[0][1] - 2 if a.early else 0, None, 0, 0
for i, (start, q, ie) in enumerate(steps[:a.steps]):
    if have < q - 2: have = q - 2; arr.put_kv(kv, have)
    while have < q:                                                  # the target's keys and values up to position q - 1: the last two by the trains
        feed(kw=train(False, have)[0], kf=train(True, have)[0]); have += 1
    if a.look == 1: look()
    if not a.empty: settled()
    log(f"{have} positions of keys and values")
    d = dict(e=lanes(es[ie]))
    if start:
        h, which = hs[i], n_h % 8
        d["h"] = lanes(h).reshape(S.LANES, -1)[::-1]; n_h += 1
    else: which = 0
    feed(id=np.array([1 << BITS["draft"] | start << BITS["start"] | which << BITS["which"] | 77, q if start else q + 5], U32), **d)
    log("inputs sent")
    if a.look == 2: look()
    dev.launch("f_run")
    want = ref.step(es[ie], h, q, kv, {f: visible[f](q) for f in kv})
    x = arr.get_hidden("dbg", 9 * 16).reshape(S.COLS, 9, 16).transpose(1, 0, 2).reshape(9, -1)
    head = dev.get("sv", *stub["h"], 1, S.LANES, 32, F16)[::-1].astype(np.float64).ravel()
    rel = lambda u, v: float(np.sqrt(np.mean((u - v) ** 2)) / np.sqrt(np.mean(np.square(v))))
    errs = [rel(x[r], want["x"][r]) for r in range(9)]
    e_head = rel(head, want["head"])
    print(f"step {i}: {'start' if start else 'next '} at {q}: relative errors of x per round {' '.join('%.4f' % v for v in errs)}, head {e_head:.4f}", flush=True)
    rms_ = lambda v: " ".join("%.2g/%.2g" % (np.sqrt(np.mean(np.square(u))), np.abs(u).max()) for u in v)
    print(f"   sizes (rms/max): x {rms_(want['x'])}; o {rms_(want['o'][1:])}; q {rms_(want['q'])}; gate {rms_(want['gate'])}; act {rms_(want['act'])}", flush=True)
    if a.times:                                                      # the time line of a few cells: [inputs here, weights unpacked, product begins] of every matrix, from the first's inputs on
        names = ["PRE"] + [n + str(l) for l in range(4) for n in ("Q", "O", "GU", "DN")] + ["HEAD", "NEXT"]
        streams = [0, 2, 2, 1, 2, 2, 2, 1, 2, 2, 2, 1, 2, 0, 2, 1, 0, 1, 1]      # (2: not unpacked, the stamp means nothing)
        nth = [streams[:k].count(s_) for k, s_ in enumerate(streams)]
        for y in (0, S.ROWS // 4, S.ROWS - 1):
            st = dev.get("stats", arr.at[0] + plan.cell_x[0], arr.at[1] + plan.cell_y[y], 1, 1, 72, U32)[0, 0].astype(np.int64)
            t0 = st[8]
            print(f"  cell (0, {y}):", " ".join(f"{n}:{st[8 + k] - t0}/{st[46 + 13 * (streams[k] % 2) + nth[k] % 6] - t0}/{st[27 + k] - t0}" for k, n in enumerate(names)), flush=True)
        t0 = int(dev.get("stats", arr.at[0] + plan.cell_x[0], arr.at[1] + plan.cell_y[0], 1, 1, 72, U32)[0, 0, 8])
        ways = [n + str(l) for l in range(4) for n in ("Q", "V", "GU")] + ["HEAD", "NEXT"]
        for y in (0, S.ROWS - 1):
            st = arr.get_relays("stats", 28, U32)[y].astype(np.int64).reshape(14, 2) - t0
            print(f"  relay {y}:", " ".join(f"{n}:{u}/{v}" for n, (u, v) in zip(ways, st.tolist())), flush=True)
        for k in (0, S.COLS - 1):
            st = arr.get_hidden("stats", 36, U32)[k].astype(np.int64).reshape(9, 4) - t0
            print(f"  hidden {k}:", " ".join(f"{r}:" + "/".join(map(str, v)) for r, v in enumerate(st.tolist())), flush=True)
    if a.empty or a.no_unpacking: continue
    if errs[0] > a.limit:                                             # what is wrong with the first matrix's inputs?
        parts = {n: real["pre"][:, 64 * k:64 * k + 64] @ np.r_[es[ie], h][64 * k:64 * k + 64] for k, n in enumerate([f"e{l}" for l in range(S.LANES)] + [f"h{l}" for l in range(S.LANES)])}
        A = np.stack(list(parts.values()), 1)
        print("  x", np.round(x[0][:6], 3).tolist(), "want", np.round(want["x"][0][:6], 3).tolist(), "rms", float(np.sqrt((x[0] ** 2).mean())),
              "by lanes", dict(zip(parts, np.round(np.linalg.lstsq(A, x[0], rcond=None)[0], 3).tolist())), flush=True)
    if i == 0 and max(errs) > a.limit:
        sums = arr.get_relays("dbg", 14 * 128).reshape(S.ROWS, 14, 128)
        for l, full in enumerate(FULL):
            n = S.per(full) * S.head_rows(full) and (64 if full else 32)
            q_ref = np.stack([want["q"][l].reshape(-1)[S.q_out(full, r)] for r in range(S.ROWS)])
            c = sums[:, 3 * l, :n]
            print("  q", l, "correlation", np.corrcoef(c.ravel(), q_ref.ravel())[0, 1], end="; ")
            m = S.per(full)
            v = (c0 := sums[:, 3 * l + 1, :n + m])[:, :n].reshape(S.ROWS, m, -1) / c0[:, n:, None]
            v_ref = np.stack([want["v"][l].reshape(-1)[S.o_in(full, r)] for r in range(S.ROWS)])
            print("v", np.corrcoef(v.ravel(), v_ref.ravel())[0, 1], rel(v.ravel(), v_ref.ravel()), end="; ")
            g = sums[:, 3 * l + 2, :64] * w.relay[:, l:l + 1]
            print("gate", rel(g.ravel(), want["gate"][l]))
    bad += not max(errs + [e_head]) <= a.limit or not np.isfinite(errs + [e_head]).all()
    h = want["next"]
dev.stop()
print("PASS" if not bad else f"FAIL: {bad} steps", flush=True)
sys.exit(bool(bad))
