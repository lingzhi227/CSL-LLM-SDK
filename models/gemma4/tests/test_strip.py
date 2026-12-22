#!/usr/bin/env cs_python
"""The vocabulary strip alone in a closed loop (gen/strip.py alone, csl/stub.csl): turns of tokens, with and without guesses, against the twin; with the drafter's array, its guesses against its reference.

    cs_python models/gemma4/tests/test_strip.py --dir build/strip --new 20
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.gemma4.gen.strip import SCALE, plan_alone             # noqa: E402
from models.gemma4.host.device import Device, Strip, log          # noqa: E402
from models.gemma4.host.drafter import DrafterArray, Grid, Weights, head_grid, sizes   # noqa: E402
from models.gemma4.ref import strip_engine as ref                 # noqa: E402
from models.gemma4.ref.drafter_array import FULL, Array, Shape, seen          # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--new", type=int, default=20); p.add_argument("--threads", type=int, default=8); p.add_argument("--vocab", type=int, default=0); p.add_argument("--delay", type=int, default=0, help="cycles a token takes through the model"); p.add_argument("--turns", default="0:4", help="which of the four, first:end"); p.add_argument("--rest", type=float, default=.3); p.add_argument("--mix", type=float, default=.02); p.add_argument("--wait", type=float, default=400, help="seconds a turn may take")
a = p.parse_args()
d = Path(a.dir)
j = json.loads((d / "plan.json").read_text())
plan = plan_alone(j)
HID, V = 16 * plan.H, a.vocab or plan.tokens - 5
rng = np.random.default_rng(5)
table = rng.normal(0, 0.02, (plan.tokens, HID)).astype(np.float16)
table[V:] = table[0]
wn = rng.normal(0, 1, HID).astype(np.float32)
F = np.float32
q = plan.draft
if q:
    """A drafter that knows the model of the test: its hidden vector is wn times the token's embedding, as far as it holds it (24 values per column), plus a little of the target's hidden vector; its layers add
    nothing. Its head is the table at 4 bits. So its guesses are often right, not always, and the reference tells which."""
    S = Shape(q.cols, q.rows, q.lanes)
    keep = np.array([64 * c + i for c in range(S.LANES) for i in range(24)])[:S.D]
    assert len(keep) <= S.D
    rest = np.setdiff1d(np.arange(HID), keep)
    table[:, rest] *= np.float16(a.rest)                                                                   # what the drafter does not hold matters less
    none = lambda o, i: Grid(np.zeros((o, i)), np.full((o, -(-i // 32)), 1e-2))
    pre = np.zeros((S.D, 2 * S.IN)); pre[np.arange(len(keep)), keep] = wn[keep]; pre[np.arange(len(keep)), S.IN + keep] = a.mix
    def quantized(m):
        st = np.maximum(np.abs(m.reshape(len(m), -1, 32)).max(-1) / 7, 1e-4)
        st = st.astype(np.float16).astype(np.float64)
        return Grid(np.clip(np.round(m / np.repeat(st, 32, 1)), -7, 7), st)
    dims = [S.kv_heads(f) * S.per(f) * S.dim(f) for f in FULL]
    one = [np.ones(S.D) for _ in FULL]
    T = dict(pre=quantized(pre), q=[Grid(rng.integers(-7, 8, (d, S.D)), np.full((d, -(-S.D // 32)), .1)) for d in dims], o=[none(S.D, d) for d in dims], gate=[none(S.C, S.D) for _ in FULL],
             up=[none(S.C, S.D) for _ in FULL], down=[none(S.D, S.C) for _ in FULL], head=head_grid(S), next=quantized(np.pad(np.eye(S.D), ((0, S.IN - S.D), (0, 0)))), norm=np.ones(S.D), q_norm=[1.] * 4,
             scalar=[1.] * 4, in_norm=one, after_norm=one, before_norm=one, behind_norm=one)
    own_t = np.zeros((plan.tokens, S.D)); own_t[:, :len(keep)] = table[:, keep]
    own = quantized(own_t)
    real = {k: v.full if isinstance(v, Grid) else [g.full if isinstance(g, Grid) else g for g in v] if isinstance(v, list) else v for k, v in T.items()}
    dref = Array(S, real)
    NP = q.cols * q.slots[0]
    kv = {f: tuple(rng.normal(0, s, (NP, S.kv_heads(f), S.dim(f))) for s in (.1, 1.)) for f in (False, True)}


def twin(tokens, n, most=0):
    """tokens so far -> the next n; with the drafter also how many guesses a turn without any delay would find right: for each token the drafter's first guess"""
    out, first = [], []
    t, h = tokens[-1], None
    while len(out) < n:
        e = ref.embed(table, t, SCALE); h1 = ref.head_input(e, wn); t = int(ref.next_token(plan, table, h1))
        if q and h is not None:                                                                                # (the drafter gets the token and the vector that gave it)
            r = dref.step(e.astype(np.float64), h.astype(np.float64), 1, kv, {f: np.arange(1) for f in kv})
            first.append(int(np.argmax(own.full @ r["y"])) % plan.tokens == t)
        out.append(t); h = h1
    return out, first


def state():
    """Who has done what: the time stamps of the PEs' last step"""
    U = np.uint32
    t = np.concatenate([dev.get("stats", plan.x0, y0, plan.TC, n, 8, U) for y0, n in Strip._runs(plan.token_rows)])
    for k, n in enumerate(("head packet in", "products done", "id in")): print(n, "last at TSC", int(t[:, :, k].min()), "..", int(t[:, :, k].max()))
    for k, n in ((4, "head packets"), (5, "logits out"), (6, "ids"), (7, "embeddings")): print(n, t[:, :, k].tolist())
    g = [dev.get("stats", plan.XP, y0, 1, n, 8, U)[:, 0] for y0, n in Strip._runs(plan.token_rows)]
    for k, n in ((4, "logits in"), (5, "sent")): print(n, [v[:, k].tolist() for v in g])
    try: dev.stop()
    except Exception as e: print("stop:", e)                          # pylint: disable=broad-except
    from cerebras.sdk.debug.debug_util import debug_util              # pylint: disable=import-error,no-name-in-module
    u = debug_util(str(d / "out"))
    for v, ty in (("running", "u2"), ("id_busy", "u2"), ("parts", "u2"), ("stale", "u4"), ("fed", "u4"), ("d_fly", "u2"), ("d_stale", "u2"), ("have_guess", "u2"), ("next_guess", "u4"), ("heads", "u4"), ("from_n", "u4"), ("from_s", "u4"), ("kind", "u4")):
        try: print("driver", v, np.ravel(u.get_symbol(plan.XP + 4, plan.yd + 1, v, np.dtype(ty))).tolist())
        except Exception as e: print("driver", v, str(e)[:80])        # pylint: disable=broad-except
    def show(name, x, y, *syms):
        o = []
        for v, ty in syms:
            try: o.append(f"{v} {np.ravel(u.get_symbol(x + 4, y + 1, v, np.dtype(ty))).tolist()}")
            except Exception: pass                                        # pylint: disable=broad-except
        print(f"{name} ({x}, {y}):", ", ".join(o))
    for x in range(plan.x0, plan.XP): show("head root", x, plan.RH, ("have", "u1"), ("order", "u2"), ("o_in", "u2"), ("o_out", "u2"), ("parts", "u2"), ("from_d", "f2"))
    if q:
        show("root", q.x0 + q.xr, q.y0 + q.yx, ("token", "u4"), ("cmd", "u4"), ("r", "u2"), ("q_in", "u2"), ("q_out", "u2"))
        for y in (0, 1, 31, 33, q.RH - 2, q.RH - 1): show("relay", q.x0 + q.xr, q.y0 + y, ("s", "u2"), ("busy", "u1"), ("have_cm", "u1"), ("have_e", "u1"), ("want", "u2"), ("sending", "u1"), ("hn", "u2"), ("cw", "u4"))
        for x in (0, q.RW - 1): show("hidden", q.x0 + x, q.y0 + q.yx, ("r", "u2"), ("scores", "u1"), ("back", "u4"))
        for y in (0, 15, 16, 31, 33, 48, 49, q.RH - 1): show("cell", q.x0, q.y0 + y, ("i", "u2"), ("got", "u1"), ("ready", "u1"), ("m_of", "u2"), ("m_done", "u2"), ("full", "u1"))
    sys.stdout.flush(); import os; os._exit(1)


dev = Device(d / "out", "sim", a.threads, core=True)
ok = True
res = []
try:
    s = Strip(dev, plan)
    s.load(lambda lo, hi: table[lo:hi])
    for i, y in enumerate(plan.first[1]): dev.put("wn", wn[16 * i:16 * i + 16], 0, y, 1, 1); dev.put("delay", np.array([a.delay], np.uint32), 0, y, 1, 1)
    if q:
        e0 = ref.embed(table, 3, SCALE).astype(np.float64); h0 = ref.head_input(e0.astype(F), wn).astype(np.float64)
        w = Weights(S, T, sizes(dref.step(e0, h0, 1, kv, {f: np.arange(1) for f in kv}), e0, h0), head_rms=128.)
        arr = DrafterArray(dev, q, S, at=(q.x0, q.y0)); arr.load(w); arr.put_kv(kv, NP)
        s.load_own(lambda lo, hi: (own.codes[lo:hi], own.steps[lo:hi]), 1 / float(np.median(own.steps)))
    dev.launch("f_init", 0)
    log("loaded")
    pos = 0
    for prompt, guesses, stops in (([3, 1, 4, 1, 5], 0, ()), ([9, 2, 6], 0, ()), ([7], 6, ()), ([11, 12], 6, "last"))[slice(*(int(v) for v in a.turns.split(":")))]:
        want, first = twin(prompt, a.new)
        if stops == "last": stops = (want[a.new // 2],); want = want[:want.index(stops[0]) + 1]
        s.start_turn(prompt, a.new, stops, guesses)
        t0 = time.time()
        while not (c := s.counters())[2]:
            if time.time() - t0 > a.wait: log(f"no end: counters {c.tolist()}"); state(); sys.exit(1)
            time.sleep(0.05)
        got = s.read_log(int(c[1]))
        tag = int(dev.get("h", 0, plan.first[1][plan.tag_i], 1, 1, 17, np.uint32)[0, 0, 16])
        same = [int(v) for v in got[:, 0]] == want
        fed = len(prompt) + len(want) - 1
        ok &= same and tag >= pos + fed - 1 and (guesses > 0 or tag == pos + fed - 1) and int(c[6]) == pos
        dt = np.diff(got[:, 1].astype(np.int64))
        if q: log(f"cycles between tokens {dt.tolist()}")
        res.append(dict(prompt=len(prompt), guesses=guesses, tokens=len(want), same=same, last_tag=tag, fed_guesses=int(c[4]), right=int(c[5]), cycles_per_token=int(np.median(dt)) if len(dt) else 0, position=int(c[6]), **(dict(first_guess_right=float(np.mean(first))) if q else {})))
        log(json.dumps(res[-1]))
        if not same: log(f"got {got[:, 0].tolist()}\nwant {want}")
        pos += fed
finally: dev.stop()
print(json.dumps(dict(exact=bool(ok), turns=res), indent=1))
sys.exit(not ok)
