#!/usr/bin/env cs_python
"""Attention PEs of the drafter without the rest, simulator: every answer against ref/draft_attention.py (bit-exact), cycles.

    cs_python models/muse/tests/test_datt.py --dir build/a --passes 40 [--start 900] [--C 0 --P 0]           (program: gen/draft_attention.py)
Passes of random lengths (C new context positions, a block of P or none), so the ring grows, is full and is overwritten. --start: the first pass begins there, with random keys and values in every slot of the ring
(--zeros: none are uploaded, the ring holds zeros; for times). --C, --P: always these lengths.
--restart N: every N passes the text starts again at position 0.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen import draft_attention as G                            # noqa: E402
from models.muse.host.device import Device, log                             # noqa: E402
from models.muse.ref.draft_attention import HeadAttention                   # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--passes", type=int, default=12)
p.add_argument("--start", type=int, default=0)
p.add_argument("--zeros", action="store_true")
p.add_argument("--C", type=int, default=-1); p.add_argument("--P", type=int, default=-1)
p.add_argument("--restart", type=int, default=0)
p.add_argument("--kv", action="store_true", help="compare the stored keys and values at the end")
p.add_argument("--threads", type=int, default=4)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--trace", action="store_true")
a = p.parse_args()
d = Path(a.dir)
J = json.loads((d / "plan.json").read_text())
R, A, S, NL, PM, HN = (J[k] for k in ("rows", "cols", "S", "NL", "PM", "heads"))
hp = G.HeadPlan(R, A, S, NL, PM, J["model"])
top = G.Alone(hp, HN, J["model"])
F16, F32, U32 = np.float16, np.float32, np.uint32
rng = np.random.default_rng(a.seed)
y_of = np.array(top.rows).reshape(HN, R)
twins = [HeadAttention(NL, R, A, S) for _ in range(HN)]
base = rng.normal(0, 1, (HN, NL, 3, 8 * R))                                 # keys and queries from three directions and noise: peaked and flat weights
wq, wk = rng.uniform(.5, 1.5, (HN, NL, 8 * R)), rng.uniform(.5, 1.5, (HN, NL, 8 * R))
MAXW = 23 * PM
dev = Device(d / "out", "sim", a.threads, a.trace)
res = dict(shape=J, runs=[])


order = [np.argsort(ys) for ys in y_of]                                     # a head's rows from north to south: one transfer for its feeders


def rows_of(sym, n, dtype):
    out = []
    for ys, o in zip(y_of, order):
        g = dev.get(sym, 0, int(ys.min()), 1, R, n, dtype)[:, 0]
        out.append(g[np.argsort(o)])
    return np.stack(out)


try:
    KS = (S + 3) // 4 * 4
    if a.start and not a.zeros:
        for h in range(HN):
            t = twins[h]
            K = rng.normal(0, 1, (NL, A, S, 3)) @ base[h][:, None] * rng.uniform(.3, 2, (NL, A, S, 1)) + rng.normal(0, .5, (NL, A, S, 8 * R))
            K = (K / np.sqrt((K * K).mean(-1, keepdims=True)) * wk[h][:, None, None]).reshape(NL, A, S, R, 8)
            t.K[:], t.V[:] = K.transpose(0, 1, 3, 4, 2), rng.normal(0, 3, t.V.shape)
            kv = np.zeros((R, A, NL, 8 * KS + 8 * S), F16)
            kv[..., :8 * KS].reshape(R, A, NL, 8, KS)[..., :S] = t.K.transpose(2, 1, 0, 3, 4)
            kv[..., 8 * KS:] = t.V.transpose(2, 1, 0, 3, 4).reshape(R, A, NL, 8 * S)
            dev.put("kv", kv[order[h]], 1, int(y_of[h].min()), A, R)
        log("ring filled")
    dev.launch("f_init", 0)
    P0 = a.start
    for n in range(a.passes):
        if a.restart and n and n % a.restart == 0: P0 = 0
        C = a.C if a.C >= 0 else int(rng.integers(0 if P0 else 1, PM + 1))
        P = a.P if a.P >= 0 else (0 if rng.random() < .25 else int(rng.integers(2, PM + 1)))
        if C + P == 0: C = 1
        P0 += C
        T = C + P
        pk = np.zeros((HN, R, 2 + NL * MAXW), U32)
        pk[..., 0], pk[..., 1] = C | P << 4, P0
        want = []
        for h in range(HN):
            for l in range(NL):
                x = rng.normal(0, 1, (P + T, 3)) @ base[h, l] * rng.uniform(.2, 3) + rng.normal(0, .5, (P + T, 8 * R))
                w = np.where(np.arange(P + T)[:, None] < P, wq[h, l], wk[h, l])
                cut = lambda z: z.reshape(len(z), R, 8).transpose(1, 0, 2)
                qk, v = cut((x * w).astype(F16)), cut((rng.normal(0, 3, (T, 8 * R))).astype(F16))
                sq = cut(x.astype(F32) ** 2).sum(-1, dtype=F32)                                                        # [R, P + T]
                b = np.concatenate([qk.reshape(R, -1), v.reshape(R, -1)], 1).copy().view(U32)
                b = np.concatenate([b, sq.copy().view(U32)], 1)
                assert b.shape[1] == G.packet(P, T)
                pk[h, :, 2 + l * MAXW:2 + l * MAXW + b.shape[1]] = b
                want.append(twins[h].attend(l, C, P, P0, qk[:, :P], qk[:, P:], v, (sq[:, :P], sq[:, P:])))
        for h in range(HN):
            dev.put("pk", pk[h, order[h]], 0, int(y_of[h].min()), 1, R)
        dev.launch("f_run")
        rec = dict(P0=P0, C=C, P=P, bad=0)
        cnt = rows_of("cnt", 2 * NL, U32).astype(np.int64)
        rec["cycles"] = [int(v) for v in (cnt[..., 1::2] - cnt[..., ::2]).max((0, 1))]
        if P:
            got = rows_of("out", NL * 9 * PM, F32).reshape(HN, R, NL, 9 * PM)
            for h in range(HN):
                for l in range(NL):
                    acc, ll = want[h * NL + l]
                    w = np.concatenate([acc.reshape(R, -1), ll], 1)
                    bad = got[h, :, l, :9 * P].view(U32) != w.view(U32)
                    rec["bad"] += int(bad.sum())
                    if bad.any() and "where" not in rec:
                        rec["where"] = dict(head=h, layer=l, rows=bad.sum(1).tolist(), per_query=[int(bad[:, 8 * p:8 * p + 8].sum() + bad[:, 8 * P + p].sum()) for p in range(P)], l=[got[h, 0, l, 8 * P:9 * P].tolist(), ll[0].tolist()],
                                            first=[got[h, 0, l, :4].tolist(), w[0, :4].tolist()])
        if P and n < 3 or n == a.passes - 1:                                # where the time goes, one PE
            st = dev.get("stats", 1, int(y_of[0, 0]), 1, 1, 4, U32)[0, 0].astype(np.int64)
            rec["stages"] = (st - st[0]).tolist()[1:]
        res["runs"].append(rec)
        log(json.dumps(rec))
    if a.kv:
        bad = 0
        for h in range(HN):
            whole = dev.get("kv", 1, int(y_of[h].min()), A, R, NL * (8 * KS + 8 * S) // 2, F16)[np.argsort(order[h])]
            for r in range(R):
                g = whole[r].reshape(A, NL, -1)
                K, V = g[:, :, :8 * KS].reshape(A, NL, 8, KS)[..., :S], g[:, :, 8 * KS:].reshape(A, NL, S, 8)
                bad += int((K != twins[h].K[:, :, r].transpose(1, 0, 2, 3)).sum() + (V != twins[h].V[:, :, r].transpose(1, 0, 2, 3)).sum())
        res["bad_kv"] = bad
        log(f"stored keys and values: {bad} different")
finally:
    dev.stop()
bad = sum(r["bad"] for r in res["runs"]) + res.get("bad_kv", 0)
res["exact"] = bad == 0
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(f"{len(res['runs'])} passes, {HN} heads of {R} rows x {A} columns, {S} slots, {NL} layers: {'bit-exact' if not bad else f'{bad} values DIFFER'}")
print("cycles of a layer by (C, P):", {f"{r['C']},{r['P']}": max(r["cycles"]) for r in res["runs"]})
sys.exit(bad != 0)
