#!/usr/bin/env cs_python
"""A region without a pool (attention output zero), simulator or CS-3: bit-exact against ref/region_engine.py, cycles per block.

    cs_python models/muse/tests/test_region.py --dir build/p --layers 2 --passes 3          (repository root)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen import pack                                   # noqa: E402
from models.muse.gen.region import plan_from_json                  # noqa: E402
from models.muse.host.device import Device, Region, log            # noqa: E402
from models.muse.ref import region_engine as ref                   # noqa: E402
from models.muse.tests.make_inputs import random_layers, random_mat            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--passes", type=int, default=2); p.add_argument("--pool", type=int, default=0, help="cycles the mid PEs wait in place of the KV pool"); p.add_argument("--seed", type=int, default=1)
p.add_argument("--no-ref", action="store_true", help="cycles only"); p.add_argument("--threads", type=int, default=8); p.add_argument("--trace", action="store_true"); p.add_argument("--core", action="store_true", help="leave corefile.cs1, for ext/tools/stack_used.py")
p.add_argument("--mode", choices=["sim", "hw"], default="sim"); p.add_argument("--artifact")
a = p.parse_args()
d = Path(a.dir)
plan = plan_from_json(json.loads((d / "plan.json").read_text()))
layers, z = random_layers(plan.shape, plan.nl, a.seed), pack.Scales()
rng = np.random.default_rng(11)
head = None
if plan.head:
    D = 32 * plan.H
    vocab = plan.W * plan.head - 5                                  # the last column is not full
    m = random_mat(rng, vocab, D, 5)
    m.c[3 * plan.head + 1] = m.c[plan.head + 2]; m.S[3 * plan.head + 1] = m.S[plan.head + 2]; m.M[3 * plan.head + 1] = m.M[plan.head + 2]        # two equal tokens: a tie, when they win
    head = (pack.head_mat(m, plan.shape, plan.head), np.exp(rng.normal(0, 0.3, D)).astype(np.float32), vocab)
F32, U32 = np.float32, np.uint32


def differ(u, v): return int((np.ascontiguousarray(u).astype(F32).view(U32) != np.ascontiguousarray(v).astype(F32).view(U32)).sum())


dev = Device(a.artifact if a.mode == "hw" else d / "out", a.mode, a.threads, a.trace, a.core)
res = dict(W=plan.W, H=plan.H, nl=plan.nl, bits=[pack.tile_bits(L, 1) for L in layers], passes=[])
try:
    rg = Region(dev, plan, layers, z, head=head)
    rg.load()
    if a.pool: rg.put_row("pool_cycles", np.full((plan.W, 1), a.pool, U32), plan.YC)
    rg.set_position(0)
    for t in range(a.passes):
        h = rng.normal(0, 2.0, (plan.H, 32)).astype(F32) * (30.0 if t == 1 else 1.0)
        rg.put_stream("h", h)
        log(f"pass {t}")
        dev.launch("f_run")
        hd = rg.get_stream("h", 32)
        st = rg.get_stream("stats", 4 + plan.NB, U32).astype(np.int64)
        ends, s0 = st[:, 4:], st[:, 0]
        per = {("a" if b % 2 == 0 else "m") + str(b // 2): int(np.median((ends[:, b] - (s0 if b == 0 else ends[:, b - 1])) & 0xFFFFFFFF)) for b in range(plan.NB)}
        rec = dict(t=t, cycles=dict(total=int(np.median((ends[:, -1] - s0) & 0xFFFFFFFF)), per_block=per))
        if not a.no_ref:
            e, recs = ref.run_region(plan, layers, h, z)
            mid = rg.get_row("dbg", 112, plan.YC)
            nd = dev.get("dbg", plan.XC, plan.YC, 1, 1, 4)[0, 0]
            m0, a0, last = recs[1], recs[0], recs[-1]
            rec["mismatches"] = dict(sums_attention=differ(mid[:, 96:], a0["sums"]), sums_mlp=differ(mid[:, :64], m0["sums"]), packet=differ(mid[:, 64:96], m0["packet"]),
                                     total=differ(rg.get_stream("dbg", 32), last["total"]), norms=differ(nd, last["norms"]), h=differ(hd, e))
            if plan.head:
                tok, M, _ = ref.head_block(plan, head[0], head[1], e, pack.head_columns(plan.shape, plan.head, head[2])[:, 1].astype(int))
                r = dev.get("result", plan.XC, plan.YC, 1, 1, 3, U32)[0, 0]
                rec["token"] = [int(r[0]), tok]
                rec["mismatches"].update(token=int(r[0] != tok), logit=differ(r[1:2].view(F32), [M]), tag=int(r[2] != t))
            log(json.dumps(rec["mismatches"]))
        log(json.dumps(rec["cycles"]))
        res["passes"].append(rec)
    c = rg.get_cells("stats", 20).astype(np.int64).reshape(plan.H, plan.W, 4, 5)
    q = [j for j in range(plan.W) if pack.role_of(plan.shape, j) == 1]                  # query columns: they have tiles in every phase
    res["cell"] = {}
    for k, n in enumerate(("mlp_A", "mlp_B", "attention_A", "attention_B")):
        v = c[:, q, k]
        f = lambda a, b: np.percentile((v[..., b] - v[..., a] + 2 ** 31) % 2 ** 32 - 2 ** 31, (0, 50, 100)).astype(int).tolist()
        res["cell"][n] = dict(values_to_mean=f(0, 1), values_to_products=f(0, 2), products=f(2, 3), products_to_sent=f(3, 4), values_to_sent=f(0, 4))
    sm = rg.get_stream("stats", 4 + plan.NB, U32).astype(np.int64)
    st = lambda a, b: np.percentile((sm[:, b] - sm[:, a]) & 0xFFFFFFFF, (0, 50, 100)).astype(int).tolist()
    res["stream_last_block"] = dict(start_to_totals=st(4 + plan.NB - 2, 1), totals_to_r_post=st(1, 2), r_post_to_end=st(2, 4 + plan.NB - 1))
    d32 = lambda x, y: int(np.median((x - y) & 0xFFFFFFFF))
    m = rg.get_row("stats", 8, plan.YC, U32).astype(np.int64)
    res["mid"] = dict(sums_to_packet=d32(m[:, 1], m[:, 0]), attention_sums_to_packet=d32(m[:, 5], m[:, 2]))
finally:
    dev.stop()
res["exact"] = None if a.no_ref else all(v == 0 for q in res["passes"] for v in q["mismatches"].values())
(d / "result.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
