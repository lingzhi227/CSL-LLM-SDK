#!/usr/bin/env cs_python
"""The closed loop of a small wafer with the real drafter, in the simulator: tokens and logits must be those of the target's twin, with and without blocks, and the number of right drafts the one that the drafter's twin predicts.

    python3 models/muse/gen/wafer.py --H 8 --nh 1 --ns 2 --spare 0 --layers 2,2,2 --nws 3200,3200,4000 --head 40 --emb 13:40 --look 3:64 --no-pool --model SIM \
        --draft '{"kind": "dflash", "period": 4, "hr": 2, "group": 2, "A": 11, "NL": 1, "va": 1, "vi": 1, "mid": 2, "slots": 5}' --out build/ld --compile --channels 8          (pools: --rows 1,1,1 --PG .. instead of --no-pool)
    cs_python models/muse/tests/test_loop_draft.py --dir build/ld --new 12 --blocks 6,4           (--plan-only: the twins alone, no simulator)

Weights are random, so the drafter's drafts are its twin's, not the text. To have right ones too, the token that it names most often gets the number of the text's most frequent token (the ids of its short list are host data).
The feature of region r is h after its first layer: not the last one, which is never so in the real model."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen import draft_pack as dp, pack                 # noqa: E402
from models.muse.gen.wafer import plan_from_json                   # noqa: E402
from models.muse.host.device import Device, log                    # noqa: E402
from models.muse.ref import attention, pool_engine as pe, region_engine as ref                   # noqa: E402
from models.muse.ref.draft_engine import Engine as DraftTwin              # noqa: E402
from models.muse.tests.check_draft import random_model                    # noqa: E402
from models.muse.tests.make_inputs import random_layers, random_mat       # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--dir", required=True); p.add_argument("--new", type=int, default=12); p.add_argument("--threads", type=int, default=8); p.add_argument("--seed", type=int, default=3); p.add_argument("--prompt", default="4", help="a number of random tokens, or tokens a,b,c")
p.add_argument("--blocks", default="6,4"); p.add_argument("--plan-only", action="store_true"); p.add_argument("--find", action="store_true", help="without pools a token has always the same successor: prints chains that end in a token that follows itself (a text to draft)"); p.add_argument("--ids", type=int, default=1, help="so many of the text's most frequent tokens are given to the drafter's favourites")
p.add_argument("--segs", default="0:1:0:3:2,0:2:0:8:8"); p.add_argument("--ring", default="2:6:3"); p.add_argument("--win", type=int, default=24)
a = p.parse_args()
d = Path(a.dir)
w = plan_from_json(json.loads((d / "plan.json").read_text()))
s, z, rng = w.shape, pack.Scales(), np.random.default_rng(a.seed)
D, F32, F16 = 32 * s.H, np.float32, np.float16
vocab = min(w.emb[0] * w.emb[1], s.W * w.head) - 3
layers = random_layers(s, sum(w.layers), a.seed)
per = [layers[sum(w.layers[:r]):sum(w.layers[:r + 1])] for r in range(len(w.layers))]
table, out = random_mat(rng, vocab, D, 4), random_mat(rng, vocab, D, 5)
w_out = np.exp(rng.normal(0, 0.3, D)).astype(F32)
head = (pack.head_mat(out, s, w.head), w_out, vocab)
emb = pack.embedding_words(table, s, *w.emb)
prompt = [int(v) for v in a.prompt.split(",")] if "," in a.prompt else rng.integers(0, vocab, int(a.prompt)).tolist()
nums = lambda q: [tuple(int(v) for v in x.split(":")) for x in q.split(",")]
fills = [pe.Fill("".join("g" if l.is_global else "w" for l in L), nums(a.segs), nums(a.ring)[0], a.win) if k else None for L, k in zip(per, w.rows)]


def follow(n):
    """the target's twin: the answer, and per position what the lanes carry: the embedding [D], h after the first layer of every region [regions, D]"""
    T = len(prompt) + n
    cs = [attention.Caches(s, len(L), T) for L in per]
    res, t, E, marks = [], None, [], []
    for pos in range(T - 1):
        h = pack.embed(emb, w.emb[1], prompt[pos] if pos < len(prompt) else t)
        E.append(h.reshape(-1)); marks.append([])
        for r, (p_, L) in enumerate(zip(w.regions, per)):
            att = (lambda l, sm, rp, r=r: attention.attend(s, w.pools[r], fills[r], l, pos, sm, rp, cs[r], z)) if w.pools[r] else None
            h1 = []
            for i in (0, 1):                                              # (the first layer alone for the lane; then the region as a whole, from the same caches)
                h2, _ = ref.run_region(p_, L[:1] if i == 0 else L, h, z, att)
                h1.append(h2)
            marks[-1].append(h1[0].reshape(-1)); h = h1[1]
        if pos >= len(prompt) - 1:
            t, M, _ = ref.head_block(w.regions[-1], head[0], w_out, h, pack.head_columns(s, w.head, vocab)[:, 1].astype(int))
            res.append((t, M))
    return res, np.array(E, F16), np.array(marks, F16)


if a.find:
    nxt = {}
    for t in range(vocab):
        h = pack.embed(emb, w.emb[1], t)
        for p_, L in zip(w.regions, per): h, _ = ref.run_region(p_, L, h, z, None)
        nxt[t] = ref.head_block(w.regions[-1], head[0], w_out, h, pack.head_columns(s, w.head, vocab)[:, 1].astype(int))[0]
    for t in [t for t, u in nxt.items() if t == u]:
        chain, u = [t], t
        while u is not None and len(chain) < 12: u = next((x for x, y in nxt.items() if y == u and x not in chain), None); chain += [u] if u is not None else []
        print("chain into a token that follows itself:", chain[::-1])
    sys.exit()
want, E, marks = follow(a.new)
text = prompt + [t for t, _ in want]
log(f"text: prompt {prompt}, then {text[len(prompt):]}")
DW = w.drafter
ds, dz = DW.plan.s, dp.Scales.same(DW.plan.s.NL) if hasattr(dp.Scales, "same") else dp.Scales()
M = random_model(ds, a.seed, vocab=vocab - 1 if ds.vocab < vocab - 1 else 0)


def rounds(P, ids=None):
    """The turn as the driver must run it with blocks of P: [(C, P, P0, drafts, right ones)], from the drafter's twin (csl/driver.csl; tests/draft_rounds.commands is the same without a drafter)"""
    if ids is not None: M.ids[:] = ids
    e = DraftTwin(DW.plan, M, dz, S=DW.plan.slots)
    for i in range(len(E)): e.ring[i % e.RING] = (E[i], marks[i]); e.seq = i + 1          # (a token's number is its position here: every certain position counts once)
    e.RING = 10 ** 6
    e.ring = {i: (E[i], marks[i]) for i in range(len(E))}
    res, c, n = [], 0, len(prompt)
    for q in range(n):
        if q + 1 - c == 6 and q + 1 < n: e.run(6, 0, q + 1, c); res.append((6, 0, q + 1, [], 0)); c = q + 1
    q, last = n, len(text) - 1
    while q < last:
        g = e.run(q - c, P, q, c, q).tolist()
        k = 0
        while k < P - 1 and q + 1 + k < len(text) and g[k] == text[q + 1 + k]: k += 1
        res.append((q - c, P, q, g, k))
        c, q = q, q + 1 + k
    return res


first = rounds(6)
fav = [t for t, _ in Counter(t for *_, g, _ in first for t in g).most_common(a.ids)]
often = [t for t, _ in Counter(text[len(prompt):]).most_common(a.ids)]
ids = M.ids.copy()
for x, y in zip(fav, often):                                              # the favourite gets the number y, the one that had y gets x
    i, j = np.flatnonzero(ids == x), np.flatnonzero(ids == y)
    ids[i] = y
    if len(j): ids[j] = x
plans = {}
for P in (int(v) for v in a.blocks.split(",")):
    plans[P] = rounds(P, ids)
    log(f"block {P}: {len(plans[P])} commands, right drafts {[k for *_, k in plans[P]]}; first rounds {plans[P][:3]}")
if a.plan_only: sys.exit()

from models.muse.host.draft import DraftOnDevice                   # noqa: E402
from models.muse.host.engine import Engine                         # noqa: E402
from models.muse.host.pool import configure                        # noqa: E402
dev = Device(d / "out", "sim", a.threads)
res = []
try:
    e = Engine(dev, w)
    for r, (rg, L) in enumerate(zip(e.regions, per)):
        rg.layers, rg.z, rg.feature = L, z, 0
        if rg.plan.head: rg.head = head
        rg.load()
        if w.pools[r]: configure(rg, w.pools[r], fills[r], z)
    e.load_embedding(emb)
    DraftOnDevice(dev, DW.plan, DW.at).load(lambda rows: dp.cell_words(ds, M, dz, rows), dp.uploads(ds, M, dz))
    e.init(0)
    for P in [0] + list(plans):
        e.init(1)
        toks, logit, ts, cnt = e.turn(prompt, a.new, guesses=0, poll=0.0, draft=(P, DW.plan.s.A * DW.plan.slots))
        same = toks == text[len(prompt):] and np.array_equal(logit.view(np.uint32), np.array([m for _, m in want], F32).view(np.uint32))
        right = sum(k for *_, k in plans[P]) if P else 0
        r = dict(block=P, exact=bool(same and int(cnt[5]) == right and not cnt[7]), tokens=toks, right=[int(cnt[5]), right], fed_guesses=int(cnt[4]), wrong_tags=int(cnt[7]), cycles_per_token=(np.diff(ts) & 0xFFFFFFFF).tolist())
        log(json.dumps(r)); res.append(r)
finally:
    dev.stop()
print(json.dumps(dict(exact=all(r["exact"] for r in res), runs=res)))
