#!/usr/bin/env cs_python
"""The closed token loop in the simulator: tokens, logits and tags against the twin, without and with guesses; without pools (attention output zero) or with them.

    python3 models/muse/gen/wafer.py --H 8 --nh 1 --ns 2 --spare 0 --layers 1,1 --nws 1600,2400 --head 40 --emb 4:150 --look 3:64 --no-pool --model SIM --out build/ring --compile
    .. --rows 1,1 --PG 8 instead of --no-pool: with KV pools
    cs_python models/muse/tests/test_loop.py --dir build/ring --new 10
    .. --draft '{"kind": "stub"}' for the generator, --blocks 4,6 for the test: turns with a stand-in for the drafter (commands, drafts right and wrong, what comes through the lanes)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.muse.gen import pack                                   # noqa: E402
from models.muse.gen.wafer import plan_from_json                   # noqa: E402
from models.muse.host.device import Device, log                    # noqa: E402
from models.muse.host.engine import Engine                         # noqa: E402
from models.muse.host.pool import configure                        # noqa: E402
from models.muse.ref import attention, pool_engine as pe, region_engine as ref                   # noqa: E402
from models.muse.tests import draft_rounds                                # noqa: E402
from models.muse.tests.make_inputs import random_layers, random_mat            # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True); p.add_argument("--new", type=int, default=8); p.add_argument("--threads", type=int, default=8); p.add_argument("--seed", type=int, default=3)
p.add_argument("--guesses", default="0,3"); p.add_argument("--prompt", default="3", help="a number of random tokens, or tokens a,b,c")
p.add_argument("--segs", default="0:1:0:3:2,0:2:0:8:8", help="fill order of the global layers (ref/pool_engine.Fill)"); p.add_argument("--ring", default="2:6:3"); p.add_argument("--win", type=int, default=24)
p.add_argument("--blocks", default="", help="block lengths of the drafter's stand-in")
a = p.parse_args()
d = Path(a.dir)
w = plan_from_json(json.loads((d / "plan.json").read_text()))
s, z, rng = w.shape, pack.Scales(), np.random.default_rng(a.seed)
D, F32 = 32 * s.H, np.float32
vocab = min(w.emb[0] * w.emb[1], s.W * w.head) - 3
layers = random_layers(s, sum(w.layers), a.seed)
per = [layers[sum(w.layers[:r]):sum(w.layers[:r + 1])] for r in range(len(w.layers))]
table = random_mat(rng, vocab, D, 4)
out = random_mat(rng, vocab, D, 5)
w_out = np.exp(rng.normal(0, 0.3, D)).astype(F32)
head = (pack.head_mat(out, s, w.head), w_out, vocab)
emb = pack.embedding_words(table, s, *w.emb)


nums = lambda q: [tuple(int(v) for v in x.split(":")) for x in q.split(",")]
fills = [pe.Fill("".join("g" if l.is_global else "w" for l in L), nums(a.segs), nums(a.ring)[0], a.win) if k else None for L, k in zip(per, w.rows)]


def follow(prompt, n):
    """the twin: the answer to a prompt, position by position, without guesses"""
    T = len(prompt) + n
    cs = [attention.Caches(s, len(L), T) for L in per]
    out_, t, marks = [], None, []                                              # marks: per position what the lanes carry: the embedding, h after the first layer of every region
    for pos in range(T - 1):
        h = pack.embed(emb, w.emb[1], prompt[pos] if pos < len(prompt) else t)
        marks.append([h])
        for r, (p_, L) in enumerate(zip(w.regions, per)):
            att = (lambda l, sm, rp, r=r: attention.attend(s, w.pools[r], fills[r], l, pos, sm, rp, cs[r], z)) if w.pools[r] else None
            if w.draft: marks[-1].append(ref.run_region(p_, L[:1], h, z)[0])                 # (with a stand-in there are no pools)
            h, _ = ref.run_region(p_, L, h, z, att)
        if pos >= len(prompt) - 1:
            t, M, _ = ref.head_block(w.regions[-1], head[0], w_out, h, pack.head_columns(s, w.head, vocab)[:, 1].astype(int))
            out_.append((t, M))
    return out_, marks


def with_drafts(e, P):
    """A turn with the drafter's stand-in: the tokens, the commands and, for the last ones, what stood in the lanes' rings"""
    dr, text, n = w.drafter, prompt + [t for t, _ in want], len(prompt)
    tab = draft_rounds.table(text, n, dr.NP, P, lambda q: q % 5 == 3, vocab)
    e.dev.put("table", np.array(tab, np.uint32).reshape(1, 1, -1), *dr.centre, 1, 1)
    e.init(1)
    e.put("ctl", [0] * 6 + [P, 1032])
    n0 = int(e.dev.get("ncmd", *dr.centre, 1, 1, 1, np.uint32)[0, 0, 0])
    toks, logit, ts, cnt = e.turn(prompt, a.new, guesses=0, poll=0.0)
    c = e.dev.get("cmds", *dr.centre, 1, 1, 3 * dr.NC, np.uint32)[0, 0].reshape(-1, 3)[n0:]
    expect = draft_rounds.commands(text, n, P, tab)
    c = c[:len(expect)]
    got = [(int(x & 15), int(x >> 4), int(p_)) for x, p_, _ in c]
    ok = toks == [t for t, _ in want] and np.array_equal(logit.view(np.uint32), np.array([M for _, M in want], F32).view(np.uint32))
    bad, seen, where = 0, 0, {}
    ends = [(0, r) for r in range(1, len(w.regions))] + [(1, 0), (2, 0)]                     # (kind in csl/lane_in.csl, region whose h it is; kind 1: the embedding)
    fed = int(e.regions[1].get("got", w.XS, 0, 1, 1, 3)[0, 0].view(np.uint32)[0]) if len(w.regions) > 1 else 0
    for k, r in ends:
        rg = e.regions[r if k == 0 else 1]
        words = 16 * 16 * (3 if rg is e.regions[1] else 1)
        ring = np.concatenate([rg.get("ring", w.XS, y, 1, m, words, np.uint32)[:, 0] for y, m, _ in rg.ys]).reshape(s.H, -1, 16, 16)[:, k]
        for x, p0, seqs in c:
            for pos, sq in [(int(p0) - int(x & 15) + i, int(seqs & 0xFFFF) + i) for i in range(int(x & 15))]:
                if (fed - sq) & 0xFFFF > 16 or pos >= len(marks): continue                    # written over since
                m = marks[pos][0] if k == 1 else marks[pos][1 + r]
                wrong = not np.array_equal(ring[:, sq & 15].astype("<u4").copy().view(np.float16), m.astype(np.float16))
                bad += wrong; seen += 1; key = f"{('h of region ' + str(r), 'embedding', 'h of region 0')[k]}"; where.setdefault(key, [0, 0]); where[key][0] += 1; where[key][1] += wrong
    dt = np.diff(ts) & 0xFFFFFFFF
    return dict(block=P, tokens=toks, exact=bool(ok and got == expect and not bad and seen), commands=got if got != expect else len(got), expected=expect if got != expect else None, packets=seen, wrong_packets=bad, packets_and_wrong_ones=where,
                cycles_per_token=dt.tolist(), fed_guesses=int(cnt[4]), right=int(cnt[5]), wrong_tags=int(cnt[7]))


prompt = [int(v) for v in a.prompt.split(",")] if "," in a.prompt else rng.integers(0, vocab, int(a.prompt)).tolist()
want, marks = follow(prompt, a.new)
log(f"twin: prompt {prompt} -> {[t for t, _ in want]}")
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
    e.init(0)
    for g in (int(v) for v in a.guesses.split(",") if v not in ("", "-")):
        e.init(1)
        toks, logit, ts, cnt = e.turn(prompt, a.new, guesses=g, poll=0.0)
        ok = toks == [t for t, _ in want] and np.array_equal(logit.view(np.uint32), np.array([M for _, M in want], F32).view(np.uint32))
        dt = np.diff(ts) & 0xFFFFFFFF
        r = dict(guesses=g, tokens=toks, exact=bool(ok), cycles_per_token=dt.tolist(), fed_guesses=int(cnt[4]), right=int(cnt[5]), wrong_tags=int(cnt[7]))
        log(json.dumps(r)); res.append(r)
    for P in (int(v) for v in a.blocks.split(",") if v): res.append(with_drafts(e, P)); log(json.dumps(res[-1]))
finally:
    dev.stop()
print(json.dumps(dict(exact=all(r["exact"] and not r["wrong_tags"] for r in res), runs=res)))
