"""How many DFlash drafts the golden model accepts. Needs the transcripts and features of ref/make_transcripts.py.

    python models/muse/experiments/A1-acceptance/accept.py draft MODEL_DIR/gguf TRANSCRIPTS OUT --variants b16,b8,b16-f16 [--only chat,code]
    python models/muse/experiments/A1-acceptance/accept.py stale MODEL_DIR/gguf TRANSCRIPTS OUT --variants b16,b8
    python models/muse/experiments/A1-acceptance/accept.py table TRANSCRIPTS OUT

draft: the greedy drafts of every anchor of the generated part, on the true context (OUT/<variant>/<text>.npy, [anchors, block - 1]; row i is the block whose anchor is generated token i).
       bN: a block of N = the anchor and N - 1 masks; -f16: features and every value of the drafter rounded to f16; -perm: q and k rows taken as if the file were interleaved like the target's
stale: real rounds in which the features of the tokens of the last round (the old anchor and its accepted drafts) are not there yet, for several numbers of used drafts K.
       bN: those positions are simply missing from the context; bN-bridge: they stand in the block as known tokens before the anchor (which leaves N - 1 - missing masks)
table: rounds are simulated on the drafts: accept the matching prefix of K drafts, the next anchor is the target's own token. Only anchors with 15 known tokens after them count.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.ref.dflash import Drafter, f16, same                # noqa: E402
from models.muse.ref.model import GGUFWeights                        # noqa: E402

LOOK = 15                                                            # tokens that must be known after an anchor
KS = range(1, LOOK + 1)


def texts(folder, only=None):
    """name -> (ids of prompt and generated part, prompt length, number of anchors)"""
    out = {}
    for f in sorted(Path(folder).glob("*.npz")):
        if only and f.stem not in only.split(","): continue
        z = np.load(f)
        ids = np.concatenate((z["prompt"], z["generated"]))
        if len(z["generated"]) > LOOK: out[f.stem] = (ids, len(z["prompt"]), len(z["generated"]) - 1)
    return out


def parse(variant):
    p = variant.split("-")
    return int(p[0][1:]), "f16" in p, "perm" in p


def drafter(gguf, target, variant):
    _, half, perm = parse(variant)
    w = GGUFWeights(gguf / "dflash-Q4_K_M.gguf", drafter=True)
    w.interleaved = perm
    return Drafter(w, target, rnd=f16 if half else same)


def context(d, folder, name, n):
    f = np.load(Path(folder) / f"{name}.features.npy", mmap_mode="r")
    assert len(f) >= n, (name, len(f), n)
    return d.context(np.asarray(f[:n]))


def draft(a):
    gguf = Path(a.gguf)
    target = GGUFWeights(gguf / "KQuant-Dynamic-Q4_K_XL.gguf")
    for variant in a.variants.split(","):
        d, block = drafter(gguf, target, variant), parse(variant)[0]
        for name, (ids, p, n) in texts(a.transcripts, a.only).items():
            out = Path(a.out) / variant / f"{name}.npy"
            out.parent.mkdir(parents=True, exist_ok=True)
            old = np.load(out) if out.exists() else np.empty((0, block - 1), np.int64)
            if len(old) >= n: continue
            t = time.time()
            ctx = context(d, a.transcripts, name, len(ids) - 1)
            anchors = list(range(p + len(old), p + n))
            res = [d.draft([(ctx, P, ids[P]) for P in anchors[i:i + a.batch]], block) for i in range(0, len(anchors), a.batch)]
            np.save(out, np.concatenate([old] + res))
            lead = leads(ids, p, np.load(out))
            print(f"{variant} {name}: {len(anchors)} anchors in {time.time() - t:.0f} s, matching drafts in a row, mean over anchors {lead[lead >= 0].mean():.2f}", flush=True)


def stale(a):
    gguf = Path(a.gguf)
    target = GGUFWeights(gguf / "KQuant-Dynamic-Q4_K_XL.gguf")
    for variant in a.variants.split(","):
        d, block = drafter(gguf, target, variant), parse(variant)[0]
        for name, (ids, p, n) in texts(a.transcripts, a.only).items():
            out = Path(a.out) / f"stale-{variant}" / f"{name}.json"
            if out.exists(): continue
            out.parent.mkdir(parents=True, exist_ok=True)
            t, ctx, memo = time.time(), context(d, a.transcripts, name, len(ids) - 1), {}
            bridge = variant.endswith("bridge")
            state = {K: [p, 0, []] for K in (int(k) for k in a.k.split(",")) if K < block}                   # position of the anchor, missing features, rounds
            while live := [K for K, s in state.items() if s[0] + LOOK < len(ids)]:
                want = sorted({tuple(state[K][:2]) for K in live} - set(memo))[:a.batch]
                if want and bridge:
                    in_block = [min(g, block - 4) for _, g in want]                                          # at least three masks; what does not fit is missing
                    rows = d.draft([(ctx, P - b, ids[P - b:P + 1]) for (P, _), b in zip(want, in_block)], block, gap=[g - b for (_, g), b in zip(want, in_block)])
                    got = [row[b:] for row, b in zip(rows, in_block)]
                elif want: got = d.draft([(ctx, P, ids[P]) for P, _ in want], block, gap=[g for _, g in want])
                memo.update(zip(want, got if want else ()))
                for K in live:
                    P, g, rounds = state[K]
                    if (P, g) not in memo: continue
                    row = memo[P, g][:K]
                    acc = int(np.cumprod(row == ids[P + 1:P + 1 + len(row)]).sum())
                    rounds.append((P - p, g, acc))
                    state[K][:2] = [P + acc + 1, acc + 1]
            out.write_text(json.dumps({K: s[2] for K, s in state.items()}))
            print(f"stale {variant} {name}: {len(memo)} blocks in {time.time() - t:.0f} s; " + ", ".join(f"K={K} {np.mean([r[2] for r in s[2]]):.2f}" for K, s in state.items()), flush=True)


def leads(ids, p, drafts):
    """matching drafts in a row per anchor, -1 where fewer than 15 tokens follow"""
    out = np.full(len(drafts), -1)
    for i, row in enumerate(drafts):
        if p + i + LOOK < len(ids): out[i] = np.cumprod(row == ids[p + i + 1:p + i + 1 + len(row)]).sum()
    return out


def rounds(lead, K):
    """[(anchor, accepted)] when every round starts where the last one ended"""
    t, out = 0, []
    while t < len(lead) and lead[t] >= 0:
        out.append((t, min(int(lead[t]), K)))
        t += out[-1][1] + 1
    return out


SELF, MESSAGE, START = 19669, 200023, 200022                         # "=self", <|message|>, <|start|>
KINDS = ("echo", "reasoning", "answer")


def kinds(ids, p, n=8):
    """What the token AFTER each generated token belongs to. echo: part of n tokens in a row that also stand in the prompt (the model opens its reasoning by repeating the request);
    otherwise reasoning (between `to=self` and the end of that message) or answer (the rest: the text for the user, tool calls, headers)"""
    seen = {tuple(ids[i:i + n]) for i in range(p - n + 1)}
    echo = np.zeros(len(ids), bool)
    for i in range(p, len(ids) - n + 1):
        if tuple(ids[i:i + n]) in seen: echo[i:i + n] = True
    out, head, me = [], [], False
    for i in range(p, len(ids)):
        if ids[i] == MESSAGE: me = SELF in head
        if ids[i] == START: head, me = [], False
        head.append(ids[i])
        out.append("echo" if echo[i] else "reasoning" if me else "answer")
    return np.array(out[1:])


def table(a):
    T = texts(a.transcripts)
    var = {v.name: {f.stem: leads(T[f.stem][0], T[f.stem][1], np.load(f)) for f in sorted(v.glob("*.npy")) if f.stem in T} for v in sorted(Path(a.out).iterdir()) if v.is_dir() and not v.name.startswith("stale")}
    b16 = var["b16"]
    names = [n for n in ("chat", "code", "json", "math", "tool", "chinese", "doc2k", "doc8k") if n in b16]
    kind = {n: kinds(T[n][0], T[n][1]) for n in names}
    pick = lambda n, rs, which: [c for t, c in rs if which is None or kind[n][t] in which]
    mean = lambda x: f"{np.mean(x):.2f}" if len(x) else "-"
    get = lambda v, K, of, which=None: [c for n in of if n in var.get(v, ()) for c in pick(n, rounds(var[v][n], K), which)]
    line = lambda c: print("| " + " | ".join(c) + " |")
    head = lambda c: (line(c), line(["---"] * len(c)))
    columns = [("all", None), ("without echo", ("reasoning", "answer"))] + [(k, (k,)) for k in KINDS]
    print("### The texts\n")
    head(["text", "prompt", "generated", "anchors counted"] + list(KINDS))
    for n in names: line([n, str(T[n][1]), str(T[n][2] + 1), str((b16[n] >= 0).sum())] + [str((kind[n][b16[n] >= 0] == k).sum()) for k in KINDS])
    print("\n### Accepted drafts per round, block of 16, first K drafts used, rounds following each other (tokens per round = this + 1)\n")
    head(["K"] + names + [f"**{c}**" for c, _ in columns])
    for K in KS: line([str(K)] + [mean(get("b16", K, [n])) for n in names] + [f"**{mean(get('b16', K, names, w))}**" for _, w in columns])
    print("\nThe same without echo, per text:\n")
    head(["K"] + names)
    for K in KS: line([str(K)] + [mean(get("b16", K, [n], ("reasoning", "answer"))) for n in names])
    print("\n### Acceptance by depth, block of 16, every anchor (not only those that start a round)\n")
    lead, kd = np.concatenate([b16[n][b16[n] >= 0] for n in names]), np.concatenate([kind[n][b16[n] >= 0] for n in names])
    rest = lead[kd != "echo"]
    head(["draft i", "first i all match", "i matches given the first i - 1 do", "without echo: first i", "without echo: i given i - 1"])
    for i in KS: line([str(i)] + [x for q in (lead, rest) for x in (f"{(q >= i).mean():.3f}", f"{(q >= i).sum() / max(1, (q >= i - 1).sum()):.3f}")])
    print("\n### Other blocks and number formats: accepted drafts per round with all drafts of the block; in brackets the block of 16 with the same number of drafts, on the same texts\n")
    head(["variant", "drafts", "texts"] + [c for c, _ in columns])
    for v in var:
        if v in ("b16", "b16-perm"): continue
        K, have = parse(v)[0] - 1, [n for n in names if n in var[v]]
        line([v, str(K), str(len(have))] + [f"**{mean(get(v, K, have, w))}** ({mean(get('b16', K, have, w))})" for _, w in columns])
    for v in sorted(Path(a.out).glob("stale-*")):
        R = {f.stem: json.loads(f.read_text()) for f in v.glob("*.json") if f.stem in names}
        if not R: continue
        base = v.name[6:].split("-")[0]
        print(f"\n### {v.name}: in brackets the same block with all features ({len(R)} texts)\n")
        head(["K"] + [c for c, _ in columns])
        for K in next(iter(R.values())):
            line([K] + [f"**{mean([c for n, r in R.items() for c in pick(n, [(x[0], x[2]) for x in r[K]], w)])}** ({mean(get(base, int(K), list(R), w))})" for _, w in columns])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what")
    for what in ("draft", "stale"):
        s = sub.add_parser(what)
        s.add_argument("gguf"); s.add_argument("transcripts"); s.add_argument("out")
        s.add_argument("--variants", default="b16"); s.add_argument("--only"); s.add_argument("--batch", type=int, default=16); s.add_argument("--k", default="3,5,7,11,15")
    s = sub.add_parser("table")
    s.add_argument("transcripts"); s.add_argument("out")
    a = ap.parse_args()
    globals()[a.what](a)
