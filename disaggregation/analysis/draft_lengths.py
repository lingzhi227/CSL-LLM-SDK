#!/usr/bin/env python3
"""B1: how many tokens does one pass of GPT-OSS-120B confirm, for every drafter and every block size?        python3 analysis/draft_lengths.py [PROMPTS.json]     (needs numpy)

Input: data/gpu/b1-answers-001.json.gz (the big model's greedy answers), b1-score-*.npz/json (gpu/draft_score.py: for every token of every judged answer, whether the drafter's first choice is the big model's token).
A block: the drafter writes k tokens, the pass accepts them up to the first wrong one and adds the big model's own token.  Counted along the answers exactly as a run would do it, so nothing is assumed about independence.
`text`: guesses from the conversation itself, as our wafer engine makes them today: what followed the last three (two, one) tokens where they occurred before.
The published answers file has no prompt token ids (they come from SPEED-Bench and the data sets behind it).  The `text` rows need them: give the file that
gpu/draft_prompts.py writes (PROMPTS.json); without it those rows are left out.
Writes data/derived/b1_lengths.csv (tokens per pass by drafter, category, k) and prints the tables."""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "data"
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]


def passes(right, k):
    """(passes, accepted drafts) along one answer"""
    i, n, acc = 0, 0, 0
    run = np.zeros(len(right) + 1, int)                                      # length of the run of right tokens that starts here
    for j in range(len(right) - 1, -1, -1):
        run[j] = run[j + 1] + 1 if right[j] else 0
    while i < len(right):
        r = min(k, run[i], len(right) - i)
        acc += r; n += 1; i += r + 1
    return n, acc


def text_passes(prompt, answer, k):
    seq, last, n, i = prompt + answer, {}, 0, 0
    P = len(prompt)

    def learn(upto, start):
        for j in range(start, upto):
            for m in (1, 2, 3):
                if j >= m:
                    last[tuple(seq[j - m:j])] = j                            # the m tokens before position j were followed by seq[j]
    learn(P, 1)
    done = P
    while i < len(answer):
        pos = P + i
        learn(pos, done); done = pos
        r = 0
        for m in (3, 2, 1):
            j = last.get(tuple(seq[pos - m:pos]))
            if j is not None:
                while r < k and i + r < len(answer) and j + r < pos and seq[j + r] == seq[pos + r]:
                    r += 1
                break
        n += 1; i += r + 1
    return n


def load(prompts=None):
    A = [r for r in json.load(gzip.open(D / "gpu/b1-answers-001.json.gz"))["answers"] if len(r["answer"]) > 4]
    if prompts:                                                             # the prompt token ids, from gpu/draft_prompts.py
        by_id = {x["id"]: x["prompt"] for x in json.load(open(prompts))["prompts"]}
        for r in A:
            r["prompt"] = by_id[r["id"]]
            assert len(r["prompt"]) == r.get("prompt_tokens", len(r["prompt"])), r["id"]
    right, meta = {}, {}
    for f in sorted((D / "gpu").glob("b1-score-*.json")):
        j, z = json.load(open(f)), np.load(f.with_suffix(".npz"))
        meta[f.stem] = j
        for n in j["right"]:
            name = n if "120b" in j["model"] else j["model"].replace("gpt-oss-", "")
            right[name] = {x["index"]: z[f"{n}.{x['index']}.rank"] for x in j["judged"]}
    return A, right, meta


def main():
    A, right, meta = load(sys.argv[1] if len(sys.argv) > 1 else None)
    text = all("prompt" in A[i] for i in range(len(A)))
    judged = sorted(next(iter(right.values())))
    cats = sorted({A[i]["category"] for i in judged}, key=lambda c: (-sum(A[i]["category"] == c for i in judged), c))      # ties by name, so the order does not depend on the hash seed
    groups = {"all": judged, **{c: [i for i in judged if A[i]["category"] == c] for c in cats}}
    tokens = {g: sum(len(A[i]["answer"]) for i in v) for g, v in groups.items()}
    print(f"{len(judged)} judged answers, {tokens['all']} tokens; " + ", ".join(f"{c} {len(groups[c])}" for c in cats))
    print("\nshare of the big model's tokens that the drafter's first choice gets right, and (in brackets) that are among its first two")
    order = [n for n in ("full", "20b", "hot16", "hot24", "hot32", "hot48", "hot64", "hot32cat", "hot32skip") if n in right]
    print("              " + "".join(f"{c[:12]:>15s}" for c in groups))
    for n in order:
        print(f"  {n:11s} " + "".join(f"{np.mean(np.concatenate([right[n][i] == 0 for i in v])):7.3f} ({np.mean(np.concatenate([right[n][i] < 2 for i in v])):.3f})" for v in groups.values()))
    rows, kept = [], []
    if not text:                                                            # keep the published `text` rows, which need the prompts
        print("\nno prompt token ids: the `text` rows are taken over from data/derived/b1_lengths.csv as they are")
        with open(D / "derived/b1_lengths.csv") as f:
            kept = [r for r in csv.DictReader(f) if r["drafter"] == "text"]
    for g, v in groups.items():
        for n in order:
            for k in KS:
                q = [passes(right[n][i] == 0, k) for i in v]
                rows.append(dict(group=g, drafter=n, k=k, answers=len(v), tokens=tokens[g], tokens_per_pass=round(tokens[g] / sum(x[0] for x in q), 3), drafts_right=round(sum(x[1] for x in q) / (k * sum(x[0] for x in q)), 3)))
        for k in KS if text else ():
            q = sum(text_passes(A[i]["prompt"], A[i]["answer"], k) for i in v)
            rows.append(dict(group=g, drafter="text", k=k, answers=len(v), tokens=tokens[g], tokens_per_pass=round(tokens[g] / q, 3), drafts_right=""))
        rows += [] if text else [dict(r, k=int(r["k"]), answers=int(r["answers"]), tokens=int(r["tokens"]), tokens_per_pass=float(r["tokens_per_pass"])) for r in kept if r["group"] == g]
    with open(D / "derived/b1_lengths.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    get = lambda g, n, k: next(r["tokens_per_pass"] for r in rows if (r["group"], r["drafter"], r["k"]) == (g, n, k))
    for k in (6, 16, 32):
        print(f"\ntokens per pass of the big model, blocks of {k} drafts (its own token included)")
        print("              " + "".join(f"{c[:12]:>13s}" for c in groups))
        for n in order + ["text"] * bool(text or kept):
            print(f"  {n:11s} " + "".join(f"{get(g, n, k):13.2f}" for g in groups))


if __name__ == "__main__":
    main()
