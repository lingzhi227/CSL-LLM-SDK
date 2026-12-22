#!/usr/bin/env python3
"""B3: how fast does GPT-OSS-120B write for one user if a wafer drafts?  Composed from measured parts, BEFORE any coupled run.        python3 analysis/draft_speed.py     (numpy)

  right     for every token of 123 answers: does the drafter's first choice equal the big model's token (data/gpu/b1-score-*, exact under greedy decoding)
  T(n)      time of a pass of the big model on four A100 that checks n drafts, one user, 1K tokens of context (b2-check-k*; n = 0: b2-none-001)
  t_d       time of a draft: GPT-OSS-20B on the wafer 0.49 ms [measured on a CS-3]; the same model on one A100 5.1 ms [vLLM, measured]
  R         round trip between the two: 0.02 ms (a fast network), 1.7 ms (the public SDK path, measured), 50 ms (two sites)

Every answer is played through, token by token of the real text, with the drafter running on while a pass is under way:
    a pass has just told the drafter that the text is right up to position i.  The drafter writes i+1, i+2, ...; the next pass starts when `wait` drafts have arrived (after a wrong draft) or with what is there (after a block that was right), at most `most`.
    If all drafts of the pass were right and the drafter has also written the token that the pass adds, everything written meanwhile is still good.  Otherwise the drafter goes back.
wait and most are chosen best for each drafter and link.  Writes data/derived/b3_speed.csv"""
import csv
import json
from pathlib import Path

import numpy as np

import draft_lengths as L

D = L.D


def check_time():
    t = {0: json.load(open(D / "gpu/b2-none-001.json"))["single_ms_per_token_mean"]}
    for f in sorted((D / "gpu").glob("b2-check-k*-001.json")):
        for r in json.load(open(f))["rows"]:
            if r["context"] == 1024 and r["users"] == 1:
                t[r["drafts"]] = r["ms_per_pass"]
    return t


def play(right, T, td, R, wait, most):
    """ms for all answers.  T: function n -> ms of a pass"""
    total = tokens = passes = 0
    for r in right:
        n, i, t = len(r), 0, 0.0                                             # i: tokens that are certain; t: time at which the GPU knows them
        head = 0                                                             # drafts beyond i that exist already at the drafter and are in line with the text so far
        since = t + R / 2                                                    # from when on the drafter goes on from there
        while i < n:
            m = wait if head < wait else min(most, head)
            ready = max(t, since + max(0, m - head) * td + R / 2) if m else t
            m = min(most, max(m, head + int(max(0.0, ready - R / 2 - since) / td))) if td else m      # what has arrived when the pass starts
            ok = 0
            while ok < m and i + ok < n and r[i + ok]:
                ok += 1
            end = ready + T(m)
            passes += 1
            if ok == m and i + ok < n and r[i + ok]:                         # also the token the pass adds is what the drafter wrote
                written = head + int(max(0.0, end - since) / td)              # all drafts by the end of the pass, counted from i
                good = 0                                                      # the drafter has gone on from its own text; what it has beyond the added token counts (right or not: the next pass finds out)
                good = max(0, written - ok - 1)
                i += ok + 1; head = good; since = end
            else:
                i += ok + 1; head = 0; since = end + R / 2
            t = end
        total += t; tokens += n
    return total / tokens, tokens / passes


def main():
    A, right, meta = L.load()
    judged = sorted(next(iter(right.values())))
    ck = check_time()
    ks = sorted(ck)
    T = lambda n: float(np.interp(n, ks, [ck[k] for k in ks]))
    print("pass of the 120B on four A100, one user, 1K context, ms:", ck)
    base = ck[0]
    rows = []
    eagle = {}
    for f in sorted((D / "gpu").glob("b2-eagle3-k*-001.json")):
        d = json.load(open(f)); eagle[d["k"]] = d["single_ms_per_token_mean"]
    ek = min(eagle, key=eagle.get)
    rows.append(dict(group="all", drafter="none", on="four A100", R_ms="", ms_per_token=base, times=1.0, wait="", most="", tokens_per_pass=1.0, kind="measured"))
    rows.append(dict(group="all", drafter=f"EAGLE-3, {ek} drafts", on="four A100", R_ms="", ms_per_token=eagle[ek], times=round(base / eagle[ek], 2), wait=ek, most=ek, tokens_per_pass="", kind="measured"))
    grid = [(w, m) for m in (3, 4, 6, 8, 10, 12, 16, 20, 24) for w in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12) if w <= m]
    groups = {"all": judged, "coding": [i for i in judged if A[i]["category"] == "coding"]}
    for g, idx in groups.items():
        for name, on, td in (("20b", "wafer", 0.49), ("20b", "one A100", 5.1), ("hot64", "two wafers", 0.49 * 1.5), ("hot48", "two wafers", 0.49 * 1.5), ("hot32cat", "wafer", 0.49 * 1.5)):
            if name not in right:
                continue
            r = [right[name][i] == 0 for i in idx]
            for R in (0.02, 1.7, 50.0):
                best = min((play(r, T, td, R, w, m) + (w, m) for w, m in grid), key=lambda x: x[0])
                rows.append(dict(group=g, drafter=name, on=on, R_ms=R, ms_per_token=round(best[0], 3), times=round(base / best[0], 2), wait=best[2], most=best[3], tokens_per_pass=round(best[1], 2), kind="composed"))
    for r in rows:
        print(f"  {r['group']:7s} {r['drafter']:18s} {r['on']:10s} R {r['R_ms']!s:5s} ms: {r['ms_per_token']:6.2f} ms per token, {r['times']:5.2f} times  (wait for {r['wait']}, at most {r['most']}, {r['tokens_per_pass']} tokens per pass)  {r['kind']}")
    with open(D / "derived/b3_speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
