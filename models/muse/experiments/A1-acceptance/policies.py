"""How should the driver mix its two sources of guesses, the lookup in the conversation and the drafter's block? A simulation on the transcripts and the drafts of every anchor (accept.py draft), no model.

    python models/muse/experiments/A1-acceptance/policies.py TRANSCRIPTS ACCEPT_OUT [--T 1.10e6] [--d 0.23e6] [--clock 749e6] [--only chat,code]

Time as csl/driver.csl works: a token goes in, its result comes back T cycles later; the next token (a guess) may go in d cycles after it. A round begins with a token that is certain (the anchor) and ends with the first
result that differs from the guess fed in its place, or for which none was fed: that result is the next anchor. With a right guesses it takes T + a d. Wrong guesses cost nothing.
Lookup as csl/lookup.csl: among the places p of the known tokens (results that are back when the question is asked, with the token fed before this one) that hold the newest token of the tail, the one with the longest
match (3, 2, 1 tokens), then the latest; it gives the match length and the token behind p. Drafts: the five of the anchor's block of 6, there as soon as the anchor is fed; draft i is of use if all guesses before it
equal drafts 1 .. i - 1.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accept import kinds, texts                                                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("transcripts"); ap.add_argument("accept"); ap.add_argument("--T", type=float, default=1.10e6); ap.add_argument("--d", type=float, default=0.23e6); ap.add_argument("--clock", type=float, default=749e6)
ap.add_argument("--only"); ap.add_argument("--most", type=int, default=24, help="guesses under way at most")
a = ap.parse_args()


class Lookup:
    def __init__(self, ids):
        self.ids, self.at = ids, defaultdict(list)
        for i, t in enumerate(ids): self.at[t].append(i)

    def ask(self, tail, known):
        """(match length, token, place) or None. tail: the newest token fed first"""
        best = None
        for p in self.at.get(tail[0], ()):
            if p + 1 >= known: break
            m = 1
            if p >= 1 and self.ids[p - 1] == tail[1]:
                m = 2
                if p >= 2 and self.ids[p - 2] == tail[2]: m = 3
            if best is None or m >= best[0]: best = (m, self.ids[p + 1], p)
        return best


class State:
    """what the driver can remember in a few words"""

    def __init__(self): self.c = 0


def lookup_only(s, look, draft, k): return ("look", look[1]) if look else None
def drafts_only(s, look, draft, k): return ("draft", draft) if draft is not None else None


def long_first(s, look, draft, k):                                                # 3
    if look and look[0] == 3: return "look", look[1]
    if draft is not None: return "draft", draft
    return ("look", look[1]) if look else None


def drafts_first(s, look, draft, k):                                              # 4
    if draft is not None: return "draft", draft
    return ("look", look[1]) if look else None


def referee(low, high, at, least=3):
    """5: who was right when the two disagreed last? c counts up when a token came back on which they had differed and the lookup had it, down when the draft had it, between low and high; the lookup leads (with a match
    of `least` tokens or more) while c >= at. The driver keeps the other source's answer beside every guess under way, and c"""
    def f(s, look, draft, k):
        if look and look[0] >= least and (draft is None or s.c >= at): return "look", look[1]
        if draft is not None: return "draft", draft
        return ("look", look[1]) if look else None
    f.low, f.high = low, high
    return f


def simulate(ids, p, D, kind, policy, double=False):
    """ids: prompt and generated part (p: prompt length), D [anchors, 5]. -> [(generated token index of the anchor, right guesses, cycles)], and how often each source was right / used"""
    L, s, out, score = Lookup(ids), State(), [], defaultdict(lambda: [0, 0])
    last = len(ids) - 1                                                            # the last token needs no round of its own
    ahead, i = 1, p
    while i < last:
        fed, know, f, g, src, both = i, i, {i: 0.0}, {}, {}, {}                    # newest index fed, newest known; feed times; guesses; where the sources differed: (lookup, draft)
        tail, now, more = [ids[i], ids[i - 1], ids[i - 2]], 0.0, True
        look = L.ask(tail, know + 1)
        on_drafts = i - p < len(D)
        while True:
            back = f[know] + a.T                                                   # when the next result comes
            can = more and fed + 1 - know <= (min(ahead, a.most) if double else a.most) and fed + 1 <= last
            t = max(f[fed] + a.d, now)
            if can and t < back:
                k = fed - i                                                        # guesses so far
                draft = int(D[i - p][k]) if on_drafts and k < D.shape[1] else None
                got = policy(s, look, draft, k)
                if got is None: more = False; continue
                fed += 1
                f[fed], g[fed], src[fed], now = t, got[1], got[0], t
                if look and draft is not None and look[1] != draft: both[fed] = (look[1], draft)
                on_drafts = on_drafts and draft is not None and got[1] == draft
                tail = [got[1], tail[0], tail[1]]
                look = L.ask(tail, know + 1)
                continue
            now, know = back, know + 1
            if know in g:
                ok = g[know] == ids[know]
                score[src[know]][0] += ok; score[src[know]][1] += 1
                if know in both and hasattr(policy, "low"):
                    s.c = min(max(s.c + (both[know][0] == ids[know]) - (both[know][1] == ids[know]), policy.low), policy.high)
                if ok:
                    ahead = min(2 * ahead, a.most)
                    if know < last: continue
                else: ahead = 1
            break
        ok = know in g and g[know] == ids[know]
        out.append((i - p, know - i - (0 if ok else 1), now))
        i = know
    return out, score


def main():
    T = {}
    for n, (ids, p, _) in texts(a.transcripts, a.only).items():
        f = Path(a.accept) / "b6" / f"{n}.npy"
        if f.exists(): T[n] = (ids.tolist(), p, np.load(f), kinds(ids, p))
    short = [n for n in ("chat", "code", "json", "math", "tool", "chinese") if n in T]
    docs = [n for n in ("doc2k", "doc8k") if n in T]
    policies = [("no guesses", lambda *x: None, False), ("1. lookup as today (doubling)", lookup_only, True), ("1b. lookup, not limited", lookup_only, False), ("2. drafts only", drafts_only, False),
                ("3. lookup if 3 match, else draft, else lookup", long_first, False), ("4. drafts, then lookup", drafts_first, False)]
    policies += [(f"5. referee: lookup with 3 match leads while it won the disputes (counter {lo}..{hi}, from {at} on)", referee(lo, hi, at), False) for lo, hi, at in ((0, 1, 1), (-1, 1, 1), (-2, 2, 1), (-1, 2, 2), (-3, 3, 2))]
    policies += [("5b. the same, any match, -1..1 from 1 on", referee(-1, 1, 1, 1), False)]
    line = lambda c: print("| " + " | ".join(c) + " |")
    print(f"T = {a.T / 1e6:.2f} M, d = {a.d / 1e6:.2f} M cycles, {a.clock / 1e6:.0f} MHz. Tokens per second; every text weighs by its tokens ('all' = all tokens / all time).\n")
    head = ["policy", "all six", "without echo"] + short + docs + ["right / used: lookup", "drafts"]
    line(head); line(["---"] * len(head))
    res = {}
    for label, pol, dbl in policies:
        R, S = {}, defaultdict(lambda: [0, 0])
        for n in short + docs:
            R[n], sc = simulate(*T[n], pol, dbl)
            if n in short:
                for k, v in sc.items(): S[k][0] += v[0]; S[k][1] += v[1]
        def rate(names, echo=True):
            # tokens a round makes: its right guesses and the result that ends it (the last round of a text may end with a right guess)
            tok = cyc = 0
            for n in names:
                ends = [r[0] for r in R[n][1:]] + [len(T[n][0]) - 1 - T[n][1]]
                for (i, _, c), e in zip(R[n], ends):
                    if echo or T[n][3][i] != "echo": tok += e - i; cyc += c
            return tok / cyc * a.clock if cyc else float("nan")
        res[label] = {n: rate([n]) for n in short + docs} | {"all": rate(short), "rest": rate(short, False)}
        line([label, f"**{rate(short):.0f}**", f"**{rate(short, False):.0f}**"] + [f"{rate([n]):.0f}" for n in short + docs] + [f"{S[k][0]} / {S[k][1]}" for k in ("look", "draft")])
    # what decides: right answers of the two sources where both have one and they differ (the guesses before were right)
    C = defaultdict(lambda: [0, 0, 0])
    for n in short:
        ids, p, D, _ = T[n]
        L = Lookup(ids)
        for i in range(len(D)):
            for k in range(D.shape[1]):
                j = p + i + k + 1
                if j >= len(ids) or (k and D[i][k - 1] != ids[j - 1]): break
                q = L.ask([ids[j - 1], ids[j - 2], ids[j - 3]], p + i + 1)
                if q:
                    c = C[q[0], q[1] == int(D[i][k])]
                    c[0] += 1; c[1] += q[1] == ids[j]; c[2] += int(D[i][k]) == ids[j]
    print("\nWhere both sources have an answer and everything before is right (all anchors of the six texts):\n")
    line(["match length", "answers", "cases", "lookup right", "draft right"]); line(["---"] * 5)
    for (m, same), (c, x, y) in sorted(C.items(), reverse=True): line([str(m), "the same" if same else "different", str(c), f"{x / c:.1%}", f"{y / c:.1%}"])


main()
