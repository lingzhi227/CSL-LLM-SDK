"""From guesses to tokens per second: the token loop replayed on recorded answers.

    python3 speed.py --tokens tokens-all.json --measured ../../evidence/wafer-hw-004/tokens.json                          the lookup of version 1 against the CS-3's own speeds: is the model right?
    python3 speed.py --tokens .. --measured .. --chains drall.json --td 40000 [--extra N]                                 the drafter

The model. A position enters the first region no sooner than PACE cycles (the slowest region) after the one before, and its result, the next token, is back LAT cycles later. Guesses follow a token while
its result is under way. A wrong one is noticed when the result of the position before it comes back; the right token then enters behind the wrong ones. LAT comes from the measured plain speed, PACE from
the regions' cycles in speed.txt.
Lookup: the continuation of the latest place among the known tokens where the last one to three tokens occurred before (csl/lookup.csl of version 1), at most `most` guesses under way.
Drafter: a chain starts at a known token; its guess k is ready TD0 + k TD cycles after that token is known. The chain goes on as long as its guesses are right.
"""
import argparse
import json
from pathlib import Path

CLOCK = 749e6


def lookup(known, tail):
    """tail: the last three tokens, guesses included, newest last"""
    best = (0, None)
    for i in range(len(known) - 2, -1, -1):
        m = 0
        while m < 3 and i >= m and m < len(tail) and known[i - m] == tail[-1 - m]: m += 1
        if m > best[0]:
            best = (m, known[i + 1])
            if m == 3: break
    return best


def replay(prompt, answer, lat, pace, most=13, chains=None, td=0, td0=0, use_lookup=True, least=1):
    """Cycles from the first token to the last. chains[i]: the drafter's guesses for the tokens after answer[i]. least: a lookup counts from so many matching tokens on, if there is a drafter."""
    T, last = len(answer), -1e18
    fed = {}                                                             # index -> time it entered, right ones
    known_at, base, i = 0.0, 0, 0                                        # token i is known now; the drafter's chain started at `base`
    base_at = 0.0
    n_fed = n_right = 0
    while i < T - 1:
        if i not in fed:                                                 # not guessed, or guessed wrongly
            last = fed[i] = max(known_at, last + pace); base, base_at = i, known_at
        back = fed[i] + lat                                              # token i + 1 is known then
        # guesses that enter before that
        j = max(fed) + 1
        wrong = None
        seq = prompt + answer[:i + 1]
        ahead = answer[i + 1:j]
        while j <= i + most:
            g, ready = None, 0.0
            if chains is not None and j - base - 1 < len(chains[base]): g, ready = chains[base][j - base - 1], base_at + td0 + (j - base) * td
            if use_lookup:
                tail = (seq + ahead)[-3:]
                m, x = lookup(seq, tail)
                if m >= (least if chains is not None else 1) and (g is None or m >= least): g, ready = x, last + 1500 if g is None or x != g else ready
            if g is None: break
            f = max(ready, last + pace)
            if f >= back: break
            last = f; n_fed += 1
            if j < T and g == answer[j]: fed[j] = f; n_right += 1; ahead = ahead + [g]; j += 1
            else: wrong = j; break
        if wrong is not None:                                            # later guesses follow the wrong one until it is noticed: they take the entry
            t = fed[wrong - 1] + lat
            under = wrong - i
            while last + max(pace, td if chains is not None else 0) < t and under < most: last += max(pace, td if chains is not None else 0); under += 1
            # everything up to `wrong` is right: go there
            i, known_at = wrong, t
            continue
        i, known_at = i + 1, back
    return known_at, n_fed, n_right


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", required=True); p.add_argument("--measured", required=True); p.add_argument("--chains")
    p.add_argument("--td", type=float, nargs="*", default=[40000]); p.add_argument("--td0", type=float, default=0); p.add_argument("--least", type=int, default=4); p.add_argument("--most", type=int, default=14)
    a = p.parse_args()
    text = {r["text"]: r for r in json.loads(Path(a.tokens).read_text())["runs"]}
    seen = {}
    for r in json.loads(Path(a.measured).read_text())["runs"]: seen.setdefault(r["text"], {})[bool(r["guesses"])] = r
    pace = {8000: 42100, 32000: 55970, 64000: 73140, 130000: 108990}
    ch = {r["text"]: r["guess"] for r in json.loads(Path(a.chains).read_text())} if a.chains else {}
    head = f"{'':16} {'prompt':>7} {'plain':>6} {'lookup: CS-3':>13} {'model':>6}" + "".join(f"  drafter {t / 1e3:.0f}k, + lookup" for t in a.td if ch)
    print(head)
    tot = {}
    for t, m in seen.items():
        if t not in text or False not in m: continue
        r = text[t]; n = len(r["prompt_ids"]); T = len(r["tokens"])
        lat, pc = m[False]["cycles_per_token"], pace.get(n, 36500)
        sp = lambda c: CLOCK * (T - 1) / c
        most = min(13, max(0, int((10 * 31e3 + 5 * (35e3 + 110.0 * n / 234) + 25e3) / (35e3 + 110.0 * n / 234)) - 2))
        row = [sp(replay(r["prompt_ids"], r["tokens"], lat, pc, most)[0])]
        if ch:
            for td in a.td:
                kw = dict(chains=ch[t], td=td, td0=a.td0)
                row += [sp(replay(r["prompt_ids"], r["tokens"], lat, pc, a.most, use_lookup=False, **kw)[0]), sp(replay(r["prompt_ids"], r["tokens"], lat, pc, a.most, least=a.least, **kw)[0])]
        print(f"{t:16} {n:7} {m[False]['tokens_per_s']:6.0f} {m[True]['tokens_per_s']:13.0f} {row[0]:6.0f}" + "".join(f" {v:10.0f}" for v in row[1:]))
