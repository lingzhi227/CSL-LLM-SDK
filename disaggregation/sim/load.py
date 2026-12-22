"""A load: episodes of a trace with the times at which they start.  The simulation and the real replay read the same file, so they see the same calls.

    python3 sim/load.py --trace copilot --rate 60 --minutes 12 --limit 131072 --max-gap 60 --seed 1 --out load.json

Episodes are drawn at random from data/traces/calls_NAME.npz (sim/traces.py) and start as a Poisson process of `rate` episodes per hour.  toolagent has no conversations: a stretch of the recorded hour is taken as it is,
with its bursts, and only the time is scaled to `rate` calls per hour; calls share prefixes with earlier ones, given as numbers of 512-token blocks (`blocks`), and `old` is what earlier calls of the same load have brought.  A call that would be longer than `limit` tokens
(prompt and answer) is left out and its gap added to the next one.  The first call of an episode finds nothing in the cache (it comes after more than an hour, or is the first of all).  `old` of a later call is
what the provider had in its cache, as recorded, but not more than the conversation had at the end of the call before.  --max-gap shortens long pauses: for short validation runs only, and the same on both sides."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def episodes(trace, limit, max_gap=3600.0, ideal=False):
    """generator-free view: f(i) -> list of (prompt, old, out, gap, user)"""
    z = np.load(ROOT / f"data/traces/calls_{trace}.npz")
    first, P, N, O, G, U = (z[k] for k in ("first", "prompt", "new_ideal" if ideal else "new", "out", "gap", "user"))

    def get(i):
        out, have, carry = [], 0, 0.0
        for j in range(first[i], first[i + 1]):
            p, o = int(P[j]), int(O[j])
            gap = min(float(G[j]), max_gap) + carry if out else 0.0
            if p + o > limit:
                carry = min(gap, max_gap)
                continue
            old = min(p - int(N[j]), have, p - 1)
            out.append((p, max(0, old), o, round(gap, 3), bool(U[j])))
            have, carry = p + o, 0.0
        return out
    return len(first) - 1, get


def toolagent(rate, minutes, limit, seed):
    lines = [json.loads(x) for x in open(ROOT / "data/traces/mooncake/toolagent_trace.jsonl")]
    r, out, seen = np.random.default_rng(seed), [], set()
    scale, i = len(lines) / rate, int(r.integers(len(lines)))               # the recording lasts one hour
    t0, base = lines[i]["timestamp"], 0.0
    while True:
        d = lines[i % len(lines)]
        if i % len(lines) == 0 and i:
            base += 3.6e6 - t0; t0 = 0
        t = (base + d["timestamp"] - t0) / 1e3 * scale
        if t > 60 * minutes:
            return out
        i += 1
        p, o, h = int(d["input_length"]), max(1, int(d["output_length"])), d["hash_ids"]
        if p + o > limit:
            continue
        k = 0
        while k < len(h) and h[k] in seen:
            k += 1
        seen.update(h)
        out.append(dict(start=round(t, 3), calls=[(p, min(512 * k, p - 1), o, 0.0, True)], blocks=h))


_LINES = []


def toolagent_thin(rate, minutes, limit, seed):
    """the same recording at any rate for long runs: every recorded call is taken with the probability rate / 23,608, hour after hour, at a random moment of its 3 s slot (the recording has no finer time, so stretching it, as in
    `toolagent`, would leave 20 calls at the same instant at every speed)"""
    if not _LINES:
        _LINES.extend((d["timestamp"] / 1e3, int(d["input_length"]), max(1, int(d["output_length"])), d["hash_ids"]) for d in map(json.loads, open(ROOT / "data/traces/mooncake/toolagent_trace.jsonl")))
    r, out, seen, hour = np.random.default_rng(seed), [], set(), 0
    while 3600 * hour < 60 * minutes:
        pick = np.sort(r.choice(len(_LINES), size=r.poisson(rate), replace=rate > 0.5 * len(_LINES)))
        for j in pick:
            t, p, o, h = _LINES[j]
            if p + o <= limit:
                out.append([3600 * hour + t + r.uniform(0, 3), p, o, h])
        hour += 1
    out.sort(key=lambda x: x[0])
    res = []
    for t, p, o, h in out:
        k = 0
        while k < len(h) and h[k] in seen:
            k += 1
        seen.update(h)
        res.append(dict(start=float(t), calls=[(p, min(512 * k, p - 1), o, 0.0, True)], blocks=h))
    return res


def sessions(trace, n, minutes, limit, max_gap, seed):
    """n conversations at the same time for `minutes`, for short runs: each place starts somewhere inside a random episode, within the first 90 s, and takes another episode when one is over"""
    count, get = episodes(trace, limit, max_gap)
    r, out = np.random.default_rng(seed), []
    for _ in range(n):
        calls, t = [], 0.0
        while t < 60 * minutes and len(calls) < 600:
            e = get(int(r.integers(count)))
            if len(e) < 4:
                continue
            k = int(r.integers(len(e) - 2)) if not calls else 0
            part = [(p, o if j else 0, w, g if j or calls else 0.0, u) for j, (p, o, w, g, u) in enumerate(e[k:])]
            if calls:                                                       # the next episode of this place begins after a pause
                part[0] = part[0][:3] + (round(float(r.uniform(1, 10)), 3),) + part[0][4:]
            calls += part
            t += sum(c[3] + 0.004 * c[2] for c in part)                     # a lower bound of the time, so that the list never runs out in the window
        out.append(dict(start=round(float(r.uniform(0, 90)), 3), calls=calls))
    return out


def make(trace, rate, minutes, limit, max_gap, seed, ideal=False, max_calls=0, thin=False):
    if trace == "toolagent":
        return (toolagent_thin if thin else toolagent)(rate, minutes, limit, seed)
    n, get = episodes(trace, limit, max_gap, ideal)
    r, t, out = np.random.default_rng(seed), 0.0, []
    while True:
        t += r.exponential(3600.0 / rate)
        if t > 60 * minutes:
            return out
        e = get(int(r.integers(n)))
        if e:
            out.append(dict(start=round(t, 3), calls=e[:max_calls] if max_calls else e))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", required=True); p.add_argument("--rate", type=float, required=True); p.add_argument("--minutes", type=float, default=12); p.add_argument("--limit", type=int, required=True)
    p.add_argument("--max-gap", type=float, default=3600); p.add_argument("--seed", type=int, default=1); p.add_argument("--ideal", action="store_true"); p.add_argument("--out", required=True)
    a = p.parse_args()
    e = make(a.trace, a.rate, a.minutes, a.limit, a.max_gap, a.seed, a.ideal)
    json.dump(dict(trace=a.trace, rate_per_hour=a.rate, minutes=a.minutes, limit=a.limit, max_gap=a.max_gap, seed=a.seed, episodes=e), open(a.out, "w"))
    print(f"{a.out}: {len(e)} episodes, {sum(len(x['calls']) for x in e)} calls")
