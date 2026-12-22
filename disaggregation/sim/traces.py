#!/usr/bin/env python3
"""The three public agent traces in one small format:  python3 sim/traces.py  ->  data/traces/calls_NAME.npz and data/derived/trace_stats.csv.   Needs the traces (data/get_traces.sh, about 0.7 GB).

One entry per model call: prompt tokens, `new` (not in the provider's cache, as recorded), `new_ideal` (what is new if the whole last call of the same conversation had been kept), written tokens, `gap` seconds since the
end of the last call of the same episode (tools, or the user), `user` = the gap ended with a message of the user.  `first` holds the index of the first call of every episode, plus the end.

An EPISODE is a session cut wherever more than one hour passes between two calls: the unit that arrives in the simulation.  Failed and cancelled calls (no token counts) are dropped, their time goes into the gap.
TraceLab: a call starts with its last input event (user message or tool result) and ends with its last output event.
Copilot: one weekday, 3 June 2026; start = timestamp, end = start + duration.
ToolAgent: single requests of one hour with recorded arrival times and hashes of 512-token blocks, no sessions; `new` = what no earlier request of the hour had as a prefix; every call is its own episode."""
import csv
import datetime
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "data/traces"
CUT = 3600.0


def sec(s):
    return datetime.datetime.fromisoformat(s[:26].rstrip("Z") + "+00:00").timestamp()


def episodes(sessions):
    """[[(start, end, prompt, new, out, user), ...], ...] -> arrays"""
    P, N, I, O, G, U, A, first = [], [], [], [], [], [], [], [0]
    for s in sessions:
        s.sort(key=lambda c: c[0])
        last = None
        for start, end, prompt, new, out, user in s:
            gap = 0.0 if last is None else max(0.0, start - last[0])
            if last is not None and gap > CUT:
                first.append(len(P)); last_gap = 0.0
            else:
                last_gap = gap
            if last is not None and prompt >= last[1]:
                ideal = max(1, min(new if new > 0 else 1, prompt - last[1] - last[2] if prompt > last[1] + last[2] else prompt - last[1] or 1))
            else:
                ideal = new
            P.append(prompt); N.append(max(1, new)); I.append(max(1, ideal)); O.append(max(1, out)); G.append(last_gap); U.append(user); A.append(start)
            last = (max(end, start), prompt, out)
        if len(P) > first[-1]:
            first.append(len(P))
    return dict(prompt=np.array(P, np.int32), new=np.array(N, np.int32), new_ideal=np.array(I, np.int32), out=np.array(O, np.int32), gap=np.array(G, np.float32), user=np.array(U, bool),
                start=np.array(A, np.float64), first=np.array(first, np.int64))


def tracelab():
    ses, seen = {}, set()
    for line in gzip.open(T / "tracelab/syfi_coding_trace.jsonl.gz", "rt"):
        d = json.loads(line)
        if d["round_id"] in seen:                                 # 4 % of the rounds stand twice in the release (sessions that were resumed or forked)
            continue
        seen.add(d["round_id"])
        ev = d["timing_events"]
        if not ev or not d.get("input_tokens_total") or d.get("output_tokens") is None:
            continue
        inp = [sec(e["timestamp"]) for e in ev if e["event_type"] in ("user_message", "tool_result")]
        outp = [sec(e["timestamp"]) for e in ev if e["event_type"] not in ("user_message", "tool_result")]
        if not inp and not outp:
            continue
        start = max(inp) if inp else min(outp)
        ses.setdefault(d["session_id"], []).append((start, max(outp) if outp else start, int(d["input_tokens_total"]), int(d["newly_append_tokens"] or 0), int(d["output_tokens"]), (d.get("current_user_message_count") or 0) > 0))
    return list(ses.values())


def copilot():
    out = []
    for f in sorted((T / "copilot/day/date=2026-06-03").glob("shard-*.jsonl.gz")):
        for line in gzip.open(f, "rt"):
            s = []
            for turn in json.loads(line)["turns"]:
                for c in turn["llm_calls"]:
                    t = c["tokens"]
                    if not t or not t.get("prompt") or not t.get("completion"):
                        continue
                    a = sec(c["timestamp"])
                    s.append((a, a + (c["duration_ms"] or 0) / 1e3, int(t["prompt"]), int(t["prompt"]) - int(t["cached"] or 0), int(t["completion"]), c["initiator_type"] == "user"))
            if s:
                out.append(s)
    return out


def toolagent():
    seen, out = set(), []
    for line in open(T / "mooncake/toolagent_trace.jsonl"):
        d = json.loads(line)
        h, k = d["hash_ids"], 0
        while k < len(h) and tuple(h[:k + 1][-1:]) and h[k] in seen:          # a hash stands for the whole prefix up to its block
            k += 1
        seen.update(h)
        a = d["timestamp"] / 1e3
        out.append([(a, a, int(d["input_length"]), max(1, int(d["input_length"]) - 512 * k), int(d["output_length"]), True)])
    return out


def main():
    rows = []
    for name, load in (("tracelab", tracelab), ("copilot", copilot), ("toolagent", toolagent)):
        if len(sys.argv) == 1 or name in sys.argv[1:]:              # with names: make only these again, the table is written for all
            np.savez_compressed(T / f"calls_{name}.npz", **episodes(load()))
        e = np.load(T / f"calls_{name}.npz")
        e = {k: e[k] for k in e.files}
        n = np.diff(e["first"])
        q = lambda x, p: float(np.percentile(x, p))
        gap = e["gap"][np.setdiff1d(np.arange(len(e["gap"])), e["first"][:-1])]
        r = dict(trace=name, episodes=len(n), calls=len(e["prompt"]), calls_per_episode_mean=n.mean(), calls_per_episode_median=np.median(n))
        for k in ("prompt", "new", "new_ideal", "out"):
            r.update({f"{k}_mean": e[k].mean(), f"{k}_p50": q(e[k], 50), f"{k}_p90": q(e[k], 90), f"{k}_p99": q(e[k], 99)})
        if len(gap):
            r.update(gap_s_mean=gap.mean(), gap_s_p50=q(gap, 50), gap_s_p90=q(gap, 90), gap_s_p99=q(gap, 99))
        for lim in (44352, 131072, 262144):
            r[f"calls_over_{lim}"] = float((e["prompt"] + e["out"] > lim).mean())
        rows.append({k: v if isinstance(v, (str, int)) else round(float(v), 4) for k, v in r.items()})
        print(json.dumps(rows[-1]), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT / "data/derived/trace_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
