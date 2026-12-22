"""Token gate: the golden model reads the WAFER's own tokens and says at every position which token it would have chosen.

    python models/muse/tests/gate.py OUT.json --gguf KQuant-Dynamic-Q4_K_XL.gguf --prompts prompts.json --out gate.json [--states DIR] [--only chat,code]
    long prompts, with golden's layers on a GPU (ref/gpu.py): ... --jobs jobs.json [--hidden DIR]   writes the texts to read (turns of one conversation as one text, without those stored in DIR); after `ref/gpu.py run GGUF jobs.json DIR`:  ... --hidden DIR   judges with its hidden states
    --hidden DIR also serves without a GPU: texts (or longer ones that begin with them) whose hidden states lie there are not read again, others are read here and stored there

OUT.json: tests/run_wafer.py, a list of runs dict(name, prompt (length), guesses, tokens, logits, ..). prompts.json: the list given to it, dict(name, tokens, ..). numpy only; threads: OMP_NUM_THREADS = OPENBLAS_NUM_THREADS.
Writes gate.json and the same as text beside it (gate.txt), and prints the text.

A token is  equal     golden's first choice on the same text before it
            near      golden's second choice, at most --near (0.5) logits behind after output_multiplier and soft cap
            FAILURE   anything else
Runs of one prompt must have the same tokens whatever the guesses were; identical ones are judged once. (Another fill order of the pools, `fill` in the run, changes the order of sums and with it the last bits: such
runs are compared and reported, but only runs of the same order have to agree.) The exit code is 0 only if something was judged, nothing failed and such runs agree.

The wafer's logit is 2^9 times the sum of its head on f16(h w), WITHOUT the final norm factor (csl/{stream,mid,norm}.csl: it does not change the argmax). To compare it with golden's logit of the same token it gets
golden's factor of that position, 1 / rms(h); the difference is given in official logits before the soft cap. It contains the error of the direction and of the length of h.

RAM: 20 GB of page cache for the GGUF, 0.11 MB per position. A prompt of 8,000 tokens takes 15 minutes with 12 threads; --states keeps golden's state after long prompts for the next time.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen.pack import EH                                      # noqa: E402
from models.muse.ref.model import F32, GGUFWeights, Model, cap           # noqa: E402

LONG = 1024                                                              # prompts from here on are kept in --states


class Reader:
    """golden hidden states of any text; what it shares with the text before is not computed again"""

    def __init__(self, gguf, states=None, chunk=256):
        self.m, self.states, self.chunk = Model(GGUFWeights(gguf)), Path(states) if states else None, chunk
        self.s, self.ids, self.h = None, [], None

    def _room(self, n):
        if self.s is not None and self.s.cap >= n: return
        old, self.s = self.s, self.m.new(n + 256)
        if old is not None:
            for a, b in zip(self.s.k + self.s.v, old.k + old.v): a[:len(self.ids)] = b[:len(self.ids)]

    def _file(self, prompt): return self.states / f"golden-{hashlib.sha256(np.array(prompt, np.int32).tobytes()).hexdigest()[:16]}.npz"

    def read(self, ids, prompt):
        """hidden vectors after the last layer of every position of ids; prompt: how many of them are the prompt"""
        same = next((i for i, (a, b) in enumerate(zip(ids, self.ids)) if a != b), min(len(ids), len(self.ids)))
        f = self._file(ids[:prompt]) if self.states and prompt >= LONG else None
        if f and f.exists() and same < prompt:
            z = np.load(f)
            assert z["ids"].tolist() == ids[:prompt], f
            self.s, self.ids = None, []
            self._room(len(ids))
            for i, (k, v) in enumerate(zip(self.s.k, self.s.v)): k[:prompt], v[:prompt] = z["k"][i], z["v"][i]
            self.ids, self.h, same = ids[:prompt], z["h"], prompt
        self._room(len(ids))
        self.ids = self.ids[:same]
        self.h = self.h[:same] if self.h is not None else np.empty((0, self.m.c.hidden_size), F32)
        for stop in ([prompt] if f and same < prompt else []) + [len(ids)]:
            while len(self.ids) < stop:
                new = ids[len(self.ids):min(stop, len(self.ids) + self.chunk)]
                self.s.n = len(self.ids)
                self.h = np.concatenate((self.h, self.m.forward([(self.s, new)], logits=None, chunk=self.chunk).hidden))
                self.ids = self.ids + new
            if f and stop == prompt and not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".tmp.npz")
                np.savez(tmp, ids=np.array(ids[:prompt]), k=np.stack([k[:prompt] for k in self.s.k]), v=np.stack([v[:prompt] for v in self.s.v]), h=self.h[:prompt])
                tmp.rename(f)
        return self.h


    def tail(self, ids, prompt):
        """those of the positions that made the tokens behind the prompt"""
        return self.read(ids, prompt)[prompt - 1:]


def job_name(name, ids): return f"{name}-{hashlib.sha256(np.array(ids, np.int32).tobytes()).hexdigest()[:8]}"


class Stored:
    """golden hidden states on disk (ref/gpu.py's files: ids, first, h), for every text that is a stored one or its beginning; a short text that is not there is read by the CPU and stored"""

    def __init__(self, gguf, folder, states=None):
        self.reader, self.folder = Reader(gguf, states), Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.m = self.reader.m
        self.known = {f: np.load(f)["ids"] for f in self.folder.glob("*.npz")}

    def stored(self, ids, prompt):
        want = np.array(ids)
        for f, have in self.known.items():
            if len(have) >= len(want) and np.array_equal(have[:len(want)], want):
                with np.load(f) as z:
                    if int(z["first"]) <= prompt - 1: return z["h"][prompt - 1 - int(z["first"]):len(want) - int(z["first"])]

    def tail(self, ids, prompt):
        want, h = np.array(ids), self.stored(ids, prompt)
        if h is not None: return h
        assert len(ids) <= 4096, f"{len(ids)} positions and no stored hidden states: --jobs and ref/gpu.py first"
        h = self.reader.tail(ids, prompt)
        f = self.folder / f"{job_name('text', ids)}.npz"
        np.savez(f, ids=want.astype(np.int32), first=prompt - 1, h=h)
        self.known[f] = want
        return h


def judge(reader, prompt, tokens, logits, near=0.5, xs=0):
    """One list of tokens behind a prompt -> dict of arrays, one entry per token"""
    m, c = reader.m, reader.m.c
    h = reader.tail(list(prompt) + list(tokens[:-1]), len(prompt))
    tok = np.array(tokens)
    assert len(h) == len(tok)
    r = []
    for i in range(0, len(tok), 64):
        z = m.logits(h[i:i + 64])
        t, n = tok[i:i + 64], np.arange(len(z))
        first = z.argmax(-1)
        own = z[n, t]
        rank = (z > own[:, None]).sum(-1) + ((z == own[:, None]) & (np.arange(z.shape[1]) < t[:, None])).sum(-1)      # 0: golden's first choice (equal logits: the smaller id first)
        top = z[n, first]
        z[n, first] = -np.inf
        second = z.argmax(-1)
        y = cap(np.stack([top, z[n, second], own]), c.final_logit_softcapping)
        r.append((first, second, rank, y[0] - y[2], y[0] - y[1], own))
    first, second, rank, gap, margin, own = (np.concatenate(x) for x in zip(*r))
    equal = tok == first
    near_tie = ~equal & (tok == second) & (gap <= near)
    out = dict(token=tok, golden=first, rank=rank, gap=gap, margin=margin, equal=equal, near=near_tie, failure=~equal & ~near_tie)
    if logits is not None:
        rms = np.sqrt((h * h).mean(-1) + F32(c.rms_norm_eps))
        wafer = np.array(logits, np.float64) * 2.0 ** (xs - EH) / rms * c.output_multiplier
        out["logit_difference"] = wafer - own
        out["logit"] = own
    return out


def label(r): return f"guesses {r['guesses']}" + (f", {r['fill']}" if r.get("fill") else "")


def report(runs, results, near):
    """lines of text and the json; runs: [(run, key of its tokens)], results: key -> judge()"""
    lines, js, ok = [], [], True
    by_name = {}
    for r, key in runs: by_name.setdefault(r["name"], []).append((r, key))
    total = dict(tokens=0, equal=0, near=0, failures=0)
    diffs = []
    for name, rs in by_name.items():
        for key in dict.fromkeys(k for _, k in rs):
            x = results[key]
            who = [label(r) for r, k in rs if k == key]
            n = dict(tokens=len(x["token"]), equal=int(x["equal"].sum()), near=int(x["near"].sum()), failures=int(x["failure"].sum()))
            for k in total: total[k] += n[k]
            d = x.get("logit_difference")
            p = rs[0][0]["prompt"]
            lines.append(f"{name} ({', '.join(who)}): prompt {p}, {n['tokens']} tokens: {n['equal']} equal, {n['near']} near ties, {n['failures']} FAILURES" +
                         (f"; largest logit, wafer - golden: mean {d.mean():+.4f}, mean size {np.abs(d).mean():.4f}, largest {np.abs(d).max():.4f} at token {int(np.abs(d).argmax())}" if d is not None else "; no logits in the run"))
            if d is not None: diffs.append(d)
            bad = [dict(index=int(i), position=int(p + i), wafer=int(x["token"][i]), golden=int(x["golden"][i]), rank=int(x["rank"][i]) + 1, gap=round(float(x["gap"][i]), 4), kind="near" if x["near"][i] else "failure")
                   for i in np.flatnonzero(~x["equal"])]
            for b in bad[:40]:
                lines.append(f"    {'near tie' if b['kind'] == 'near' else 'FAILURE '} token {b['index']:4d} (position {b['position']}): wafer {b['wafer']}, golden {b['golden']}; the wafer's is golden's number {b['rank']}, {b['gap']:.3f} logits behind")
            if len(bad) > 40: lines.append(f"    ... {len(bad) - 40} more in the json")
            ok &= n["failures"] == 0
            js.append(dict(name=name, runs=who, prompt=p, **n, unequal=bad) | (dict(logit_difference=dict(mean=float(d.mean()), mean_size=float(np.abs(d).mean()), largest=float(np.abs(d).max()), all=[round(float(v), 5) for v in d]), golden_logit=[round(float(v), 5) for v in x["logit"]]) if d is not None else {}))
        if len(rs) > 1:                                                  # the same prompt with other guesses
            a = rs[0][0]["tokens"]
            for r, _ in rs[1:]:
                k = min(len(a), len(r["tokens"]))
                same = r["tokens"][:k] == a[:k]
                at = next((i for i in range(k) if a[i] != r["tokens"][i]), None)
                must = r.get("fill") == rs[0][0].get("fill")
                lines.append(f"{name}: runs ({label(rs[0][0])}) and ({label(r)}): " + (f"IDENTICAL, {k} tokens" if same and len(a) == len(r["tokens"]) else
                             f"identical in their first {k} tokens, lengths {len(a)} and {len(r['tokens'])}" if same else f"NOT IDENTICAL from token {at} on" + ("" if must else " (allowed: another fill order)")))
                js.append(dict(name=name, compared=[label(rs[0][0]), label(r)], must_agree=must, identical=bool(same and len(a) == len(r["tokens"])), common=k, differs_at=at))
                ok &= same or not must
    s = f"TOTAL: {total['tokens']} tokens judged: {total['equal']} equal, {total['near']} near ties (second choice, at most {near} behind), {total['failures']} FAILURES"
    if diffs:
        d = np.concatenate(diffs)
        s += f"; largest logit, wafer - golden: mean size {np.abs(d).mean():.4f}, largest {np.abs(d).max():.4f}"
    ok = bool(ok and total["tokens"])
    lines += [s, "GATE " + ("PASSED" if ok else "NOT PASSED" if total["tokens"] else "NOT PASSED: nothing was judged")]
    return lines, dict(passed=ok, near=near, total=total, runs=js)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", help="OUT.json, or several separated by commas (with --jobs)")
    ap.add_argument("--gguf", required=True, help="KQuant-Dynamic-Q4_K_XL.gguf")
    ap.add_argument("--prompts", required=True, help="the prompts the run was given")
    ap.add_argument("--out", default="gate.json"); ap.add_argument("--states"); ap.add_argument("--only"); ap.add_argument("--near", type=float, default=0.5); ap.add_argument("--xs", type=int, default=0, help="Scales.XS of the run")
    ap.add_argument("--jobs", help="write the texts for ref/gpu.py and stop"); ap.add_argument("--hidden", help="folder of golden hidden states (from ref/gpu.py or earlier gates)")
    a = ap.parse_args()
    runs, prompts = [r for f in a.runs.split(",") for r in json.loads(Path(f).read_text())], {p["name"]: p["tokens"] for p in json.loads(Path(a.prompts).read_text())}
    assert a.jobs or "," not in a.runs, "judge the files one by one"
    runs = [r for r in runs if not a.only or r["name"] in a.only.split(",")]
    for r in runs:
        assert r["name"] in prompts, f"no prompt {r['name']} in {a.prompts}"
        assert len(prompts[r["name"]]) == r["prompt"], f"{r['name']}: the prompt in {a.prompts} has {len(prompts[r['name']])} tokens, the run had {r['prompt']}"
    if a.jobs:
        st, jobs = Stored(a.gguf, a.hidden) if a.hidden else None, []
        for ids, p in sorted(((prompts[r["name"]] + r["tokens"][:-1], r["prompt"]) for r in runs if r["tokens"]), key=lambda t: -len(t[0])):
            if st and st.stored(ids, p) is not None: continue
            j = next((j for j in jobs if j["ids"][:len(ids)] == ids), None)               # a later turn of the same conversation contains this one
            if j: j["first"] = min(j["first"], p - 1)
            else: jobs.append(dict(ids=ids, first=p - 1))
        groups = []                                                                       # texts with a long common beginning are read once up to where they part (the trunk), then their tails
        for j in jobs:
            for g in groups:
                n = next((i for i, (x, y) in enumerate(zip(g["ids"], j["ids"])) if x != y), min(len(g["ids"]), len(j["ids"])))
                if n >= 2048 and n >= .9 * len(g["ids"]):
                    g["texts"].append(j["ids"]); g["ids"], g["first"] = g["ids"][:n], min(g["first"], j["first"])
                    break
            else: groups.append(dict(ids=j["ids"], first=j["first"], texts=[j["ids"]]))
        out = []
        for g in groups:
            n = len(g["ids"]) if len(g["texts"]) > 1 else len(g["texts"][0])
            tails = [dict(name=job_name("text", t), ids=t[n:]) for t in g["texts"] if len(t) > n]
            out.append(dict(name=job_name("text", g["ids"][:n]), ids=g["ids"][:n], keep=n - min(g["first"], n - 1), tails=tails))
            print(f"{n} positions, {out[-1]['keep']} kept" + (f", then tails of {[len(t['ids']) for t in tails]}" if tails else ""))
        Path(a.jobs).write_text(json.dumps(out))
        print(f"{len(out)} texts, {sum(len(j['ids']) + sum(len(t['ids']) for t in j['tails']) for j in out)} positions")
        return
    reader, results, todo = Stored(a.gguf, a.hidden, a.states) if a.hidden else Reader(a.gguf, a.states), {}, []
    for r in runs:
        if not r["tokens"]: print(f"{r['name']} ({label(r)}): no tokens, left out"); continue
        key = (r["name"], tuple(r["tokens"]))
        todo.append((r, key))
        if key in results: continue
        t = time.time()
        results[key] = judge(reader, prompts[r["name"]], r["tokens"], r.get("logits"), a.near, a.xs)
        print(f"[{r['name']}, {label(r)}: {r['prompt']} + {len(r['tokens'])} tokens in {time.time() - t:.0f} s]", flush=True)
    lines, js = report(todo, results, a.near)
    js["source"] = str(a.runs)
    Path(a.out).write_text(json.dumps(js, indent=1) + "\n")
    Path(a.out).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if js["passed"] else 1)


if __name__ == "__main__": main()
