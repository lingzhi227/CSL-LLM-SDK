#!/usr/bin/env python3
"""X2: several users at the same time, two ways to take KV off the wafer (and a third for GPT-OSS).        x2_users.py make | test | predict | compare  [x1]      (run from analysis/)

  make      data/derived/x2-runs.txt: the runs, for gpu/users_run.cu
  predict   data/derived/x2_prediction.csv from data/gpu/x2-dev-002_parts.json (requests alone, messages alone) and the wafer's clock, BEFORE the coupled runs.  Nothing is fitted to a coupled run
  compare   data/derived/x2_result.csv, x2_best.csv: errors, the best number of groups, and the number of users at which the two ways cross

Model of the wafer (its times are measured for one user; that it serves several users in turn is NOT built in any of our engines: W6): four regions, each holds a quarter of the layers.  U users are divided into M groups.  A group goes
through a layer: wait for the region, the region computes for the users of the group one after the other (a us each), messages to the cards, answers, next layer.  While a group waits for its answers the region serves another group.
A card answers requests in the order of arrival; a request that waits behind another one needs less than one that comes alone, because its start is hidden (both measured).  M is chosen by whoever builds the system, so for every way
and every number of users the best M counts.
  KV    the wafer keeps c = room / U positions of every user and layer and scans them while the GPU scans the others (u w(c) for a group of u)
  AFDL  no KV on the wafer, the projections of the long-context layers on the GPU
  AFD   GPT-OSS only: all attention layers on the GPU
  KV+k, AFDL+k   as KV and AFDL, but k layers with a growing cache stay on the wafer completely, as many as fit for all users: the rule of X4 applied to both ways.  For every number of users "KV" below means the better of KV and KV+k,
        "AFDL" the better of AFDL and AFDL+k, each with its best M

How a request uses the cards (`split`):  0  users over cards, every card reads all projection weights (X2).   1  heads over cards: every card has a quarter of the heads of every user and a quarter of the projections (tensor parallel); the
cards exchange nothing, since heads are independent and the front adds up the four parts of the last projection, which is counted as free.  That is the strongest form of BOTH ways for few users (X1, commands with `x1`).

Fixed before the runs of the real grid (64K tokens, 436 runs): for KV and AFDL with and without whole layers the median error is at most 3 % and the largest at most 10 %; AFD is known from the test list (32K tokens) to be predicted up to
10 % too fast, because the many small requests of the window layers are bound by the CPU that starts them.  And the statements of the prediction that count: where AFDL/KV falls to 1.05 or below ("equal"), and which M and k are best.
X1, fixed before its runs (706 runs at 64K, predictions with the second version of the program): median error at most 3 %, largest at most 10 %, for all ways.  Tried before on 196 runs at 32K tokens: median 0.6 %, largest 5.7 %."""
import csv
import heapq
import json
import random
import sys

import placement as p
import strategies as s

D = p.ROOT / "data"
MODES, CTX, TOKENS, DELAYS = ("KV", "AFDL", "AFD", "KV+k", "AFDL+k"), 65536, 60, (0, 100)
DEF = [dict(name="Qwen3.8-27B", nq=6144, heads=24, dm=5120, longs=16, kv=4096), dict(name="GPT-OSS-20B", nq=4096, heads=64, dm=2880, longs=12, kv=2048)]
MODEL = (s.Qwen, s.Oss)
FIELDS = "id m mode users groups cards n c tokens delay a w k aw ww gap split".split()
KIND = {0: 0, 1: 1, 2: 2, 3: 0, 4: 1}


def wafer(m, mode, U, n=CTX):
    """k whole layers, c positions per user of every other layer on the wafer; us per user: compute and own scan of a layer that crosses (a, w), the same of a whole layer (aw, ww)"""
    M = MODEL[m]
    full = M.rest / M.N
    if mode == 2:
        return dict(k=0, c=0, a=(sum(M.ffn) + M.other) / M.layers, w=0.0, aw=0.0, ww=0.0)
    k = min(M.N - 1, int(M.N * M.room // (U * n))) if mode > 2 else 0
    c = int((M.N * M.room / U - k * n) / (M.N - k)) // 64 * 64 if KIND[mode] == 0 else 0
    if m == 0:                                                               # pools with more or fewer pages than today, as in placement.py: the positions per page are the same in all of them
        w, ww = p.w(min(M.room / U, p.C)) if c else 0.0, p.w(n, U * n / p.C) if k else 0.0
    else:
        w, ww = M.w(c), M.w(n) if k else 0.0                                 # today's pool, not changed [cautious]
    return dict(k=k, c=c, a=full if KIND[mode] == 0 else full - M.attn_rest, w=w, aw=full if k else 0.0, ww=ww)


def grid(test=False, exp="x2"):
    """(model, mode, users, groups, cards, split).  x2: users over cards only.  x1: the same and heads over four cards, all with the second version of the program (requests as CUDA graphs)"""
    for m in (0, 1):
        if test:
            sizes = [(1, 0, (2, 8) if m == 0 else (8, 16)), (4, 0, (4, 16) if m == 0 else (8, 32))]
        else:
            sizes = [(1, 0, (1, 2, 4, 8) if m == 0 else (4, 8, 16)), (4, 0, (4, 8, 16, 32) if m == 0 else (4, 8, 16, 32, 64))]
        if exp == "x1":
            sizes.append((4, 1, ((2, 8) if m == 0 else (8, 32)) if test else (1, 2, 4, 8, 16, 32) if m == 0 else (4, 8, 16, 32, 64)))
        for cards, split, users in sizes:
            for U in users:
                for mode in ((0, 1, 3, 4) if m == 0 else (0, 1, 2, 3, 4)):
                    if mode > 2 and not wafer(m, mode, U, 32768 if test else CTX)["k"]:
                        continue
                    for M in (1, 2, 4, 8):
                        if M <= U:
                            yield m, mode, U, M, cards, split


def make(exp="x2"):
    for name, ctx, test in ((f"{exp}-runs", CTX, False), (f"{exp}-test", 32768, True)):
        i = 0
        with open(D / f"derived/{name}.txt", "w") as f:
            f.write("# " + " ".join(FIELDS) + "      model 0 Qwen3.8-27B, 1 GPT-OSS-20B; mode 0 shared KV, 1 long attention layers on the GPU, 2 all attention layers, 3 and 4: 0 and 1 with k whole layers on the wafer; a, w, aw, ww: us of the wafer per user\n")
            for m, mode, U, M, cards, split in grid(test, exp):
                x = wafer(m, mode, U, ctx)
                for d in DELAYS[:1] if test else DELAYS:
                    f.write(f"{i} {m} {mode} {U} {M} {cards} {ctx} {x['c']} {TOKENS} {d} {x['a']:.3f} {x['w']:.3f} {x['k']} {x['aw']:.3f} {x['ww']:.3f} 0 {split}\n"); i += 1
        print(name, i, "runs")


PARTS = {"x2": "x2-dev-002", "x1": "x1-dev-004"}
TEST = {"x2": "x2-dev-003", "x1": "x1-dev-005"}


def runs(name="x2-runs"):
    for x in open(D / f"derived/{name}.txt"):
        if x[0] != "#":
            v = x.split()
            yield dict(dict(split=0), **{k: (float(b) if k in ("delay", "a", "w", "aw", "ww", "gap") else int(b)) for k, b in zip(FIELDS, v)})


def load(name):
    r = json.load(open(D / f"gpu/{name}.json"))["rows"]
    req = {(x["model"], x["mode"], x["users"], x["positions"], x.get("heads_over", 1)): (x["alone_us"], x["behind_another_us"], (x["alone_p90_us"] - x["alone_p10_us"]) / 2.56, x.get("cpu_us")) for x in r if x["part"] == "request"}
    ch = {(x["cards"], x["bytes_out"], x["bytes_back"]): x["median_us"] for x in r if x["part"] == "channel"}
    return req, ch


def here(r, g, card):
    u = r["users"] // r["groups"]
    if r["split"]:
        return u
    return sum(i % r["cards"] == card for i in range(g * u, (g + 1) * u))


def simulate(r, req, ch, seeds=5):
    """mean time of a token of one user [us].  With the scatter of the requests as measured alone, since without any scatter groups that share a card stay in step for ever, which real ones do not (seen in the test runs at 32K tokens)"""
    f = one if next(iter(req.values()))[3] is None else one_cpu
    return sum(f(r, req, ch, random.Random(s)) for s in range(seeds)) / seeds


def one(r, req, ch, rnd, only=0):
    """the same rules as the front and the servers of users_run.cu, with the times of the parts"""
    d, m, mode, G, C, kw = DEF[r["m"]], r["m"], KIND[r["mode"]], r["groups"], r["cards"], r["k"]
    L = d["longs"] * (2 if mode == 2 else 1)
    hs = C if r["split"] else 1
    up, down = (d["nq"] // hs if mode == 0 else d["dm"]) * 2, (d["nq"] // hs * 2 + d["heads"] // hs * 4) if mode == 0 else d["dm"] * 2
    u = r["users"] // G
    whole = [bool(kw) and (x + 1) * kw // L > x * kw // L for x in range(L)]
    uc = [[here(r, g, c) for c in range(C)] for g in range(G)]
    half = []
    for g in range(G):
        busy = sum(x > 0 for x in uc[g]); most = max(uc[g])
        half.append(ch[busy, most * up, most * down] / 2)
    region, waits, busy_until = [0.0] * 4, [[] for _ in range(4)], [0.0] * C
    l, tok, begin, times, seq = [0] * G, [0] * G, [0.0] * G, [[] for _ in range(G)], 0
    q = []

    def push(t, kind, g):
        nonlocal seq
        heapq.heappush(q, (t, seq, kind, g)); seq += 1
    for g in range(only or G):
        begin[g] = g * r["gap"]
        push(begin[g], "ready", g)
    while q:
        t, _, kind, g = heapq.heappop(q)
        if kind == "ready":
            waits[l[g] * 4 // L].append((t, g))
        elif kind == "sent":
            T = r["n"] - r["c"] if not (mode == 2 and l[g] % 2 == 0) else 128
            back = 0.0
            for c in range(C):
                if uc[g][c]:
                    alone, behind, sd, _ = req[m, mode, uc[g][c], T, hs]
                    x = rnd.gauss(0.0, sd)
                    busy_until[c] = max(t + half[g] + alone + x, busy_until[c] + behind + x)
                    back = max(back, busy_until[c])
            own = t - r["delay"] / 2 + u * r["w"]
            push(max(back + half[g] + r["delay"] / 2, own), "back", g)
        elif kind == "back":
            l[g] += 1
            if l[g] == L:
                l[g] = 0; times[g].append(t - begin[g]); begin[g] = t; tok[g] += 1
                if tok[g] == r["tokens"]:
                    continue
            push(t, "ready", g)
            continue                                                         # the group queues at its region before the region is looked at
        for k in range(4):
            if waits[k] and region[k] <= t:
                waits[k].sort(); t0, w = waits[k].pop(0)
                region[k] = max(t0, region[k]) + u * (r["aw"] if whole[l[w]] else r["a"])
                if whole[l[w]]:
                    push(region[k] + u * r["ww"], "back", w)
                else:
                    push(region[k] + r["delay"] / 2, "sent", w)
                push(region[k], "free", w)
    v = [x for g in range(only or G) for x in times[g][r["tokens"] // 4:-1]]
    return sum(v) / len(v)


def one_cpu(r, req, ch, rnd, only=0):
    """as `one`, and the CPU of every server, which does one thing at a time: start a request (cpu us, measured), or see that one has ended and send its answer.  Needed for small requests of several groups: the test runs of X1 were up to 20 %
    slower than predicted without it"""
    d, m, mode, G, C, kw = DEF[r["m"]], r["m"], KIND[r["mode"]], r["groups"], r["cards"], r["k"]
    L = d["longs"] * (2 if mode == 2 else 1)
    hs = C if r["split"] else 1
    up, down = (d["nq"] // hs if mode == 0 else d["dm"]) * 2, (d["nq"] // hs * 2 + d["heads"] // hs * 4) if mode == 0 else d["dm"] * 2
    u = r["users"] // G
    whole = [bool(kw) and (x + 1) * kw // L > x * kw // L for x in range(L)]
    uc = [[here(r, g, c) for c in range(C)] for g in range(G)]
    half = [ch[sum(x > 0 for x in uc[g]), max(uc[g]) * up, max(uc[g]) * down] / 2 for g in range(G)]
    region, waits, gpu, cpu = [0.0] * 4, [[] for _ in range(4)], [0.0] * C, [0.0] * C
    l, tok, begin, times, own, back, left, seq = [0] * G, [0] * G, [0.0] * G, [[] for _ in range(G)], [0.0] * G, [0.0] * G, [0] * G, 0
    q = []

    def push(t, kind, g, c=0):
        nonlocal seq
        heapq.heappush(q, (t, seq, kind, g, c)); seq += 1
    for g in range(only or G):
        begin[g] = g * r["gap"]
        push(begin[g], "ready", g)
    while q:
        t, _, kind, g, c = heapq.heappop(q)
        if kind == "ready":
            waits[l[g] * 4 // L].append((t, g))
        elif kind == "sent":
            own[g] = t - r["delay"] / 2 + u * r["w"]; back[g] = 0.0; left[g] = 0
            for c in range(C):
                if uc[g][c]:
                    left[g] += 1
                    push(t + half[g], "arrived", g, c)
            continue
        elif kind == "arrived":
            if cpu[c] > t:
                push(cpu[c], "arrived", g, c)
                continue
            T = r["n"] - r["c"] if not (mode == 2 and l[g] % 2 == 0) else 128
            alone, behind, sd, start = req[m, mode, uc[g][c], T, hs]
            x = rnd.gauss(0.0, sd)
            cpu[c] = t + start
            gpu[c] = max(t + alone + x, gpu[c] + behind + x)
            push(gpu[c], "done", g, c)
            continue
        elif kind == "done":
            if cpu[c] > t:
                push(cpu[c], "done", g, c)
                continue
            back[g] = max(back[g], t + half[g])
            left[g] -= 1
            if not left[g]:
                push(max(back[g] + r["delay"] / 2, own[g]), "back", g)
            continue
        elif kind == "back":
            l[g] += 1
            if l[g] == L:
                l[g] = 0; times[g].append(t - begin[g]); begin[g] = t; tok[g] += 1
                if tok[g] == r["tokens"]:
                    continue
            push(t, "ready", g)
            continue
        for k in range(4):
            if waits[k] and region[k] <= t:
                waits[k].sort(); t0, w = waits[k].pop(0)
                region[k] = max(t0, region[k]) + u * (r["aw"] if whole[l[w]] else r["a"])
                if whole[l[w]]:
                    push(region[k] + u * r["ww"], "back", w)
                else:
                    push(region[k] + r["delay"] / 2, "sent", w)
                push(region[k], "free", w)
    v = [x for g in range(only or G) for x in times[g][r["tokens"] // 4:-1]]
    return sum(v) / len(v)


def space(name, parts):
    """the groups start one after the other, (time of a token if one group were alone) / (number of groups) apart, as a scheduler would do it: without this they lock into one of several patterns by chance (seen in the test runs)"""
    req, ch = load(parts)
    lines = [x for x in open(D / f"derived/{name}.txt") if x[0] == "#"]
    for r in runs(name):
        r["gap"] = round((one if next(iter(req.values()))[3] is None else one_cpu)(dict(r, gap=0.0), req, ch, random.Random(0), only=1) / r["groups"], 1)
        lines.append(" ".join(f"{r[k]:g}" if isinstance(r[k], float) else str(r[k]) for k in FIELDS) + "\n")
    open(D / f"derived/{name}.txt", "w").writelines(lines)


def fits(r):
    """does the KV of a card's users fit into 35 GB, with the projections for AFDL and AFD"""
    M = MODEL[r["m"]]
    each = max(sum(i % r["cards"] == c for i in range(r["users"])) for c in range(r["cards"]))
    w = {0: 0, 1: M.long_weights * (M.N - r["k"]) / M.N, 2: M.attn_weights}[KIND[r["mode"]]]
    if r["split"]:
        each, w = r["users"] / r["cards"], w / r["cards"]
    return each * (r["n"] - r["c"]) * M.kv_gpu * (M.N - r["k"]) / M.N + w <= 35e9


def test(exp="x2"):
    """the small list at 32K tokens, to try the program and the model before the real grid: parts and coupled runs of one job"""
    req, ch = load(f"{PARTS[exp]}_test-parts")
    meas = {x["run"]: x for x in json.load(open(D / f"gpu/{TEST[exp]}_test-run.json"))["rows"]}
    for r in runs(f"{exp}-test"):
        if r["id"] in meas:
            a, b = simulate(r, req, ch) / 1e3, meas[r["id"]]["mean_us"] / 1e3
            print(f"{DEF[r['m']]['name']:12s} {MODES[r['mode']]:4s} {r['cards']} cards{' by head' if r['split'] else ''} {r['users']:2d} users {r['groups']} groups: predicted {a:7.3f} measured {b:7.3f} ms  {100 * (a / b - 1):+5.1f} %  changed answers {meas[r['id']]['different_answers']}")


def predict(exp="x2"):
    space(f"{exp}-runs", f"{PARTS[exp]}_parts")
    req, ch = load(f"{PARTS[exp]}_parts")
    out = [dict({k: r[k] for k in ("id", "m", "mode", "users", "groups", "cards", "n", "c", "k", "delay")}, fits=fits(r), predicted_ms=round(simulate(r, req, ch) / 1e3, 3)) for r in runs(f"{exp}-runs")]
    save(f"{exp}_prediction", out)
    save(f"{exp}_best_prediction", table({r["id"]: r["predicted_ms"] for r in out}, "predicted", exp))


def table(val, what, exp="x2"):
    """ms per token of every user with the best number of groups and the better of "share every layer" and "k whole layers", and the ratio of the two ways"""
    R = list(runs(f"{exp}-runs"))
    rows = []
    print(f"{what}: ms per token of each user; in brackets the best number of groups M, +k if whole layers on the wafer are better, h if the heads are divided over the cards; link delay added to the real messages")
    for m in (0, 1):
        for cards in sorted({r["cards"] for r in R}):
            for d in DELAYS:
                for U in sorted({r["users"] for r in R if r["m"] == m and r["cards"] == cards}):
                    b = {}
                    for way in (0, 1, 2):
                        x = [(val[r["id"]], r["groups"], r["k"], fits(r), r["split"]) for r in R if (r["m"], r["cards"], r["delay"], r["users"], KIND[r["mode"]]) == (m, cards, d, U, way) and r["id"] in val]
                        if x:
                            b[way] = min([y for y in x if y[3]] or x)
                    rows.append(dict(model=DEF[m]["name"], cards=cards, delay_us=d, users=U, **{f"{MODES[k]}_{q}": v for k in b for q, v in zip(("ms", "groups", "whole_layers", "fits", "by_head"), (round(b[k][0], 3), *b[k][1:]))}, AFDL_over_KV=round(b[1][0] / b[0][0], 3)))
                    print(f"  {DEF[m]['name']:12s} {cards} card{'s' if cards > 1 else ' '} +{d:3d} us  {U:2d} users:  " + "  ".join(f"{MODES[k]} {b[k][0]:6.2f} (M={b[k][1]}{f' +{b[k][2]}' if b[k][2] else ''}{' h' if b[k][4] else ''}){'' if b[k][3] else ' too big'}" for k in b) + f"   AFDL/KV {b[1][0] / b[0][0]:.2f}")
    return rows


def save(name, rows):
    with open(D / f"derived/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)


def best_choice(pred, meas, exp):
    """for every case: measured time of the best measured choice, and of the choice that the prediction makes"""
    R = list(runs(f"{exp}-runs"))
    for key in sorted({(r["m"], r["cards"], r["delay"], r["users"], KIND[r["mode"]]) for r in R if KIND[r["mode"]] < 2}):
        ids = [r["id"] for r in R if (r["m"], r["cards"], r["delay"], r["users"], KIND[r["mode"]]) == key]
        yield dict(M=key, pred=min(meas[i] for i in ids), meas=meas[min(ids, key=lambda i: pred[i])])


def compare(exp="x2"):
    pred = {int(r["id"]): float(r["predicted_ms"]) for r in csv.DictReader(open(D / f"derived/{exp}_prediction.csv"))}
    R = {r["id"]: r for r in runs(f"{exp}-runs")}
    meas = {x["run"]: x for x in json.load(open(D / f"gpu/{exp}-run-001_run.json"))["rows"]}
    out = []
    for i, x in meas.items():
        r = R[i]
        out.append(dict({k: r[k] for k in ("id", "m", "mode", "users", "groups", "cards", "n", "c", "k", "delay")}, predicted_ms=pred[i], measured_ms=round(x["mean_us"] / 1e3, 3), median_ms=round(x["median_us"] / 1e3, 3), error_percent=round(100 * (pred[i] / (x["mean_us"] / 1e3) - 1), 1), different_answers=x["different_answers"]))
    save(f"{exp}_result", out)
    save(f"{exp}_best", table({i: meas[i]["mean_us"] / 1e3 for i in meas}, "measured", exp))
    same = [(x["M"], x["pred"], x["meas"]) for x in best_choice(pred, {i: meas[i]["mean_us"] / 1e3 for i in meas}, exp)]
    loss = sorted(b / a - 1 for _, a, b in same)
    print(f"choice of M and k for KV and AFDL, {len(same)} cases: the choice of the prediction is at most {100 * loss[-1]:.1f} % slower than the best measured one, median {100 * loss[len(loss) // 2]:.1f} %")
    e = sorted(abs(r["error_percent"]) for r in out)
    print(f"{len(out)} runs, median error {e[len(e) // 2]:.1f} %, 90 % of the runs below {e[int(.9 * len(e))]:.1f} %, largest {e[-1]:.1f} %; runs with changed answers: {sum(r['different_answers'] > 0 for r in out)}")
    for mode in range(5):
        v = sorted((abs(r["error_percent"]), r["id"]) for r in out if r["mode"] == mode)
        print(f"  {MODES[mode]}: median {v[len(v) // 2][0]:.1f} %, largest {v[-1][0]:.1f} % (run {v[-1][1]})")


if __name__ == "__main__":
    {"make": make, "space": space, "test": test, "predict": predict, "compare": compare}[sys.argv[1]](*sys.argv[2:])
