#!/usr/bin/env python3
"""The same conversations again and again on a CS-3: every reply must have the same tokens. A fault that comes once in
many thousand tokens does not show in tests/run_wafer.py, which gives every reply a few times.

    python models/qwen4/tests/soak.py --mode hw --artifact A --packed DIR --table DIR --vocab DIR --prompts P.json
      --out soak.json [--rounds 100] [--new 1000] [--only NAME ..] [--ways plain quiet after both] [--traces 6]

A round is every prompt once in every way, in a random order, with 7 drafts:
  plain   the host looks at the driver's counters all the time, as in the service
  quiet   the host sleeps while the reply is made (no traffic from the host on the wafer)
  after   right after a conversation that ran into numbers that are not finite: the prompt --bad with its stop tokens
          ignored (behind an end of text the model's numbers leave the engine's formats, the driver ends the turn)
  both    after and quiet
Replies go on behind their stop tokens, up to --new or until no logit is a number. What is right: the prompt without
drafts, once at the start.

A reply that differs is traced, --traces of them: the state of all Gated DeltaNet layers at the last position it fed is
read, the same tokens are read again in a new conversation without drafts, and the states are compared. All layers in
front of the fault have the same bits; the first one that differs got a wrong stream from the layer before it or made a
wrong state itself. The control: a right reply, traced at the start, must have the same bits in all layers.
soak.json: counts per way and prompt, how the conversations before a reply ended (after, both), every wrong reply (its
tokens, where it differs, its trace).
"""
import argparse, json, random, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen.engine import Engine, kind                    # noqa: E402
from models.qwen4.host import diag                                  # noqa: E402
from models.qwen4.host.device import Device, log                    # noqa: E402
from models.qwen4.host.service import Engine as Service, Stall      # noqa: E402
from models.qwen4.host.wafer import Wafer                           # noqa: E402

DELTA = [l for l in range(40) if kind(l) in "gn"]                   # the layers with a state in the cells


def states(w, position):
    """{layer: u32 [N][N][32]}, the version of `position`"""
    out = {}
    for l in DELTA:
        r = w.regions[l]
        N, V = r.plan.N, r.plan.V
        out[l] = r.get_cells("s", 32 * V, np.uint32).reshape(N, N, V, 32)[:, :, position % V].copy()
    return out


def trace(w, e, s, prompt, tokens, keep=None):
    """the layers whose state differs from that of the same tokens read without drafts"""
    fed = list(prompt) + list(tokens[:-1])
    a = states(w, len(fed) - 1)
    count = {d["layer"]: d["counters"] for d in diag.regions(w.dev, e, ring=False) if any(d["counters"])}
    w.new_conversation()
    s.feed(fed)
    b = states(w, len(fed) - 1)
    out = []
    for l in DELTA:
        d = a[l] != b[l]
        if d.any():
            x, y = a[l].view(np.float32), b[l].view(np.float32)
            out.append(dict(layer=l, words=int(d.sum()), cells=int(d.any(2).sum()), rows=int(d.any((1, 2)).sum()),
                columns=int(d.any((0, 2)).sum()), largest=float(np.nanmax(np.abs(x - y))), state=float(np.nanmax(np.abs(y))),
                not_finite=int((~np.isfinite(x)).sum())))
    if out and keep: np.savez_compressed(keep, a=a[out[0]["layer"]], b=b[out[0]["layer"]], layer=out[0]["layer"])
    return dict(position=len(fed) - 1, differ=out, counters=count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="hw")
    p.add_argument("--artifact")
    p.add_argument("--dir")
    for k in ("packed", "table", "vocab", "prompts", "out"): p.add_argument("--" + k, required=True)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--new", type=int, default=1000)
    p.add_argument("--only", nargs="*")
    p.add_argument("--ways", nargs="*", default=["plain", "quiet", "after", "both"])
    p.add_argument("--bad", default="chat_lisbon")
    p.add_argument("--traces", type=int, default=6)
    p.add_argument("--pace", type=int, default=Wafer.PACE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stall", type=float, default=300)
    a = p.parse_args()
    prompts = json.loads(Path(a.prompts).read_text())
    names = a.only or list(prompts)
    e = Engine()
    dev = Device(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.mode)
    res = dict(replies=Counter(), tokens=Counter(), wrong=Counter(), bad=Counter(), faults=[])
    try:
        w = Wafer(dev, e)
        w.load(a.packed, a.table, a.vocab)
        w.barrier()
        w.PACE = a.pace
        s, s0 = Service(w, 7, a.stall), Service(w, 0, a.stall)

        def reply(name, how, engine=s):
            if how in ("after", "both"):
                w.new_conversation()
                s.turn(prompts[a.bad], 3000, ())
                res["bad"]["finite" if s.finite else "not finite"] += 1
            w.new_conversation()
            nap = [a.new / 1000] if how in ("quiet", "both") else []
            return engine.turn(prompts[name], a.new, (), on_tokens=lambda new: time.sleep(nap.pop()) if nap else None)[0]

        right = {n: reply(n, "plain", s0) for n in names}
        log(f"right: {({n: len(t) for n, t in right.items()})} tokens")
        t = reply(names[0], "plain")
        log(f"control: {names[0]}, the same tokens {t == right[names[0]]}, trace {trace(w, e, s0, prompts[names[0]], t)}")
        rng, t0 = random.Random(a.seed), time.monotonic()
        for r in range(a.rounds):
            todo = [(n, how) for n in names for how in a.ways]
            rng.shuffle(todo)
            for n, how in todo:
                t = reply(n, how)
                key = f"{how} {n}"
                res["replies"][key] += 1
                res["tokens"][key] += len(t)
                if t != right[n]:
                    at = next((i for i, (x, y) in enumerate(zip(t, right[n])) if x != y), min(len(t), len(right[n])))
                    f = dict(way=how, prompt=n, round=r, step=at, position=len(prompts[n]) + at - 1, tokens=t,
                        right=right[n][at:at + 1], got=t[at:at + 1])
                    res["wrong"][key] += 1
                    if len(res["faults"]) < a.traces:
                        f["trace"] = trace(w, e, s0, prompts[n], t, Path(a.out).with_name(f"fault{len(res['faults'])}.npz"))
                    res["faults"].append(f)
                    log(f"WRONG {key}, round {r}: step {at} (position {f['position']}) {f['got']} instead of {f['right']}, {len(t)} tokens; trace {f.get('trace')}")
                    Path(a.out).write_text(json.dumps(res))
            if r % 10 == 9 or r == a.rounds - 1:
                by = {how: (sum(v for k, v in res["wrong"].items() if k.startswith(how + " ")),
                    sum(v for k, v in res["replies"].items() if k.startswith(how + " "))) for how in a.ways}
                log(f"round {r + 1}: wrong, of replies {by}, {sum(res['tokens'].values())} tokens in {time.monotonic() - t0:.0f} s")
                Path(a.out).write_text(json.dumps(res))
    except Stall as x:
        log(f"STALL: the driver's counters stayed {x.args[0]} for {a.stall:.0f} s")
        from models.qwen4.tests.run_wafer import dump
        dump(dev, e, w, Path(a.out).with_name("stall.json"))
        sys.exit(3)
    finally: dev.stop()
    if res["bad"]:
        print(f"{a.bad} came before a reply; how it ended: {dict(res['bad'])}")
    n = sum(res["wrong"].values())
    print(f"{'ALL THE SAME' if not n else 'WRONG'}: {n} wrong replies of {sum(res['replies'].values())}, {sum(res['tokens'].values())} tokens\nRUN-DONE",
        flush=True)
