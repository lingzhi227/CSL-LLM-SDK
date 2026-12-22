#!/usr/bin/env python3
"""The whole engine on a CS-3 (or the simulator): load everything, then one conversation per prompt; the tokens go to
tests/gate.py. numpy only (the CS-3's host has no torch, no tokenizer).

    python models/qwen4/tests/run_wafer.py --mode hw --artifact A --packed DIR --table DIR --vocab DIR --prompts
      P.json --out result.json [--new 300] [--drafts 0] [--only NAME ..] [--stall 300] [--paces 45000] [--lag]
      [--late 4 --no-stop]

P.json: {name: prompt ids} (tests/make_prompts.py, on a machine with the tokenizer). DIR of --packed:
tools/pack_wafer.py (L00..L39.npz, M.npz, pools.npz).
result.json: {name: {"prompt": ids, "generated": ids, "cycles": between consecutive tokens, "counters": the driver's,
"tokens_per_second": at the PEs' clock, the first token excluded}}.
--only: these prompts, in this order. --paces: the driver's least gap between two tokens fed (host/wafer.Wafer.PACE),
a comma-separated list: all prompts at the first value, then all at the next (key name@drafts@pace when there are
several paces), so what a value breaks costs none of the results before it; the tokens must not depend on it.
--lag: after every part of a long prompt (host/service.Engine.feed) read layer 39's and M's positions (host/diag.py):
how far the drafting layer is behind while a prompt is read; in result.json as "lag" [(position of layer 39, of M)].
--stall S: when the driver's counters stay the same for S seconds the run stops and writes what every part shows to
stall.json next to --out (host/diag.py: each region's position and the drops along the chain; the n-gram roots' token
counts; the driver's counters), one log line per part as it is read.
--late S: every reply once more (key ..@late) with a host that sleeps S seconds after the reply's first tokens, longer
than the driver's log of 2,048 tokens lasts: the tokens must be the same (host/service.Engine._part). --no-stop: replies
go on behind their stop tokens, up to --new.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from models.qwen4.gen.engine import Engine                          # noqa: E402
from models.qwen4.host.device import Device, log                    # noqa: E402
from models.qwen4.host.service import Engine as Service, Stall      # noqa: E402
from models.qwen4.host.wafer import Wafer                           # noqa: E402

CLOCK = 749e6


def watch_lag(s, dev, e, out):
    """s: host/service.Engine; after every part it feeds, (layer 39's position, M's) goes to out"""
    from models.qwen4.host import diag
    wait = s._wait
    def g(*a, **k):
        c = wait(*a, **k)
        d = diag.regions(dev, e, [39, 40], ring=False)
        out.append((d[0]["position"], d[1]["position"]))
        return c
    s._wait = g


def dump(dev, e, w, path):
    from models.qwen4.host import diag
    out = dict(vocab=w.vocab.counters())
    log(f"driver {out['vocab']}")
    out["table"] = [dev.get("cnt", x, y, 1, 1, 3, np.uint32)[0, 0].tolist() for x, y in e.ngram.root]
    log(f"n-gram roots (tokens in, out, most waiting) {out['table']}")
    ds = []
    for l in range(len(e.at)):
        d = diag.regions(dev, e, [l])[0]
        ds.append(d)
        log(f"region {d}")
    out["regions"] = ds
    out["drops"] = diag.drops(ds)
    log(f"drops {out['drops']}")
    Path(path).write_text(json.dumps(out))

def asleep(seconds):  # a host that is held up once, right after the first tokens of a reply
    nap = [seconds]
    return lambda new: time.sleep(nap.pop()) if nap else None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="hw")
    p.add_argument("--artifact")
    p.add_argument("--dir")
    p.add_argument("--threads", type=int, default=8)
    for k in ("packed", "table", "vocab", "prompts", "out"): p.add_argument("--" + k, required=True)
    p.add_argument("--new", type=int, default=300)
    p.add_argument("--drafts", default="0",
        help="drafts under way at most, a comma-separated list: every prompt runs once per value (the tokens must not depend on it)")
    p.add_argument("--only", nargs="*")
    p.add_argument("--stall", type=float, default=300)
    p.add_argument("--paces", default=str(Wafer.PACE))
    p.add_argument("--lag", action="store_true")
    p.add_argument("--no-stop", action="store_true")
    p.add_argument("--late", type=float, default=0)
    a = p.parse_args()
    prompts = json.loads(Path(a.prompts).read_text())
    e = Engine()
    dev = Device(a.artifact if a.mode == "hw" else Path(a.dir) / "out", a.mode, a.threads)
    res = {}
    try:
        w = Wafer(dev, e)
        w.load(a.packed, a.table, a.vocab)
        w.barrier()
        log("f_init done")
        ds = [int(d) for d in a.drafts.split(",")]
        ps = [int(x) for x in a.paces.split(",")]
        for pace in ps:
            for name, d, late in [(name, d, late) for name in a.only or list(prompts) for d in ds
                    for late in ((0, a.late) if a.late else (0,))]:
                ids = prompts[name]
                key = (name if len(ds) == 1 else f"{name}@{d}") + (f"@{pace}" if len(ps) > 1 else "") + ("@late" if late
                    else "")
                w.PACE = pace
                w.new_conversation()
                s = Service(w, d, a.stall)
                lag = []
                if a.lag: watch_lag(s, dev, e, lag)
                # (a prompt longer than the driver's buffer goes in as several turns)
                tok, tsc, first = s.turn(ids, a.new, *([()] if a.no_stop else []), on_tokens=asleep(late))
                c = w.vocab.counters()
                cyc = (np.diff(tsc) & 0xFFFFFFFF).tolist()
                rate = CLOCK * len(cyc) / max(1, sum(cyc))
                res[key] = dict(prompt=ids, generated=tok, drafts=d, cycles=cyc, counters=c,
                    first_token_s=round(first / CLOCK, 3), tokens_per_second=round(rate, 1))
                log(f"{key}: {len(ids)} prompt tokens, first token after {first / CLOCK:.2f} s, {len(tok)} tokens, {rate:.0f} tokens per second after the first, counters {c}")
                res[key]["pace"] = pace
                if lag:
                    res[key]["lag"] = lag
                    log(f"{key}: the drafting layer behind layer 39 after the parts of the prompt by at most {max(p - q for p, q in lag)} positions (at {lag[-1][0]}: {lag[-1][0] - lag[-1][1]})")
                base = (name if len(ds) == 1 else f"{name}@{ds[0]}") + (f"@{ps[0]}" if len(ps) > 1 else "")
                if key != base:
                    same = tok == res[base]["generated"]
                    res[key]["same_as_first"] = same
                    log(f"{key}: the same tokens as {base}: {same}")
                Path(a.out).write_text(json.dumps(res))
    except Stall as x:
        log(f"STALL: the driver's counters stayed {x.args[0]} for {a.stall:.0f} s")
        dump(dev, e, w, Path(a.out).with_name("stall.json"))
        sys.exit(3)
    finally: dev.stop()
    print("RUN-DONE", flush=True)
