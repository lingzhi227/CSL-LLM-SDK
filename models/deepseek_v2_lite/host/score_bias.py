"""The heads' biases for the softmax (csl/softmax.csl): measured on the wafer, kept in data/score_bias.json.

A page's sums carry 2^k', k' = k + bias of the head, cut to 0 .. KTOP (k: the page's largest score, log2). For a head whose largest score over all pages lies between lo and hi in all
steps, everything that counts is inside f32 if BITS <= lo + bias and hi + bias <= KTOP. The bias drops out of the results; it only chooses the window.
"""
import json

import numpy as np

from models.deepseek_v2_lite.gen.pool import KB, KTOP

BITS = 18                                              # pages so much below the step's largest one keep their order; weights under 4e-6 may be too large, but not larger than that


def choose(lo, hi):
    """Biases [27][16] and the room that is left per head: a quarter below, three quarters above: longer texts have larger scores, not smaller ones."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    room = KTOP - BITS - (hi - lo)
    return np.floor(BITS + room / 4 - lo), room


def early(e, prompts, n=64):
    """The heads' scores at each of the first n positions of each prompt: {name: [n, 27, 2, 16]} (Engine.seen, bias included)."""
    out = {}
    for name, ids in prompts:
        e.new_conversation()
        e.seen(clear=True)
        rec = []
        for t in range(min(n, len(ids))):
            e.feed(ids[t:t + 1])
            rec.append(e.seen(clear=True))
        out[name] = np.stack(rec)
    return out


def calibrate(e, prompts, log, rounds=4):
    """e: an Engine with its weights. prompts: [(name, ids)], read one after the other. Returns dict(bias, lo, hi): [27][16] each, lo and hi in log2 units of the scores.
    Position 0 is left out: there is one page only, the bias does not matter."""
    nl = sum(r.plan.NL for r in e.regions)
    bias = np.full((nl, 16), float(KB))
    lo, hi = np.full((nl, 16), np.inf), np.full((nl, 16), -np.inf)
    for n in range(rounds):
        e.put_bias(bias)
        at_top = np.zeros((nl, 16), bool)
        for name, ids in prompts:
            e.new_conversation()
            e.feed(ids[:1])
            e.seen(clear=True)
            o0 = e.overflows()
            e.feed(ids[1:])
            s = e.seen(clear=True)
            top = s[:, 1] >= KTOP - 1.5                # a page that reached KTOP has sums of at least 2^(KTOP - 1/2) (this counts a few steps too many, harmless)
            at_top |= top | ~np.isfinite(s).all(1)
            lo = np.fmin(lo, s[:, 0] - bias)           # (a head whose bias was lowered may show too high a least value: the first round has the right one)
            hi = np.fmax(hi, np.where(top, -np.inf, s[:, 1] - bias))
            log(f"calibration round {n + 1}, {name}: {len(ids)} tokens, {int(top.sum())} heads at the top, steps over the limit {e.overflows() - o0}, "
                f"largest score {np.nanmax(s[:, 1] - bias):.1f}, least largest one {np.nanmin(s[:, 0] - bias):.1f} (log2)")
        if not at_top.any():
            break
        bias = np.where(at_top, bias - 45, bias)
    best, room = choose(lo, hi)
    log(f"calibration: range of a head at most {float((hi - lo).max()):.1f}, least room left over both sides {float(room.min()):.1f} (log2); heads still at the top: {int(at_top.sum())}")
    return dict(bias=best.astype(int).tolist(), lo=np.round(lo, 1).tolist(), hi=np.round(hi, 1).tolist(), unresolved=int(at_top.sum()), room=float(room.min()), ktop=KTOP, kb=KB,
                texts=[[n, len(i)] for n, i in prompts])


def save(path, c):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in c.items()) + "\n}\n")
