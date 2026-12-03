#!/usr/bin/env python3
"""The CS-3 run's MTP drafts against the reference MTP (docs/integrated-build.md §1.1, gate "Drafts").

Every token the corner issued is one MTP step, in issue order (host/mtp_log.issue_order: each turn's prompt, then
pass after pass the certain token and its drafts). This tool replays those steps on ref/mtp_engine (the wafer's MTP
plan: the 1,664-slot window's physical slots; the checkpoint's mtp.* tensors), fed what the wafer fed: e = the
token's embedding row, g = the vocabulary pass the corner names (§4.2): for a prompt token and a certain token the
main model's normed hidden at the position before it, from the CPU reference (tests/long_oracle.py --save-h-all: h
per position, normed here by host/vocab.Head(order="engine")); for a draft the m of the MTP step that made it (the
head's normalized input with mtp.norm). Each issued draft must equal the reference step's draft; a mismatch is allowed
only where the reference's top two logits are within --margin (the wafer's n is the device's, not the reference's).
The norms (n, m) are the on-wafer head's engine order (ref/lmhead.norm_engine); the draft logits host/vocab.Head's
host order (one f32 GEMV, ~0.1 s; --engine-logits: the engine order, ~14 s a step), computed only for the steps
whose draft is checked (the rest only write their MTP slot: prompt ids, a pass's last step).

Inexact slots (marked, the allowance after them --margin-inexact): a turn's first prompt token after the first turn
(the corner takes the latest region output, after a STOP a drained stale draft's; docs/integrated-build.md, deferred
corner fix) and positions without a saved h (a prefix-cached oracle run); a draft whose window holds one is checked at
the wider margin. Steps older than the window before the first draft are skipped (their slots are rewritten).

    python3 tests/long_oracle.py ... --run RUN.json --save-h-all H.npz       # h of every position
    python3 tools/mtp_draft_check.py --model M --plan WAFER/plan.json --record RUN.json --h H.npz --out OUT.json

RUN.json: a session record (tests/session_hw.py); --part picks the conversation: "main" (its `turns`), "single:NAME"
(`singles[NAME]`), "long" (`long`). A turn has `first_position`, `n_prompt`, `prompt_ids` (else the record's
conversation.inputs) and the per-pass log `mtp_passes` (host/mtp_log.turn_acceptance's "passes" format), or the raw
corner log `entries` with `emitted` (then turn_acceptance gives the passes).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from host import mtp_log as ML  # noqa: E402

T0 = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - T0:7.0f} s] {msg}", flush=True)


def inputs_of(record, part="main"):
    """The conversation's input per position (tests/session_hw.conversation), None if the record has none."""
    if part == "main":
        return [int(t) for t in record.get("conversation", {}).get("inputs", [])] or None
    t = record["long"] if part == "long" else record["singles"][part.split(":", 1)[1]]
    return [int(v) for v in t["fed"] + t["generated"][:-1]] if "fed" in t else None


def turns_of(record, K, part="main"):
    """[(first prompt position, prompt ids, passes)] of the turns of one conversation of the record (--part)."""
    if part == "long":
        turns = [record["long"]]
    elif part.startswith("single:"):
        turns = [record["singles"][part.split(":", 1)[1]]]
    else:
        turns = record["turns"]
    inputs = [int(t) for t in record.get("conversation", {}).get("inputs", [])]
    out = []
    for t in turns:
        p0, n_prompt = int(t["first_position"]), int(t["n_prompt"])
        if "mtp_passes" in t:
            passes = t["mtp_passes"]
        else:
            passes = ML.turn_acceptance(t["entries"], p0, n_prompt, int(t["emitted"]), K)["passes"]
        prompt = t.get("prompt_ids") or inputs[p0:p0 + n_prompt]
        assert len(prompt) == n_prompt, (p0, n_prompt, len(prompt))
        out.append((p0, [int(v) for v in prompt], passes))
    return out


def check(turns, n_at, step, W, k, margin, margin_inexact, log=lambda m: None, inputs=None):
    """The replay (module docstring): turns [(p0, prompt ids, passes)]; n_at(q): the main model's normed hidden at q
    (None: unknown); step(token, g, q, need) -> (draft, m, logits) of one MTP step (writes its slot; need False: only
    the slot, returns None); W: the window's slots (1 << 30: no window); inputs: the conversation's input per position
    (a later turn's first slot is exact when the previous turn's issued tail equals it). A draft passes if it is the
    reference's, or its reference logit is within margin of the top (margin_inexact after an inexact slot). Returns
    (a row per issued draft, the inexact slots, the first position replayed)."""
    first_draft = min((int(ps["first_position"]) for _, _, pss in turns for ps in pss if ps["drafts"]), default=None)
    start = 0 if first_draft is None or W >= 1 << 30 else max(0, first_draft - W - k - 1)
    inexact = set()                                  # positions whose slot was written from an inexact g (or not at all)
    rows = []
    prev_seq = []
    for ti, (p0, prompt, passes) in enumerate(turns):
        prev = None                                  # (draft, m, margin) of the previous step in this pass
        seq = ML.issue_order(prompt, p0, passes)
        for k_, (tok, q, kind) in enumerate(seq):
            if q < start:
                continue
            if kind == "prompt":
                if k_ == 0:                          # the corner's latest region output (§4.2): the first turn its own,
                    if ti == 0:                      # else the previous turn's last issued token's (after a STOP a
                        g = n_at(q)                  # drained stale draft's): exact when that turn's issued tail after
                    else:                            # its last verified position equals the conversation's inputs
                        tq = [(t_, q_) for t_, q_, _ in prev_seq if q_ >= q - 1]
                        if inputs is not None and tq and all(q_ < len(inputs) and inputs[q_] == t_ for t_, q_ in tq):
                            g = n_at(tq[-1][1])
                        else:
                            g = n_at(q - 1)
                            inexact.add(q)
                else:
                    g = n_at(q - 1)
            elif kind == "certain":
                g = n_at(q - 1)
            elif prev is None:                       # a draft after an unknown step: not checked, its slot unknown
                rows.append(dict(turn=ti, position=q, wafer=tok, reference=None, deficit=None, rank=None, gap=None,
                                 inexact_window=True, ok=True, checked=False))
                g = None
            else:                                    # a draft: the m of the step that made it
                d_ref, g, lg = prev
                near = [p for p in inexact if q - W < p <= q]
                deficit = float(lg[d_ref] - lg[tok])            # the wafer's draft below the reference's top
                ok = tok == d_ref or deficit <= (margin_inexact if near else margin)
                top2 = np.partition(lg, -2)[-2:]
                rows.append(dict(turn=ti, position=q, wafer=tok, reference=d_ref, deficit=round(deficit, 4),
                                 rank=int((lg > lg[tok]).sum()), gap=round(float(top2[1] - top2[0]), 4),
                                 inexact_window=bool(near), ok=bool(ok), checked=True))
            if g is None:                            # no reference h: the slot is unknown
                inexact.add(q)
                prev = None
                continue
            prev = step(tok, g, q, k_ + 1 < len(seq) and seq[k_ + 1][2] == "draft")   # its draft is checked
        log(f"turn {ti}: {sum(1 for r in rows if r['turn'] == ti)} drafts checked")
        prev_seq = seq
    return rows, inexact, start


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, required=True, help="the checkpoint (lm_head, embedding, model.norm, mtp.*)")
    ap.add_argument("--plan", type=Path, help="the wafer's plan.json (wafer.mtp.build: the MTP plan's directory)")
    ap.add_argument("--mtp-plan", type=Path, help="the MTP region's plan.json itself (instead of --plan)")
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--part", default="main", help='the conversation: "main", "single:NAME" or "long"')
    ap.add_argument("--h", type=Path, required=True, help="tests/long_oracle.py --save-h-all npz (h<position>)")
    ap.add_argument("--k", type=int, default=3, help="drafts per pass")
    ap.add_argument("--margin", type=float, default=0.5, help="a mismatch is allowed where top-1 - top-2 <= this")
    ap.add_argument("--margin-inexact", type=float, default=2.0, help="the same for drafts after an inexact slot")
    ap.add_argument("--engine-logits", action="store_true", help="the draft logits in the engine order (slow)")
    ap.add_argument("--noise", type=float, default=0.0, help="also replay with each n element 1 bf16 ulp off with this "
                    "probability: how often the reference's own drafts change (its sensitivity to the wafer's n)")
    ap.add_argument("--noise-seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from gen.mtp import plan_from_json
    from host.checkpoint import Checkpoint
    from host.config import ModelConfig
    from host.numerics import f32_to_bf16
    from host.vocab import Embedding, Head
    from gen import lmhead as lmh
    from ref.lmhead import head_inputs, norm_engine
    from ref.mtp_engine import MtpEngine, tensors_from_checkpoint
    assert a.plan or a.mtp_plan, "--plan or --mtp-plan"
    mp_path = a.mtp_plan or ROOT / json.loads(a.plan.read_text())["wafer"]["mtp"]["build"] / "plan.json"
    mplan = plan_from_json(json.loads(Path(mp_path).read_text()))
    W = mplan.pools[0].capacity if mplan.pools[0].window else 1 << 30      # the window's slots (positions it holds)
    cfg, ckpt = ModelConfig.load(a.model), Checkpoint(a.model)
    head, emb = Head(ckpt, cfg, resident=True, order="engine" if a.engine_logits else "host"), Embedding(ckpt)
    hplan = lmh.plan(lmh.Geometry(**lmh.PROD))      # the on-wafer head's geometry: its norm order
    mt = tensors_from_checkpoint(ckpt)
    eng = MtpEngine(mplan, mt)
    kv = eng.new_cache()
    H = np.load(a.h)
    record = json.loads(a.record.read_text())
    turns = turns_of(record, a.k, a.part)
    log(f"{len(turns)} turns, MTP {mplan.tag} (window {W if W < 1 << 30 else 'off'}), {len(H.files)} saved h")

    nb_cache = {}

    def n_at(q):
        """The main model's normed hidden at q (bf16 bits), None without a saved h."""
        if q not in nb_cache:
            nb_cache[q] = None
            if f"h{q}" in H.files:                   # model.norm in the head's engine order (ref/lmhead.norm_engine)
                nb_cache[q] = normed(H[f"h{q}"], head.norm_bits)
        return nb_cache[q]

    def normed(h_bits, w_bits):
        h, w1 = head_inputs(hplan.g, np.asarray(h_bits, np.uint16), w_bits)
        return f32_to_bf16(norm_engine(hplan, h, w1)[0][0][:hplan.g.D])

    def step(tok, g, q, need):
        y = np.asarray(eng.step(emb.row(tok), g, q & 0xFFFF, kv)["y_bits"], np.uint16)
        if not need:                                 # only its slot (a prompt id, a pass's last step)
            return None
        m = normed(y, mt["norm"])                    # the next step's g, as the head hands it on
        lg = np.asarray(head.logits(y, norm_bits=mt["norm"]), np.float32).reshape(-1)
        return int(np.argmax(lg)), m, lg

    rows, inexact, start = check(turns, n_at, step, W, a.k, a.margin, a.margin_inexact, log, inputs_of(record, a.part))
    noise = None
    if a.noise:                                      # the reference's own sensitivity: n with 1-ulp changes
        rng = np.random.default_rng(a.noise_seed)
        kv = eng.new_cache()
        nb_cache.clear()

        def n_noisy(q):
            v = n_at(q)
            if v is None:
                return None
            flip = rng.random(v.size) < a.noise
            return (v.astype(np.int32) + flip * rng.choice([-1, 1], v.size)).astype(np.uint16)
        rows2, _, _ = check(turns, n_noisy, step, W, a.k, a.margin, a.margin_inexact, log, inputs_of(record, a.part))
        flips = [dict(position=r1["position"], ref=r1["reference"], noisy=r2["reference"], deficit=r2["deficit"]
                      if r2["wafer"] == r1["reference"] else None) for r1, r2 in zip(rows, rows2)
                 if r1["checked"] and r2["checked"] and r1["reference"] != r2["reference"]]
        noise = dict(fraction=a.noise, seed=a.noise_seed, drafts=len(rows2), reference_flips=len(flips), flips=flips)
        log(f"noise {a.noise}: the reference's draft changes at {len(flips)} of {len(rows2)}")
    bad = [r for r in rows if not r["ok"]]
    out = dict(record=str(a.record), part=a.part, h=str(a.h), mtp_plan=str(mp_path), margin=a.margin, margin_inexact=a.margin_inexact,
               window=W if W < 1 << 30 else None, start=start, drafts=len(rows),
               equal=sum(1 for r in rows if r["wafer"] == r["reference"]),
               near_tie=sum(1 for r in rows if r["checked"] and r["wafer"] != r["reference"] and r["ok"]),
               unchecked=sum(1 for r in rows if not r["checked"]),
               failed=len(bad), inexact_slots=sorted(inexact), noise=noise, rows=rows, passed=not bad)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    log(f"drafts {len(rows)}: {out['equal']} equal, {out['near_tie']} near-tie mismatches, {len(bad)} failed -> {a.out}")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
