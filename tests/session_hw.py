#!/usr/bin/env python3
"""The session API on CS-3 (host/session.WaferSession): one program load, the turns of a chat workload
(tools/make_chat_turns.py) as one conversation, an idle hold after one turn (heartbeats), a stop_turn in
one turn, then new_conversation (on rc1: allow_reload, a fresh load) and the first turns again, whose tokens
must equal the first conversation's. Turn 1 (sunny_morning) is also compared with a fresh-load closed-loop
run (--fresh). The conversation is written for the oracle (tests/long_oracle.py --run: `conversation` =
inputs per position and the judged [position, token] of every generated token).

    python3 tests/session_hw.py --model M --plan P --workload host/workloads/chat_turns.json \\
        --idle-after 2 --idle-s 1800 --stop 4:32 --replay 3 \\
        --fresh evidence/hwafer4l-rc2-sunny-hw-001/result-hwafer4l-rc2-sunny.json \\
        --out tests/result-session-hw.json --mode hw --artifact A
    # --single W (repeatable): after the replay, each single-prompt workload W (prompt_ids, max_new_tokens) as its own
    # new conversation; its record keeps the turn and its conversation, also written as OUT-<name>-conv.json
    # (tests/long_oracle.py --run)
    # --long host/workloads/long_mlp_py.json: then a new conversation of that prompt run to the KV limit
    # (finish "context"), a turn that must raise ContextFull, a new conversation and a short turn again; the long
    # conversation is also written as OUT-long-conv.json (tests/long_oracle.py --run) and its record has
    # by_position (cycles per 1,024 positions, prompt and reply alike)
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_turn(s, k, turn, stop_after=None, cycles=False, eos_ids=None):
    """Turn k: its generated tokens and record (the stop, if any, after stop_after tokens; cycles: every
    generated token's pass-to-pass cycles, tok.cycles)."""
    gen, cyc, t0 = [], [], time.monotonic()
    fed0 = s.pending_token
    for tok in s.turn(turn["ids"], turn["max_new"], eos_ids=eos_ids):
        if tok.id is None:
            continue
        gen.append(tok.id)
        cyc.append(tok.cycles)
        if stop_after is not None and len(gen) == stop_after:
            s.stop_turn()
    lt = dict(s.last_turn)
    rec = dict(turn=k, user=turn["user"], fed=([fed0] if fed0 is not None else []) + list(turn["ids"]),
               generated=gen, wall_s=round(time.monotonic() - t0, 3), **lt)     # lt: first_position, ...
    if cycles:
        rec["token_cycles"] = cyc
    dec = lt["decode_cycles"] / 749e6
    log(f"turn {k}: {len(rec['fed'])} fed, {len(gen)} generated, finish {lt['finish']}, position {s.position}; "
        f"decode {(len(gen) - 1) / dec if dec else 0:.0f} tok/s, prefill {lt['prefill_cycles'] / 749e6 * 1e3:.1f} ms")
    return rec


def conversation(turns):
    """Inputs per position and the judged [position, token] of every generated token."""
    inputs, judged = [], []
    for r in turns:
        start = len(inputs)
        assert start == r["first_position"], (start, r["first_position"])
        inputs += r["fed"] + r["generated"][:-1]
        judged += [[start + len(r["fed"]) - 1 + i, t] for i, t in enumerate(r["generated"])]
    return dict(inputs=inputs, judged=judged)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--workload", type=Path, default=ROOT / "host/workloads/chat_turns.json")
    p.add_argument("--idle-after", type=int, default=2, help="hold idle after this turn (1-based; 0: never)")
    p.add_argument("--idle-s", type=float, default=1800)
    p.add_argument("--heartbeat-s", type=float, default=60)
    p.add_argument("--stop", default="4:32", help="T:N: stop_turn in turn T after N tokens ('' for none)")
    p.add_argument("--replay", type=int, default=3, help="after new_conversation, the first K turns again")
    p.add_argument("--fresh", type=Path, help="a fresh-load closed-loop result of turn 1's prompt (generate)")
    p.add_argument("--single", type=Path, action="append", default=[],
                   help="a single-prompt workload (prompt_ids, max_new_tokens) run as its own new conversation after "
                        "the replay (repeatable)")
    p.add_argument("--long", type=Path, help="a workload run as a new conversation to the KV limit (prompt_ids)")
    p.add_argument("--long-ignore-eos", action="store_true",
                   help="the long turn runs past the model's EOS (no EOS ids), so it reaches the KV limit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--mode", default="hw")
    a = p.parse_args()

    from host.session import WaferSession
    work = json.loads(a.workload.read_text())
    stop_t, stop_n = (int(v) for v in a.stop.split(":")) if a.stop else (None, None)
    out, ok = dict(workload=work["name"], checks={}), True
    t0 = time.monotonic()
    s = WaferSession.open(a.plan, a.artifact, a.model, log=log)
    out["load_s"] = round(time.monotonic() - t0, 1)
    out["info"] = s.info
    try:
        turns = []
        for k, turn in enumerate(work["turns"], 1):
            turns.append(run_turn(s, k, turn, stop_n if k == stop_t else None))
            if k == a.idle_after and a.idle_s > 0:
                log(f"idle hold for {a.idle_s:.0f} s")
                end = time.monotonic() + a.idle_s
                while time.monotonic() < end:
                    time.sleep(min(a.heartbeat_s, max(0.0, end - time.monotonic())))
                    s.heartbeat()
        out["turns"], out["conversation"] = turns, conversation(turns)
        if stop_t:
            st = turns[stop_t - 1]
            out["checks"]["stop"] = st["finish"] == "stopped" and stop_n <= len(st["generated"]) <= stop_n + 3
        out["checks"]["positions"] = s.position == len(out["conversation"]["inputs"])
        if a.fresh:
            fresh = json.loads(a.fresh.read_text())["generated_ids"]
            out["checks"]["turn1_equals_fresh_load"] = turns[0]["generated"] == fresh
        if a.replay:
            t = time.monotonic()
            s.new_conversation(allow_reload=s.info["reset"] == "reload")
            out["new_conversation_s"] = round(time.monotonic() - t, 1)
            assert s.position == 0 and s.pending_token is None
            again = [run_turn(s, k, turn) for k, turn in enumerate(work["turns"][:a.replay], 1)]
            out["replay"] = again
            out["checks"]["replay_equals_first"] = all(
                x["generated"] == y["generated"] for x, y in zip(again, turns) if x["turn"] != stop_t)
        if a.single:                       # single-prompt workloads, one new conversation each
            out["singles"] = {}
            for wp in a.single:
                sw = json.loads(wp.read_text())
                s.new_conversation(allow_reload=s.info["reset"] == "reload")
                rec = run_turn(s, sw["name"], dict(user=sw["name"], ids=sw["prompt_ids"], max_new=sw["max_new_tokens"]))
                conv = conversation([rec])
                out["singles"][sw["name"]] = dict(rec, conversation=conv)
                a.out.with_name(f"{a.out.stem}-{sw['name']}-conv.json").write_text(
                    json.dumps(dict(workload=sw["name"], conversation=conv)) + "\n")
        if a.long:                         # a conversation to the KV limit, then ContextFull, then a new one
            from host.session import ContextFull
            lw = json.loads(a.long.read_text())
            s.new_conversation(allow_reload=s.info["reset"] == "reload")
            rec = run_turn(s, "long", dict(user=lw["name"], ids=lw["prompt_ids"], max_new=s.capacity), cycles=True,
                           eos_ids=() if a.long_ignore_eos else None)
            out["long"] = rec
            out["checks"]["long_to_the_limit"] = rec["finish"] == "context" and s.position == s.capacity
            # the long conversation for the oracle (tests/long_oracle.py --run), and its prompt rate
            a.out.with_name(a.out.stem + "-long-conv.json").write_text(
                json.dumps(dict(workload=lw["name"], conversation=conversation([rec]))) + "\n")
            pre_s = rec["prefill_cycles"] / 749e6
            log(f"long prompt: {len(rec['fed'])} positions in {pre_s:.1f} s on the wafer "
                f"({len(rec['fed']) / pre_s if pre_s else 0:.0f} positions/s)")
            try:
                run_turn(s, "after", dict(user="one more", ids=[198], max_new=8))
                out["checks"]["context_full_raised"] = False
            except ContextFull as e:
                log(f"ContextFull as expected: {e}")
                out["checks"]["context_full_raised"] = True
            s.new_conversation(allow_reload=s.info["reset"] == "reload")
            again = run_turn(s, 1, work["turns"][0])
            out["checks"]["new_conversation_after_full"] = again["generated"] == turns[0]["generated"]
        out["status"] = s.status()
    finally:
        s.close()
    ok = all(out["checks"].values())
    out["passed"] = ok
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    log(f"checks: {out['checks']} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
