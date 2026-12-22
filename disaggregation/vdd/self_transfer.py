"""First experiment on a CS-3 (V1): does a decoder that loads its state continue exactly like one that read the prompt itself?

    cd disaggregation && python3 -m vdd.self_transfer --dir ../hw/gptoss20b --artifact ART --model WEIGHTS --prompt prompts/long_8000.json --new 200 --out v1.json

ART: the compiled models/gptoss20b program (framework/tools/compile.py); WEIGHTS: the openai/gpt-oss-20b checkpoint; prompt files from tools/make_prompts.py.

On the running GPT-OSS engine, for one prompt:
  1. the wafer reads prompt[:-1] itself; the cache is read back and saved as a State
  2. it answers from its own cache: tokens A
  3. new conversation; the State goes through the same files a GPU's would; load(); it answers again: tokens B
A must equal B in every token: both caches hold the same bits, so a difference is a bug in the load path and not a numerical one.
Uses the released program as it is (models/gptoss20b/program.json); no kernel changes.  Writes times per stage."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from .clock import Log
from .gptoss import load, read_state
from .state import State


def say(m):
    print(time.strftime("[%H:%M:%S] "), m, file=sys.stderr, flush=True)


def self_transfer(engine, wafer, prompt, new, stops=(), log=None, work=None, recorded=None) -> dict:
    """engine: models/gptoss20b host/device.Engine with its weights loaded.  recorded: tokens of an earlier run of the same program."""
    log = log if log is not None else Log()
    head, last = list(prompt[:-1]), [prompt[-1]]
    engine.new_conversation()
    with log.stage("wafer_prefill", "prompt"):
        cycles = engine.feed(head)
    say(f"{len(head)} tokens read by the wafer")
    st = read_state(engine, wafer, head, log=log)
    say(f"cache read back, {st.nbytes / 1e6:.0f} MB of state")
    a, *_ = engine.turn(last, new, stops)
    say(f"answered from its own cache: {len(a)} tokens")
    engine.new_conversation()
    with tempfile.TemporaryDirectory(dir=work, ignore_cleanup_errors=True) as d:     # on NFS a file that is still mapped cannot be deleted
        with log.stage("disk", "save", st.nbytes):
            st.save(Path(d) / "state")
        with log.stage("disk", "load", st.nbytes):
            got = State.load(Path(d) / "state")
        info = load(engine, wafer, got, tokens=prompt, log=log)
        say(f"loaded: {info['copies']} copies, {info['bytes'] / 1e6:.0f} MB")
        again = read_state(engine, wafer, head, log=Log())                     # stronger than tokens: every loaded bit, before anything uses it
        same = all((again.arrays[k] == st.arrays[k]).all() for k in st.arrays)
        with log.stage("first_turn", "after load"):
            b, *_ = engine.turn(last, new, stops)
        say(f"answered from the loaded cache: equal {a == b}, loaded bits equal {bool(same)}")
        del got
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
    sec = lambda s: round(sum(log.durations(s).values()), 3)
    return dict(prompt_tokens=len(prompt), generated=len(a), equal=a == b and bool(same), loaded_bits_equal=bool(same), first_difference=diff, tokens_own_prefill=a, tokens_after_load=b,
                equal_to_record=None if recorded is None else a[:len(recorded)] == list(recorded)[:len(a)],
                state_bytes=st.nbytes, copied_bytes=info["bytes"], copies=info["copies"], prefill_cycles=cycles,
                seconds=dict(wafer_prefill_host_clock=sec("wafer_prefill"), read_back=sec("wafer_read"), convert=sec("convert"), wafer_load=sec("wafer_load")),
                events=log.events)


def open_engine(a):
    """(device, engine with its weights loaded, plan, stop tokens) for a.dir, a.artifact, a.model."""
    from .gptoss import sdk
    sdk()
    from models.gptoss20b.config import GPTOSS20B
    from models.gptoss20b.gen.wafer import plan_from_json
    from models.gptoss20b.host.device import Device, Engine
    from models.gptoss20b.ref.checkpoint import Checkpoint
    from models.gptoss20b.tests.make_inputs import load_blocks
    wafer = plan_from_json(json.loads((Path(a.dir) / "plan.json").read_text()))
    ck, args = Checkpoint(a.model), wafer.args
    first = [sum(b.count("m") for b in args["blocks"][:k]) for k in range(4)]
    dev = Device(a.artifact, "hw")
    try:
        e = Engine(dev, wafer, lambda k: load_blocks(ck, args["blocks"][k], first[k], args["W"], args["H"]))
        e.load()
    except BaseException:
        dev.stop()
        raise
    return dev, e, wafer, GPTOSS20B.eos


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--dir", "--artifact", "--model"):
        p.add_argument(a, required=True)
    p.add_argument("--prompt", nargs="+", required=True, help="json files with a list 'prompt' of token ids (tools/make_prompts.py; models/gptoss20b/tests/make_long.py writes others)")
    p.add_argument("--new", type=int, default=200)
    p.add_argument("--out", default="self-transfer.json")
    p.add_argument("--work", help="directory for the state on its way (default: the system's)")
    a = p.parse_args()
    dev, e, wafer, eos = open_engine(a)
    res, t0 = [], time.time()
    try:
        for f in a.prompt:
            t = json.loads(Path(f).read_text())
            say(f"--- {f}: {len(t['prompt'])} prompt tokens")
            r = self_transfer(e, wafer, t["prompt"], a.new, eos, work=a.work, recorded=t.get("generated"))
            res.append(dict(prompt_file=Path(f).name, **r))
            Path(a.out).write_text(json.dumps(dict(started=t0, results=res), indent=1))
            print(json.dumps({k: v for k, v in res[-1].items() if not k.startswith("tokens_") and k != "events"}), flush=True)
    finally:
        dev.stop()
    return 0 if all(r["equal"] for r in res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
