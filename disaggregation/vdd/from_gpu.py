"""V2: states that a GPU computed, moved here by `vdd relay` or Globus, continue on the wafer.

    cd disaggregation && python3 -m vdd.from_gpu --dir ../hw/gptoss20b --artifact ART --model WEIGHTS --pair prompts/long_8000.json=states/g6/long_8000 ... --new 200 --out v2.json

Per pair: check and map the state, convert, copy into the wafer, feed the last prompt token, generate.  The tokens are compared with the record of the wafer's own run (the prompt
file's `generated`) and with the GPU's own continuation (STATE.json next to the state, if it is there).  They need not be equal: the GPU's keys and values are BF16 results.  Where they
part, gpu/gate_gpu.py judges both tokens against the f32 reference."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .clock import Log
from .gptoss import load
from .self_transfer import open_engine, say, self_transfer
from .state import State


def part(a, b):
    return None if b is None else next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def run_one(engine, wafer, prompt, path, new, stops) -> dict:
    log, last = Log(), [int(prompt[-1])]
    engine.new_conversation()
    with log.stage("open_state", "state"):                          # reads and hashes the files
        st = State.load(path)
    info = load(engine, wafer, st, tokens=prompt, log=log)
    with log.stage("decode", "answer"):
        toks, tsc, first = engine.turn(last, new, stops)
    sec = lambda s: round(sum(log.durations(s).values()), 3)
    return dict(prompt_tokens=len(prompt), numerics=st.header.numerics, state_bytes=st.nbytes, copied_bytes=info["bytes"], copies=info["copies"],
                values_not_exact_in_f16=info["inexact"], largest_value=info["largest"], generated=toks,
                wafer_decode_cycles=[int(x) for x in ((tsc[1:] - tsc[:-1]) & 0xFFFFFFFF)] if tsc is not None else None, first_token_cycles=int(first),
                seconds=dict(open_state=sec("open_state"), convert=sec("convert"), wafer_load=sec("wafer_load"), decode_host_clock=sec("decode")), events=log.events)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--dir", "--artifact", "--model"):
        p.add_argument(a, required=True)
    p.add_argument("--self", nargs="*", default=[], help="prompt files for the self transfer (V1), run first on the same load")
    p.add_argument("--pair", nargs="*", default=[], help="PROMPT.json=STATE_DIR")
    p.add_argument("--new", type=int, default=200)
    p.add_argument("--out", default="from-gpu.json")
    a = p.parse_args()
    dev, engine, wafer, eos = open_engine(a)
    res, own, t0 = [], [], time.time()
    write = lambda: Path(a.out).write_text(json.dumps(dict(started=t0, self_transfer=own, results=res), indent=1))
    try:
        for f in a.self:
            t = json.loads(Path(f).read_text())
            say(f"--- self transfer, {f}: {len(t['prompt'])} prompt tokens")
            own.append(dict(prompt_file=Path(f).name, **self_transfer(engine, wafer, t["prompt"], a.new, eos, recorded=t.get("generated"))))
            write()
            say(json.dumps({k: v for k, v in own[-1].items() if not k.startswith("tokens_") and k != "events"}))
        for x in a.pair:
            f, d = x.split("=", 1)
            t = json.loads(Path(f).read_text())
            say(f"--- {f}: {len(t['prompt'])} prompt tokens, state {d}")
            r = run_one(engine, wafer, t["prompt"], d, a.new, eos)
            g = Path(str(d) + ".json")
            gpu = json.loads(g.read_text())["generated"] if g.exists() else None
            r.update(prompt_file=Path(f).name, equal_to_wafers_own_until=part(r["generated"], t.get("generated")), equal_to_gpu_until=part(r["generated"], gpu))
            res.append(r)
            write()
            say(json.dumps({k: v for k, v in r.items() if k not in ("generated", "wafer_decode_cycles", "events")}))
    finally:
        dev.stop()


if __name__ == "__main__":
    main()
