#!/usr/bin/env python3
"""A state of GPT-OSS-20B's real size over the real transport, on one machine.  Two questions: is the protocol itself a bottleneck, and
what does the virtual clock say for other links?  Contents are random; nothing here runs a model, a GPU or a wafer.

    python3 analysis/loopback.py [--tokens 8000] [--streams 1 2 4]       writes data/derived/loopback.json

Labels in the output: `measured_here` is this machine's loopback.  Every `virtual` line says per stage what is measured and what is modelled."""
import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vdd.clock import LINKS, Item, Log, Stage, replay              # noqa: E402
from vdd.send import Source, send                                  # noqa: E402
from vdd.state import State                                        # noqa: E402
from vdd.wire import LoopbackServer                                # noqa: E402

H2D = 202e6                                                        # bytes/s, measured on a CS-3: data/raw/host-io_io-bench-c8-hw-001_run.log, whole-region copy


def gptoss_state(T, seed=0):
    r = np.random.default_rng(seed)
    base = r.integers(0, 0x3C00, (T, 8, 64), "<u2").view("<f2")     # finite f16 values
    e = []
    for l in range(24):
        n = T if l % 2 else min(T, 127)
        for k in ("k", "v"):
            e.append((("kv_" if l % 2 else "win_") + k, l, "f16", np.roll(base, l, 0)[T - n:], T - n))
    return State.build("openai/gpt-oss-20b", "random", "random", r.integers(0, 200000, T), e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=8000)
    p.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4])
    a = p.parse_args()
    s = gptoss_state(a.tokens)
    out = dict(machine=platform.platform(), tokens=a.tokens, state_bytes=s.nbytes, measured_here=[], virtual=[])
    for n in a.streams:
        with tempfile.TemporaryDirectory() as d:
            v = LoopbackServer(Path(d) / "s")
            log = Log()
            r = send(Source(s), v.connect, n, log=log)
            v.close()
            t = time.monotonic()
            State.load(Path(d) / "s")
            check = time.monotonic() - t
        commit = sum(e["t1"] - e["t0"] for e in log.events if e["stage"] == "verify")
        out["measured_here"].append(dict(streams=n, seconds=round(r["seconds"], 3), MB_per_s=round(s.nbytes / r["seconds"] / 1e6),
                                         of_which_final_hash_s=round(commit, 3), reading_back_with_hash_s=round(check, 3)))
    items = [Item(x.name, x.nbytes) for x in s.header.specs]
    load = Stage("wafer_load", bandwidth=H2D)
    for name, l in LINKS.items():
        for mode, barrier in (("stream", False), ("store and forward", True)):
            r = replay([Stage("network", **l), Stage("wafer_load", bandwidth=H2D, barrier=barrier)], items)
            out["virtual"].append(dict(link=name, mode=mode, seconds=round(r["seconds"], 3), stages=r["stages"]))
        r = replay([Stage("network", **l)], items)
        out["virtual"].append(dict(link=name, mode="straight into the wafer's memory (no SDK host path)", seconds=round(r["seconds"], 4), stages=r["stages"]))
    out["wafer_load_alone_s"] = round(replay([load], items)["seconds"], 3)
    out["note"] = "wafer_load is modelled with one measured rate (202 MB/s); the links are assumptions; GPU export is left out"
    f = ROOT / "data/derived/loopback.json"
    f.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
