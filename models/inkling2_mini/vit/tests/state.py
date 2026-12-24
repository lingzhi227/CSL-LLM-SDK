#!/usr/bin/env python3
"""Where every PE of a stopped simulator run stands, from its core file (test_region.py --core): the programs' state variables, a line per variable, row: values along the row.

    python3 models/inkling2_mini/vit/tests/state.py RUN_DIR [--dir build/p]        needs csdb on the PATH
"""
import argparse
import os
import re
import subprocess

p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--dir", default="build/p"); p.add_argument("--names", default="")
a = p.parse_args()
CELL = "a_layer a_phase a_left a_in m_layer m_step m_group m_left m_drop n_layer n_phase n_left n_got"
BELOW = "phase layer g step parts waits full full1 full2 l1_layer l1_q l1_g l1_run l2_part l2_g l2_run l_part l_g l_run"
names = a.names.split() or (CELL + " " + BELOW).split()
cmd = [f"context select {a.dir}/out", "target create --core-file corefile.cs1"] + [f"memory read --name {n} --stdoutput" for n in names] + ["quit"]
r = subprocess.run(["csdb", "."], input="\n".join(cmd) + "\n", capture_output=True, text=True, cwd=a.run, env=dict(os.environ, SINGULARITYENV_CS_TARGET="SDR"), timeout=100)
parts = re.split(r"\(csdb\) ", r.stdout)[3:]
assert len(parts) >= len(names), r.stdout[-2000:] + r.stderr[-2000:]
for n, t in zip(names, parts):
    v = {(int(y), int(x)): int(w, 16) for x, y, w in re.findall(r"\((\d+),(\d+)\) @ 0x[0-9a-f]+: ([0-9a-f]{4})", t)}
    if not v: print(n, "-"); continue
    print(f"{n:9s}" + " | ".join(f"{y - 1:3d}: " + " ".join(f"{v[y, x]:2d}" for yy, x in sorted(v) if yy == y) for y in sorted({k[0] for k in v})))
