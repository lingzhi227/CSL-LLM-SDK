#!/usr/bin/env python3
"""How much stack the PEs of a finished simulation have really used. The loader fills the memory behind a program with NOPs (0832 798e); the stack grows down from the end of the 48 KB, so the lowest address
written in the last 2 KB is its deepest point.

    in the simulation:   SimfabConfig(.., dump_core=True), and rt.dump_core("corefile.cs1") before rt.stop()
    python3 models/muse/tools/stack_used.py RUN-DIRECTORY X Y W H        fabric coordinates (program + (4, 1)); bytes per PE, row by row.  CSDB=path of csdb if it is not ~/cerebras/sdk/2.10.1/csdb
"""
import os
import re
import subprocess
import sys

run, (X, Y, W, H), N, FREE = sys.argv[1], map(int, sys.argv[2:6]), 1024, (0x0832, 0x798e)          # N words of 16 bits
csdb = os.environ.get("CSDB", os.path.expanduser("~/cerebras/sdk/2.10.1/csdb"))
cmd = "".join(f"rectangle select {x},{y},1,1\nmemory read --address {0x6000 - N} --length {N} --stdoutput\nrectangle deselect {x},{y},1,1\n" for y in range(Y, Y + H) for x in range(X, X + W))
r = subprocess.run([csdb, "."], input=f"target create --core-file corefile.cs1\n{cmd}quit\n", capture_output=True, text=True, cwd=run,
                   env=dict(os.environ, SINGULARITYENV_CS_TARGET="SDR", PATH=os.path.dirname(csdb) + ":" + os.environ["PATH"]))
pe, cur = {}, None
for line in (r.stdout + r.stderr).splitlines():
    m = re.match(r"\((\d+),(\d+)\) @ 0x[0-9a-f]+: (.*)$", line.strip())
    if m: cur, line = (int(m.group(1)), int(m.group(2))), m.group(3)
    elif not re.fullmatch(r"[0-9a-f ]+", line.strip() or "x"): cur = None
    if cur: pe.setdefault(cur, []).extend(int(v, 16) for v in line.split())
assert len(pe) == W * H and all(len(v) == N for v in pe.values()), r.stdout[-800:] + r.stderr[-800:]
for y in range(Y, Y + H): print(y, [2 * (N - next((i for i in range(0, N, 2) if (pe[x, y][i], pe[x, y][i + 1]) != FREE), N)) for x in range(X, X + W)])
