"""Where a PE's cycles go: the simulator's instruction trace of one PE as a list of source lines in the order they ran, one row per run of a line.

    CS_TARGET=SDR cs_python models/muse/tools/pe_trace.py RUN_DIR --compile-dir build/p/out --pe X Y [--cycles A B] [--min 1]      (X, Y: the PE's place in the program; the run needs --trace)
Columns: first cycle, cycles since the row before began, rows of the trace (a vector operation has one per element), instructions, file:line, mnemonics. A gap (nothing ran) of 20 cycles or more is shown."""
import argparse
import json
from pathlib import Path

from cerebras.das_common.das_commonpybind import Coordinate
from cerebras.sdk.debug.lib.symbol.csldebugpybind import SimfabInstructionTraceCtf
from google.protobuf.json_format import MessageToDict

p = argparse.ArgumentParser()
p.add_argument("run", type=Path); p.add_argument("--compile-dir", type=Path, required=True); p.add_argument("--pe", type=int, nargs=2, required=True)
p.add_argument("--offset", type=int, nargs=2, default=(4, 1)); p.add_argument("--cycles", type=int, nargs=2, default=(0, 0)); p.add_argument("--raw", help="also write the rows as JSON"); p.add_argument("--keys", action="store_true")
a = p.parse_args()
t = SimfabInstructionTraceCtf(str(a.compile_dir.resolve() / "bin"), str(a.run.resolve() / "simfab_traces"))
at = Coordinate(a.pe[0] + a.offset[0], a.pe[1] + a.offset[1])
rows = MessageToDict(t.get_instruction_trace_at(at, *a.cycles), preserving_proto_field_name=True).get("data", [])
if a.raw: Path(a.raw).write_text(json.dumps(rows))
if a.keys: print(json.dumps(rows[:3], indent=1))
runs = []
for r in sorted(rows, key=lambda r: int(r["cycle"])):
    c = int(r["cycle"]); src = f"{Path(str(r.get('source', '?'))).name}:{r.get('source_line', '?')}"; op = str(r.get("op_name") or r.get("mnemonic") or r.get("opcode") or r.get("instruction") or "?").split()[0]
    if runs and runs[-1][3] == src: runs[-1][1] = c; runs[-1][2] += 1; runs[-1][4].add(op); runs[-1][5].add(r.get("op_addr"))
    else: runs.append([c, c, 1, src, {op}, {r.get("op_addr")}])
last = None; begin = None
for s, e, n, src, ops, ad in runs:
    if last is not None and s - last >= 20: print(f"          .. nothing for {s - last} cycles")
    print(f"{s:8d} +{0 if begin is None else s - begin:5d}  {n:4d} {len(ad):3d}  {src:28s} {' '.join(sorted(ops))[:90]}")
    last, begin = e, s
