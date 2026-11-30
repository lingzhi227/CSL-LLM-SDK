# Debugging simulator stalls and wrong results (SDK 2.10.1, WSE-3)

Rule: before guessing at a hang or a wrong value, collect evidence with the SDK tools below. This page is the
short version of the method used for this engine.

## 0. First: is it a deadlock or just slow?

* A **real deadlock** in the simulator ends by itself: `sim.log` ends with
  `No data movement in the last N cycles; stopping`, `sim_stats.json` records the stop, and
  the blocked host call fails with `the received length (0 bytes) is not expected …, could
  be a kernel stall`. Cause candidates: a PE that never unblocks the memcpy command stream,
  a receive that never gets its data, a PE without memcpy in the program (every D2H then
  stalls), an empty/broken PE program.
* A run whose host call is still waiting and whose `sim.log` has not stopped is **busy**,
  not deadlocked: something is executing (or routing) for a very long time. Find what, with
  the CTF trace (section 2), on a run that stops at the point of interest.
* Compare cycles, not wall time: concurrent simulations slow each other down; the
  simulator's own counters (`sim_stats.json`, CTF cycles, device TSC stats) do not.

## 1. Run a small simulation with tracing on

Use a separate run directory (each simulation writes `sim.log`, `simfab_traces/`,
`sim_stats.json` into its cwd, so concurrent runs in one directory overwrite each other):

```bash
# a copy of the tree with the build to debug
rsync -a --exclude debug --exclude build --exclude 'out*' --exclude runs --exclude .git ./ debug/dbg/tree/
cd debug/dbg/tree
# CTF instruction + wavelet trace: SimfabConfig(..., suppress_trace=False, ...) in the test
# text logs (very large; only for a few PEs x few thousand cycles):
export SINGULARITYENV_SIMFABRIC_DEBUG=landing,inst_trace,router
export SINGULARITYENV_CS_TARGET=SDR SINGULARITYENV_PYTHONUNBUFFERED=1
timeout -k 10 2400 cs_python tests/test_X.py ... > dbg.log 2>&1
```

* `suppress_trace=False` writes the binary CTF trace to `simfab_traces/` (instructions with
  PC, task, microthread, source line; wavelet arrivals). The text logs are a separate switch
  (`SIMFABRIC_DEBUG`); `landing` = wavelet arrivals per cycle/PE/color/link, `inst_trace` =
  every executed instruction **including IDLE cycles** (≈ one line per PE per cycle: never
  on a full region), `router` = route/switch changes.
* Stop the run where the problem is (e.g. an env flag that exits after the launch barrier),
  so the trace covers only the interesting cycles and the runtime still stops cleanly
  (`try/finally: rt.stop()` is what flushes the trace).
* In CSL, small targeted instrumentation is cheaper than a full trace:
  `<debug>` (`trace_u32`, `trace_timestamp`; host `debug_util("out").read_trace(x, y, key)`,
  physical coordinates = program + (4, 1), same Python process only) and `<simprint>`
  (`fmt_with_coords(...)`, output in `sim.log`). `@assert` aborts the simulation with a FATAL.

## 2. See which PEs are busy, and in which task

A third-party CTF reader, simtracer, reads the CTF directory next to `out/`:

```bash
simtrace run/out tiles --trace-dir simfab_traces            # per-tile activity summary
simtrace run/out funcs --tile X.Y --trace-dir simfab_traces # where tile X.Y spent its time
```

To see one PE's instructions with their source lines in a window of cycles, decode the same trace for that PE
(by PE, task, microthread and color) with an extractor run under `cs_python`; the one used here is not part of
this repository.

Tile coordinates in traces are **physical** (program x + 4, y + 1). Wavelet direction
fields in decoded traces are known to disagree with the raw `landing` log; trust `landing`.

## 3. Inspect PE state at a point in time (core + csdb)

The host can dump a core only after its last call returned, so for a stall, stop the
program at a reachable point (or give the stalled call `nonblock=True` + a bounded
`task_wait`), then:

```python
rt.dump_core("corefile.cs1")     # SimfabConfig(..., dump_core=True); before rt.stop()
rt.stop()
```

```bash
SINGULARITYENV_CS_TARGET=SDR csdb .
```
```text
context select out                    # the compile dir (here: run/out)
target create --core-file corefile.cs1
trace select .                        # the dir that CONTAINS simfab_traces
rectangle deselect 0,0,<W>,<H>        # the default full-fabric rectangle stays unless removed
rectangle select X,Y,1,1              # physical coordinates
image lookup --name stats
memory read --name stats --stdoutput  # by symbol (addresses are 16-bit words)
register read                         # ~644 records: queues, DSRs, task state of the PE
wavelet read-trace --color C --fmt hex
quit
```

## 4. Map a FATAL or a PC to a CSL line

`sim.log` gives PE, cycle and instruction id; the CTF/inst_trace gives the word PC. Byte
address = 2 × word PC; then `readelf --debug-dump=decodedline out/bin/<the PE's elf>` (GNU
readelf; ELFs carry DWARF unless compiled with `-g0`).

## Worked example: the GDN "f_init barrier hang"

Symptom: `tests/test_region_gdn.py` (16 x 34, gmgm) printed `uploaded; launching f_init` and
then nothing for 25 minutes; an earlier run of the same test had passed the barrier at once.

1. Deadlock or busy? `sim.log` never stopped and the run later passed the barrier
   (1,470 s) and finished bit-exact: busy. The earlier "fast" run had the same ~330k cycles
   inside its block 0 (338,208 cycles) instead of before the barrier.
2. CTF on a copy of the run that exits after the barrier, then
   `simtrace ... run/out tiles`: the busiest tiles were those at physical x = 2 and 3 (tiles 2.y and 3.y),
   **memcpy's west I/O columns**, not program PEs (program x starts at 4). Program PEs
   had an even 12–15k events each.
3. `simtrace ... stats --tile 5.3 --func-timeline` (cell, program (1, 2)) over cycles
   92–107,220: only memcpy code — 35 `f_memcpyh2d`, 37 `.teardown`, 525 `f_push` entries,
   and **no `f_rpc` yet**: the f_init launch had not reached the cell.

Cause: every memcpy command runs memcpy's control path (teardown route switch + pushes) on
every PE of the program, and the test issued ~37 small uploads (weights and scales in
2-row chunks, band and state arrays); the simulator works through them in order before the
f_init launch. Not a device problem. Remedy for simulator runs: fewer, larger uploads
(whole rectangles); on CS-3 each command also costs ~1 ms of host latency.

## 5. Habits

* A fresh run directory per experiment; never pair new ELFs with an old trace.
* Keep an uninstrumented run for cycle numbers (tracing and `<debug>` change timing).
* Simulator visibility is not hardware behaviour (zero-stride accumulation works in the
  simulator only; on CS-3 use the halving trees).
