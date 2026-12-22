#!/usr/bin/env python3
"""Does the rule of framework/gen/simulator.py for host channels still hold? Needs SDK 2.10.x (cslc, cs_python on PATH), no CS-3; seconds to a few minutes per case.

    python3 framework/tests/probe_channels.py [--cases 10:4,12:4,10:5,7:3,16:8,17:8,11:4,13:5] [--jobs 4]          cases: rows:channels

A program of two columns that does nothing; the host writes and reads every row by itself, some rounds. A case is right if the simulator dies exactly where the rule says so.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

W, WORDS, ROUNDS = 2, 8, 7
PE = """param memcpy_params;
const sys_mod = @import_module("<memcpy/memcpy>", memcpy_params);
var a = @zeros([8]u32);
var a_ptr: [*]u32 = &a;
fn f_init() void { sys_mod.unblock_cmd_stream(); }
comptime { @export_symbol(a_ptr, "a"); @export_symbol(f_init); }
"""
LAYOUT = """const memcpy = @import_module("<memcpy/get_params>", .{ .width = 2, .height = ROWS });
layout {
  @set_rectangle(2, ROWS);
  for (@range(u16, 2)) |x| { for (@range(u16, ROWS)) |y| { @set_tile_code(x, y, "pe.csl", .{ .memcpy_params = memcpy.get_params(x) }); } }
  @export_name("a", [*]u32, true); @export_name("f_init", fn()void);
}
"""


def host(rows):                                                                # under cs_python
    import numpy as np
    from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder, SdkRuntime, SdkTarget, SimfabConfig, get_platform   # pylint: disable=import-error,no-name-in-module
    rt = SdkRuntime("out", get_platform(None, SimfabConfig(num_threads=1, suppress_trace=True, dump_core=False), SdkTarget.WSE3))
    rt.load(); rt.run()
    kw = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR, nonblock=False, data_type=MemcpyDataType.MEMCPY_32BIT)
    a, rng = rt.get_id("a"), np.random.default_rng(1)
    for _ in range(ROUNDS):
        for y in range(rows):
            d, b = rng.integers(0, 1 << 30, W * WORDS, np.uint32), np.zeros(W * WORDS, np.uint32)
            rt.memcpy_h2d(a, d, 0, y, W, 1, WORDS, **kw)
            rt.memcpy_d2h(b, a, 0, y, W, 1, WORDS, **kw)
            assert (b == d).all(), f"row {y}: wrong data"
    rt.stop()
    print("ALL ROWS RIGHT", flush=True)


def case(rows, channels):
    """"ok", "dies", or what else went wrong"""
    with tempfile.TemporaryDirectory(dir=os.getcwd(), prefix="probe-") as tmp:
        d = Path(tmp)
        (d / "pe.csl").write_text(PE)
        (d / "layout.csl").write_text(LAYOUT.replace("ROWS", str(rows)))
        shutil.copy(__file__, d / "probe_channels.py")
        c = subprocess.run(["cslc", "layout.csl", "--arch=wse3", f"--fabric-dims={W + 7},{rows + 2}", "--fabric-offsets=4,1", "--memcpy", f"--channels={channels}", "-o", "out"],
                           cwd=d, capture_output=True, text=True, check=False)
        if c.returncode:
            return "does not compile: " + (c.stdout + c.stderr)[-200:]
        with open(d / "run.log", "w") as f:
            r = subprocess.run(["timeout", "-k", "20", "900", "cs_python", "probe_channels.py", "--host", str(rows)], cwd=d, stdout=f, stderr=subprocess.STDOUT, check=False)
        log = (d / "run.log").read_text(errors="replace")
        return "ok" if "ALL ROWS RIGHT" in log else "too slow" if r.returncode in (124, 137) else "wrong data" if "wrong data" in log else "dies"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="10:4,12:4,10:5,7:3,16:8,17:8,11:4,13:5")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--host", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.host:
        return host(a.host)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from framework.gen.simulator import channels_ok
    cases, bad = [tuple(int(v) for v in c.split(":")) for c in a.cases.split(",")], 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for (rows, ch), got in zip(cases, ex.map(lambda c: case(*c), cases)):
            want = "ok" if channels_ok(rows, ch) else "dies"
            bad += got != want
            print(f"{rows} rows, {ch} channels: {got}" + ("" if got == want else f"   <- the rule says: {want}"), flush=True)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
