#!/usr/bin/env python3
"""A few seconds of work on a few PEs: does the way to a CS-3 and back work, and does the job script (framework/tools/alcf_job.py, run_guard.py) treat a run as it should?

    python3 framework/tools/alcf_job.py submit smoke-001 --layout framework/tests/smoke/layout.csl --priority 3 --watchdog 20 --load-limit 900 --deadline 600 \
        --test "framework/tests/smoke/run.py"
    python3 framework/tools/alcf_job.py wait smoke-001 --timeout 14400; python3 framework/tools/alcf_job.py status smoke-001

The program load is silent for longer than --watchdog here, and the cluster queue may be, too. job.out has to say that the run's own job got a system, that the program was
loaded, how long the queue was, and DONE. Run it after a change of the job script and with a new SDK. --quiet N: the client hangs for N seconds after its work, to see it stopped.
In the simulator:  cslc .../layout.csl --arch=wse3 --fabric-dims=15,10 --fabric-offsets=4,1 --memcpy --channels=1 -o build/smoke && cs_python .../run.py --mode sim --artifact build/smoke
"""
import argparse
import sys
import time

import numpy as np

W, H, N = 8, 8, 16
T0 = time.monotonic()


def log(text):
    print(f"[{time.monotonic() - T0:7.1f} s] {text}", flush=True)


def open_runtime(mode, artifact):
    """(runtime, data types, how to stop it)"""
    if mode == "hw":
        from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder      # pylint: disable=import-error
        from cerebras.sdk.client import SdkRuntime                                            # pylint: disable=import-error
        rt = SdkRuntime(artifact, simulator=False, disable_version_check=True)
        rt.__enter__()
        return rt, MemcpyDataType, MemcpyOrder, lambda: rt.__exit__(None, None, None)
    from cerebras.sdk.runtime.sdkruntimepybind import MemcpyDataType, MemcpyOrder, SdkRuntime, SdkTarget, SimfabConfig, get_platform   # pylint: disable=import-error,no-name-in-module
    rt = SdkRuntime(artifact, get_platform(None, SimfabConfig(num_threads=1, suppress_trace=True, dump_core=False), SdkTarget.WSE3))
    rt.load(); rt.run()
    return rt, MemcpyDataType, MemcpyOrder, rt.stop


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--mode", choices=["hw", "sim"], default="hw")
p.add_argument("--artifact", required=True)
p.add_argument("--quiet", type=float, default=0)
a = p.parse_args()
log("waiting for a system and loading the program")
rt, DT, ORDER, stop = open_runtime(a.mode, a.artifact)
bad = 0
try:
    log("runtime up")
    kw = dict(streaming=False, order=ORDER.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
    sym, rng = rt.get_id("a"), np.random.default_rng(1)
    for k in range(5):
        x, y = rng.integers(0, 1 << 30, W * H * N, np.uint32), np.zeros(W * H * N, np.uint32)
        rt.memcpy_h2d(sym, x, 0, 0, W, H, N, **kw)
        rt.launch("f_add", np.int16(100 + k), nonblock=False)
        rt.memcpy_d2h(y, sym, 0, 0, W, H, N, **kw)
        wrong = int((y != x + np.uint32(100 + k)).sum())
        bad += wrong
        log(f"round {k}: {wrong} of {W * H * N} words wrong")
    time.sleep(a.quiet)
finally:
    stop()
log("the system is released" if a.mode == "hw" else "simulator ended")
print("SMOKE TEST", "FAILED" if bad else "PASSED")
sys.exit(bool(bad))
