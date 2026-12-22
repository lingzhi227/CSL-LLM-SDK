"""Why the simulator died in tests/test_strip.py (docs/vocab.md section 7): the SDK's memcpy controller gives up ("the
received length (0 bytes) is not expected (80 bytes), could be a kernel stall") when the host has said nothing for
some 20,000 to 40,000 simulated cycles, whatever runs on the PEs. Steps from the command line: L launch f_run, R
read, W write, a number: seconds without a word.
    cslc models/qwen4/tests/micro/layout_silence_vocab.csl --arch=wse3 --fabric-dims=9,3 --fabric-offsets=4,1
      --params=W:2,H:1 --memcpy --channels=1 -o build/silence/out
    cs_python models/qwen4/tests/micro/run_silence_vocab.py build/silence/out R 1 R      survives (19,000 cycles, 2
      PEs)
    cs_python models/qwen4/tests/micro/run_silence_vocab.py build/silence/out R 2 R      dies (39,000 cycles); with
      W:40,H:40 (fabric 47,42) 20 s survive (17,000 cycles), 60 s die (53,000)
Run each in a directory of its own: the simulator writes into the working directory."""
import sys, time
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
t0 = time.time()
r = SdkRuntime(sys.argv[1], suppress_simfab_trace=True)
r.load()
r.run()
kw = dict(streaming=False, order=O.ROW_MAJOR, nonblock=False, data_type=T.MEMCPY_32BIT)
o = np.zeros(20, np.uint32)
for s in sys.argv[2:]:
    if s == "L": r.launch("f_run", nonblock=False)
    elif s == "R": r.memcpy_d2h(o, r.get_id("a"), 0, 0, 2, 1, 10, **kw)
    elif s == "W": r.memcpy_h2d(r.get_id("a"), o, 0, 0, 2, 1, 10, **kw)
    else: time.sleep(float(s))
    print(f"[{time.time() - t0:6.1f} s] {s} {o[::10].tolist()}", flush=True)
r.stop()
print("SURVIVED", flush=True)
