"""cslc models/gemma4/tests/micro/layout_top8.csl --arch=wse3 --fabric-dims=8,3 --fabric-offsets=4,1 --memcpy --channels=1 -o build/p/out && cs_python models/gemma4/tests/micro/run_top8.py --dir build/p"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.host.device import Device                         # noqa: E402
from models.gemma4.ref.region_engine import top8                     # noqa: E402
dev = Device(Path(sys.argv[sys.argv.index("--dir") + 1]) / "out", "sim", 1)
rng = np.random.default_rng(1)
try:
    dev.launch("f_init")
    for n in range(12):
        z = rng.normal(0, 1, 128).astype(np.float32)
        if n == 3: z[40] = z[7] = z.max() + 1                             # a tie
        dev.put("z", z, 0, 0, 1, 1); dev.launch("f_run")
        o = dev.get("out", 0, 0, 1, 1, 12, np.uint32)[0, 0].astype(int)
        want = top8(z)
        print(n, "ok" if list(o[:8]) == [int(v) for v in want] else ("WRONG", list(o[:8]), list(want)), "cycles: set", o[9] - o[8], " 4 ids", o[10] - o[9], " 8 ids", o[11] - o[9])
finally: dev.stop()
