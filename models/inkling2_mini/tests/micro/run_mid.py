"""The mid PE's arithmetic against numpy, bit for bit, and its cycles:  python3 framework/tools/sim.py micro mid --node NODE --model models/inkling2_mini"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F16, F32, differ, keys                             # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.gen import pack                             # noqa: E402
from models.inkling2_mini.ref import region_engine as ref             # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", default="."); p.add_argument("--rounds", type=int, default=3); p.add_argument("--trace", action="store_true")
a = p.parse_args()
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng = np.random.default_rng(1)
bad = 0
try:
    dev.launch("f_init")
    for n in range(a.rounds):
        x = np.zeros(128, F32)
        x[:64] = rng.normal(0, (1, 4, 30)[n % 3], 64); x[64:72] = rng.uniform(.5, 2, 8); x[72:80] = rng.uniform(.5, 2, 8).astype(F16)
        x[80:104] = rng.normal(0, 20, 24); x[104:112] = rng.uniform(.02, .2, 8); x[112:116] = rng.normal(0, .05, 4)
        dev.put("inp", x, 0, 0, 1, 1); dev.launch("f_run")
        o, tm = dev.get("out", 0, 0, 1, 1, 64)[0, 0], dev.get("tm", 0, 0, 1, 1, 8, np.uint32)[0, 0].astype(int)
        act = ref.activation(x[:64].reshape(1, 8, 8), x[64:72], x[72:80].astype(F16), pack.act_tables()).reshape(-1)
        s1 = ref.scores_of_states(x[80:104].reshape(4, 6), x[104:110], x[110], x[112:116]); s2 = ref.scores_of_x(x[80:84], x[111], x[112:116])
        d = differ(o[:32], act.astype(F32)), differ(o[32:36], keys(s1)), differ(o[36:40], keys(s2))
        g = x[:64].reshape(8, 8) * x[64:72, None]; t = (4 * np.tanh(g[:, :4] / 4) / (1 + np.exp(-g[:, :4].astype(float))) * 25 * np.tanh(g[:, 4:] / 25) * x[72:80, None]).T.reshape(-1)
        bad += sum(d)
        print("differ: act", d[0], "scores", d[1], d[2], "| activations against the exact functions", f"{np.abs(act - t).max() / np.abs(t).max():.1e}", "| cycles act", tm[1] - tm[0], "scores of states", tm[3] - tm[2], "of x", tm[5] - tm[4])
finally: dev.stop()
print("OK" if bad == 0 else "WRONG"); sys.exit(bad != 0)
