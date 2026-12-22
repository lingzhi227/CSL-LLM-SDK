"""The root PE's arithmetic against numpy, bit for bit, and its cycles:  python3 framework/tools/sim.py micro root --node NODE --model models/inkling2_mini"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.inkling2_mini.host.arith import F32, differ, keys, top8                          # noqa: E402
from models.inkling2_mini.host.device import Device                                    # noqa: E402
from models.inkling2_mini.ref.region_engine import Root               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dir", default="."); p.add_argument("--rounds", type=int, default=3); p.add_argument("--trace", action="store_true")
a = p.parse_args()
dev = Device(Path(a.dir) / "out", "sim", 1, a.trace)
rng = np.random.default_rng(1)
D, bad = 2304, 0
try:
    dev.launch("f_init")
    for n in range(a.rounds):
        S = rng.normal(0, 1, (6, D)).astype(F32); S[5] *= 3
        for j in range(5): S[j] /= np.sqrt((S[j] ** 2).mean())
        G = np.zeros((6, 8), F32); G[:, :6] = S @ S.T
        q = rng.normal(0, 20 / 48, (6, D)).astype(F32)
        part = np.concatenate([S[5] @ S.T, (q[:3] @ S.T).reshape(-1), (q[3:] @ S[3:5].T).reshape(-1)]).astype(F32)
        score = 1 / (1 + np.exp(-rng.normal(-1, 2, 128))).astype(F32) + rng.normal(0, .05, 128).astype(F32)
        x = np.zeros(208, F32); x[:48] = G.reshape(-1); x[48:78] = part; x[80:] = keys(score)
        one = np.concatenate([part[:12], part[24:30]])                                          # a window block's sums
        cases = [(one, 1, 2, 0), (one, 1, 2, 3), (part, 3, 3, 3)]
        o, tms = [], []
        for k, (pt, nq, J, nm) in enumerate(cases):
            x[48:78] = 0; x[48:48 + len(pt)] = pt
            dev.put("inp", x, 0, 0, 1, 1); dev.launch("f_run")
            o.append(dev.get("out", 0, 0, 1, 1, 176)[0, 0]); tms.append(dev.get("tm", 0, 0, 1, 1, 8, np.uint32)[0, 0].astype(int))
            r = Root(D, G)
            C, ru, M, rm, rx = r.run(pt, nq, J, False, nm > 0, 3)
            v = o[k][44 * k:44 * k + 44]
            d = differ(v[:8 * nq], C.reshape(-1)), differ(v[30:30 + nq], ru), differ(v[36:37], [rx]), (differ(v[24:30], M.reshape(-1)) + differ(v[33:36], rm) if nm else 0)
            bad += sum(d)
            print(("window", "window, gated", "full, gated")[k], "differ: C, ru, rx, messages", d, "cycles", tms[k][2 * k])
        for k, (pt, nq, J, nm) in enumerate(cases):
            x[48:78] = 0; x[48:48 + len(pt)] = pt
            dev.put("inp", x, 0, 0, 1, 1); dev.launch("f_parts")
            v = dev.get("out", 0, 0, 1, 1, 176)[0, 0][44 * k:]; t = dev.get("tm", 0, 0, 1, 1, 8, np.uint32)[0, 0].astype(int)
            r = Root(D, G)
            r.early(np.concatenate([pt[6:6 + 6 * nq], pt[6 + 6 * nq:]]), nq, J, nm)
            C, ru, rx = r.late(np.concatenate([pt[:6], pt[11:6 + 6 * nq:6]]), nq, True)
            d = differ(v[:8 * nq].reshape(nq, 8)[:, :6], C[:, :6]), differ(v[30:30 + nq], ru), differ(v[36:37], [rx]), (differ(v[24:30], r.msg[0].reshape(-1)) + differ(v[33:36], r.msg[1]) if nm else 0)
            w = r.run(pt, nq, J, False, nm > 0, 3)
            bad += sum(d)
            print(("window", "window, gated", "full, gated")[k], "in two parts: differ", d, "cycles", t[2 * k:2 * k + 2], "largest relative difference to the whole", float(np.max(np.abs(C[:, :J] / w[0][:, :J] - 1))), float(np.max(np.abs(ru / w[1] - 1))))
        i = differ(o[0][132:140], top8(score).astype(F32)); bad += i
        print("ids differ", i, "cycles", tms[0][6])
finally: dev.stop()
print("OK" if bad == 0 else "WRONG"); sys.exit(bad != 0)
