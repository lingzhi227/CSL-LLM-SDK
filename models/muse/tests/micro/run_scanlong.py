"""csl/scan.csl scores_long, and scores on keys stored dim after dim, on one PE against ref/pool_engine.py, bit for bit, and cycles.   sh models/muse/tools/micro.sh host scanlong"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.host.device import Device                               # noqa: E402
from models.muse.ref import pool_engine as ref                           # noqa: E402

F32, F16, U32 = np.float32, np.float16, np.uint32
NH, LB, CM = 16, 48, 16
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dev = Device(arg("--artifact", str(Path(arg("--dir", ".")) / "out")), arg("--mode", "sim"), 1)
rng = np.random.default_rng(3)
bits = lambda v: np.ascontiguousarray(v).view(U32)
bad = 0
try:
    for room, at, b, j in ((32, 0, 32, 0), (32, 0, 32, 16), (48, 0, 48, 0), (48, 0, 48, 32), (46, 0, 48, 16), (36, 0, 48, 32), (26, 0, 32, 16)):         # (at the end of a page there is less room than a vector is long)
        T = rng.normal(0, 2, (10, NH + 2, 2)).astype(F16)
        K = rng.normal(0, 1, (room, 16)).astype(F16)
        words = np.zeros(16 * LB, F16); words[:16 * room] = K.T.ravel()
        dev.put("inp", bits(T).ravel(), 0, 0, 1, 1); dev.put("k", bits(words), 0, 0, 1, 1); dev.put("cfg", np.array([room, at, b, j, CM], U32), 0, 0, 1, 1)
        dev.launch("f_run")
        get = lambda n, k: dev.get(n, 0, 0, 1, 1, k)[0, 0]
        n = min(b, room); v = min(CM, n - j)                              # slots of the block, of the chunk
        s, c, s1, c4 = get("s", LB * NH)[:b * NH].reshape(NH, b).T[:n], get("c", CM * NH).reshape(NH, CM).T[:v], get("s1", CM * NH).reshape(-1, NH), get("c4", CM * NH).reshape(NH, CM).T
        tm = np.diff(dev.get("tm", 0, 0, 1, 1, 8, U32)[0, 0].astype(int))
        q = np.stack([T[5 - 5 * (i // 8) + i % 8 // 2, 1:NH + 1, i % 2] for i in range(16)])
        e = ref.scores(K[at:at + n], q)
        d = tuple(int((bits(x) != bits(y)).sum()) for x, y in ((s, e), (c, e[j:j + v]), (s1, e[:CM]), (c4, e[:CM]))); bad += sum(d)
        print(f"{n:2} slots in vectors of {b}: wrong {d}; cycles {tm[2]} ({tm[2] / n:.1f} per slot), a chunk out {tm[4]}, out of slots {tm[6]};  16 slot by slot {tm[0]} ({tm[0] / CM:.1f})")
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad} values")
sys.exit(bad != 0)
