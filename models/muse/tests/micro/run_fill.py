"""csl/fill.csl against the closed form of ref/pool_engine.py: some pages, many positions, steps back over every border.   sh models/muse/tools/micro.sh host fill          (CS-3: --mode hw --artifact A)
--prod: only the wafer's fill orders;  --file models/muse/plan/fill.json: the ones of a file instead of plan/fill_plan.py's"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.muse.host.device import Device                               # noqa: E402
from models.muse.gen.shape import REGIONS, is_global                     # noqa: E402
from models.muse.plan.fill_plan import fills                             # noqa: E402
from models.muse.ref.pool_engine import Fill                             # noqa: E402

U32, M = np.uint32, 200
PICK = [(0, 0), (0, 2), (0, 7), (1, 1), (1, 4), (2, 3), (3, 6)]                    # pages (row, rank) looked at
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dev = Device(arg("--artifact", str(Path(arg("--dir", ".")) / "out")), arg("--mode", "sim"), 1)
rng = np.random.default_rng(5)
bad = 0
try:
    small = Fill("wwg", [(0, 1, 0, 3, 2), (0, 2, 3, 8, 1), (1, 2, 0, 3, 3), (0, 4, 0, 8, 40)], (2, 8, 3), 35)
    one = Fill("g", [(0, 1, 0, 2, 7), (0, 2, 0, 8, 60)], (4, 5, 2), 24)
    f = arg("--file", "")
    real = {int(n): o for n, o in json.loads(Path(f).read_text()).items()} if f else fills()                     # what the wafer gets (plan/fill.json)
    prod = {n: Fill("".join("g" if is_global(l) else "w" for l in range(x, y)), **real[n]) for x, y, n in (REGIONS[0], REGIONS[1])}
    cases = [("small", small, (0, 90, 1200), 0), ("one kind", one, (0, 500), 0)]
    for n, f in prod.items():
        e = f.WP - 4                                                     # pages around the ring's last rank
        cases += [(f"{n} page rows, ranks 0 ..", f, (0, 2047, f.RING - 60, 131000), 0), (f"{n} page rows, ranks {e} ..", f, (2047, f.RING - 60, 40000), e), (f"{n} page rows, the last ranks", f, (700, 3900, 130900), 369)]
    if "--prod" in sys.argv: cases = cases[2:]
    for name, f, t0s, off in cases:
        for t0 in t0s:
            ops, t, ts = [], t0, [t0]
            for i in range(M):
                b = int(rng.integers(1, min(63, t) + 1)) if t > 0 and rng.random() < .1 else 0
                if t + 1 >= f.positions: b = 5
                t = t - b if b else t + 1
                ops.append(b); ts.append(t)
            dev.put("conf", f.conf().view(U32), 0, 0, 1, 1)
            got = np.zeros((4, 8, M + 1, 4), U32)
            for y, x in PICK:
                dev.put("ops", np.array([y << 16 | (x + off), t0, *ops], U32), 0, 0, 1, 1)
                dev.launch("f_run")
                got[y, x] = dev.get("out", 0, 0, 1, 1, 4 * (M + 1), U32).reshape(M + 1, 4)
            py, px = (np.array(v) for v in zip(*PICK))
            n = 0
            for i, t in enumerate(ts):
                for k, kind in enumerate("wg"):
                    tab, vis = f.table(t, kind)
                    full = np.full((4, 8, tab.shape[2]), -1); v = np.zeros(full.shape, bool)
                    sub, vs = tab[:4, off:off + 8], vis[:4, off:off + 8]
                    full[:sub.shape[0], :sub.shape[1]], v[:sub.shape[0], :sub.shape[1]] = sub, vs
                    cnt = (full >= 0).sum(2)
                    assert ((full >= 0) == (np.arange(full.shape[2]) < cnt[..., None])).all()
                    own = (full == t); hid = (full >= 0) & ~v
                    act = f.active(t, kind)
                    on = np.arange(4)[:, None] < act
                    w0 = np.where(on, cnt, 0) + 0x1000 * on + 0x2000 * (np.arange(4)[:, None] + 1 < act)
                    w1 = np.where(own.any(2), own.argmax(2), 255) + 256 * np.where(hid.any(2), hid.argmax(2), 255)
                    n += int((got[:, :, i, 2 * k] != w0)[py, px].sum() + (got[:, :, i, 2 * k + 1] != w1)[py, px].sum())
            bad += n
            print(f"{name}: from {t0}, {M} moves, {sum(b > 0 for b in ops)} back, up to position {max(ts)}: {n} wrong")
finally: dev.stop()
print("OK" if bad == 0 else f"WRONG: {bad}")
