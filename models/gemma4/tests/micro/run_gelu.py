"""csl/gelu.csl on one PE against its twin (ref/region_engine.activations) and the exact function; cycles."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.gemma4.gen.pack import gelu_table                        # noqa: E402
from models.gemma4.host.device import Device                         # noqa: E402
from models.gemma4.ref.region_engine import activations              # noqa: E402
F32, F16, U32 = np.float32, np.float16, np.uint32
dev = Device(Path(sys.argv[sys.argv.index("--dir") + 1]) / "out", "sim", 1)
rng = np.random.default_rng(3)
bits = lambda v: np.ascontiguousarray(v).view(U32)
put = lambda s, v: dev.put(s, bits(v), 0, 0, 1, 1)
bad = 0
try:
    dev.launch("f_init"); put("tab", gelu_table())
    for n in range(6):
        x = rng.normal(0, (2, 0.01, 8, 40, 1, 3)[n], (4, 2, 4)).astype(F32); r = F32(0.037)
        sums = (x / r).astype(F32); w = rng.uniform(0, 1, 4).astype(F16)
        put("s", sums); put("r", np.array([r])); put("w", np.tile(np.repeat(w, 2), 2))
        dev.launch("f_run")
        a, tm = dev.get("a", 0, 0, 1, 1, 8, F16)[0, 0], dev.get("tm", 0, 0, 1, 1, 2, U32)[0, 0].astype(int)
        s3 = np.zeros((1, 96), F32); s3[0, 32:64] = sums.reshape(-1)
        e = (activations(s3, r)[0, 1] * w[None, :, None]).astype(F16)                                   # [k][e][q]
        d = int((a.view(np.uint16) != e.reshape(-1).view(np.uint16)).sum()); bad += d
        g, u = (sums * r).astype(float)[:, 0], (sums * r).astype(float)[:, 1]
        ex = g * 0.5 * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g ** 3))) * u * w.astype(float)[:, None]
        ex = ex.reshape(4, 2, 2).transpose(1, 0, 2)
        print(n, "differ", d, "cycles", int(tm[1] - tm[0]), f"error over largest {float(np.abs(e - ex).max() / np.abs(ex).max()):.1e}")
finally: dev.stop()
print("OK" if bad == 0 else "WRONG")
