"""Instruction forms for the KV pool on one PE: what costs how much (simulator).   sh models/muse/tools/micro.sh host poolops"""
import sys
from pathlib import Path
import json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as DT, MemcpyOrder as ORD, SimfabConfig, SdkTarget, get_platform
F16, F32, U32, F64 = np.float16, np.float32, np.uint32, np.float64
rng = np.random.default_rng(1)
T = rng.normal(0, 1, (10, 16, 2)).astype(F16); K = rng.normal(0, 1, (16, 16)).astype(F16)
inp = np.zeros(800, U32); inp[:160] = T.ravel().view(U32); inp[160:288] = K.ravel().view(U32)
r = SdkRuntime(str(Path(sys.argv[sys.argv.index("--dir") + 1]) / "out"), get_platform(None, SimfabConfig(suppress_trace=True, dump_core=False), SdkTarget.WSE3)); r.load(); r.run()
kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False, data_type=DT.MEMCPY_32BIT)
r.memcpy_h2d(r.get_id("inp"), inp, 0, 0, 1, 1, 800, **kw)
r.launch("f_run", nonblock=False)
c = np.zeros(64, U32); r.memcpy_d2h(c, r.get_id("cycles"), 0, 0, 1, 1, 64, **kw)
o = np.zeros(1600, U32); r.memcpy_d2h(o, r.get_id("out"), 0, 0, 1, 1, 1600, **kw)
r.stop()
q = np.zeros((16, 16), F16)
for e in range(2):
    for w in range(4):
        for b in range(2): q[8 * e + 2 * w + b] = T[5 * e + w, :, b]
S = np.zeros((16, 16), F16)
for i in range(16): S = (S.astype(F64) + K[:, i:i + 1].astype(F64) * q[i].astype(F64)).astype(F16)
o16 = o.view(F16)
print("deinterleaved exact", np.array_equal(o16[:256].reshape(16, 16), q), "scores by slots exact", np.array_equal(o16[256:512].reshape(16, 16), S), "scores dims outside exact", np.array_equal(o16[512:768].reshape(16, 16), S),
      "4 off exact", np.array_equal(o16[768:1024].reshape(16, 16), S), "widen 2^-24 exact", np.array_equal(o.view(F32)[512:768], K.ravel().astype(F32) * F32(2. ** -24)))
n = "deint 1 op,deint 2 ops,scores 1,scores 16,scores stride2 1,scores stride2 16,scores dims outside 1,scores dims outside 16,clear 256 f16,fh2s 256,fmachs widen 256,add16 exp 256,fadds 256,fmuls wrap 256,fs2xp16 256,xp162fs 256,fsubs 256,fs2h 256,xp162fh 256,fsubh wrap 256,fmaxh 256,fh2xp16 256,sll16 256,fmulh vv same offset,faddh s,faddhs 16,fmulh s 256,fmuls 16 apart,fmuls 16 scalar,fsubs 16 scalar,SCORES 4 off 16,dims outside 4 off 16,4 off 1,fadds 4 off 256,fsubs 4 off 256,fmuls 4 off 256,fmulh 4 off 256,faddh 4 off,fh2s dest 4 off,fh2s src 4 off,mov32 256 f32,fmovs const,fmach vv s 256,fmuls 16 self".split(",")
for i, k in enumerate(n): print(f"{int(c[i + 1]) - int(c[0]):6d}  {k}")
