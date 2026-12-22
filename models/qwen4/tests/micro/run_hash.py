"""csl/ngram_hash.csl against ref/ngram.py: random and extreme tokens, and an end-of-text token in every place:
    python3 framework/tools/sim.py micro hash --node NODE --model models/qwen4"""
import argparse, sys
from pathlib import Path
import numpy as np
# pylint: disable=no-name-in-module
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType as T, MemcpyOrder as O
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from models.qwen4.config import C                                  # noqa: E402
from models.qwen4.ref import ngram                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
r = SdkRuntime(a.dir + "/out", suppress_simfab_trace=True)
sym = r.get_id
r.load()
r.run()
K = 40
rng = np.random.default_rng(2)
t = rng.integers(0, C.vocab, (K, 3))
t[0] = [0, 0, 0]
t[1] = [C.vocab - 1] * 3
t[2, 1] = C.eos
t[3, 2] = C.eos
t[4, 0] = C.eos
t[5] = C.eos
t[6, 1:] = C.eos
t[7] = [1, C.eos, 5]
want = np.array([ngram.rows([int(x[0])], [int(x[2]), int(x[1])])[0] - np.array(ngram.OFFSETS) for x in t])
r.launch("f_init", nonblock=False)
r.memcpy_h2d(sym("toks"), t.astype(np.uint32).ravel(), 0, 0, 1, 1, 3 * K, streaming=False, data_type=T.MEMCPY_32BIT,
    order=O.ROW_MAJOR, nonblock=False)
r.launch("f_run", nonblock=False)
o = np.zeros(16 * K, np.uint32)
r.memcpy_d2h(o, sym("out"), 0, 0, 1, 1, 16 * K, streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR,
    nonblock=False)
tm = np.zeros(2, np.uint32)
r.memcpy_d2h(tm, sym("tm"), 0, 0, 1, 1, 2, streaming=False, data_type=T.MEMCPY_32BIT, order=O.ROW_MAJOR, nonblock=False)
r.stop()
o = o.reshape(K, 16).astype(np.int64)
print(f"{int((o == want).all(1).sum())} of {K} tokens have all 16 rows right; {(int(tm[1]) - int(tm[0])) / K:.0f} cycles per token")
for k in np.flatnonzero((o != want).any(1))[:3]: print(t[k], o[k], want[k])
