"""What the drafter with the real weights must answer on the first positions of a transcript (the twin), for tests/run_draft.py. No wafer needed.

    python models/muse/tests/export_draft.py --gguf DIR --transcripts DIR --text chat --out DIR/expect.npz [--passes 6:0,6:0,2:6,..] [--threads 8]
In the file: passes [(C, P)], E [tokens, D] f16 (the embedding divided by its RMS), h [tokens, sources, D] f16 of the whole text (the timing passes go on with them), and per pass k with a block tokens and the sums and hidden
vectors of tests/draft_device.record under "k/name". About 5 minutes per block of 6 and 1 per context pass with 8 threads, 25 GB."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from models.muse.gen import draft_pack as dp                                              # noqa: E402
from models.muse.gen.draft import DraftPlan                                               # noqa: E402
from models.muse.gen.draft_shape import PROD, PROD_PLACES                                 # noqa: E402
from models.muse.ref.dflash import config                                                 # noqa: E402
from models.muse.ref.draft_engine import Engine                                           # noqa: E402
from models.muse.ref.model import GGUFWeights                                             # noqa: E402
from models.muse.tests.draft_device import record                                         # noqa: E402

F16 = np.float16
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--gguf", required=True); p.add_argument("--transcripts", required=True); p.add_argument("--text", default="chat"); p.add_argument("--out", required=True)
p.add_argument("--passes", default="6:0,6:0,2:6,3:6,1:2,6:4,6:6"); p.add_argument("--threads", type=int, default=8); p.add_argument("--list", default=""); p.add_argument("--tokens", type=int, default=400)
a = p.parse_args()
t0 = time.time()
say = lambda m: print(f"[{time.time() - t0:6.0f} s] {m}", flush=True)
target, w = GGUFWeights(Path(a.gguf) / "KQuant-Dynamic-Q4_K_XL.gguf"), GGUFWeights(Path(a.gguf) / "dflash-Q4_K_M.gguf", drafter=True)
ids = np.load(a.list) if a.list else dp.short_list(PROD)
M, z = dp.model_from(target.g, w.g, ids, config().mask_token_id, 0.0625), dp.Scales()
q = np.load(Path(a.transcripts) / f"{a.text}.npz")
text = np.concatenate((q["prompt"], q["generated"]))[:a.tokens]
h = np.load(Path(a.transcripts) / f"{a.text}.features.npy", mmap_mode="r")[:a.tokens].astype(F16)
E = target.embedding(text)
E = (E / np.sqrt((E * E).mean(-1, keepdims=True))).astype(F16)
np.seterr(over="raise", invalid="raise")
passes = [tuple(int(v) for v in r.split(":")) for r in a.passes.split(",")]
out = dict(passes=np.array(passes), E=E, h=h, ids=ids)
e = Engine(DraftPlan(PROD, PROD_PLACES), M, z, chunk=26, threads=a.threads)
say(f"weights read, {len(passes)} passes")
P0 = 0
for k, (C, P) in enumerate(passes):
    P0 += C
    for i in range(e.seq, P0 + 1): e.feed(E[i], h[i])
    e.rec = {}
    got = e.run(C, P, P0, P0 - C, P0)
    say(f"pass {k}, context {C}, block {P}, anchor at {P0}: " + ("context only" if not P else f"drafts {got.tolist()}, text {text[P0 + 1:P0 + P].tolist()}"))
    if P: out.update({f"{k}/tokens": got, **{f"{k}/{n}": v for n, v in record(PROD, e.rec).items()}})
np.savez(a.out, **out)
say("done")
