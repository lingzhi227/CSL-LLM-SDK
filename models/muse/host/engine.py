"""The token loop as the host sees it (csl/driver.csl): loading, turns of prompt and answer, positions to return to, results."""
import json
import time
from pathlib import Path

import numpy as np

from framework.gen.emit import Place
from models.muse.gen.front import GMAX, LMAX, PMAX
from models.muse.gen.shape import REGIONS, is_global
from models.muse.host.device import F32, U32, Device, Region, log
from models.muse.host.draft import load_packed
from models.muse.host.loader import load_region
from models.muse.host.pool import configure
from models.muse.ref.pool_engine import Fill

FILL = Path(__file__).resolve().parents[1] / "plan" / "fill.json"     # how the pools take positions (plan/fill_plan.py): run-time data


LEAD = 40000                                                                   # cycles before region 0 is free at which a guess goes in (csl/driver.csl, pace); measured with wafer-hw-009, docs/design.md section 8


class Overrun(RuntimeError):
    """The host read the log too late: tokens are lost. The turn goes on."""


class Engine:
    """plan: gen/wafer.WaferPlan. load() puts the real model on the wafer; a test loads self.regions and load_embedding itself."""

    def __init__(self, dev: Device, plan):
        self.dev, self.plan, self.f = dev, plan, plan.front
        self.regions = [Region(dev, p, at=at) for p, at in zip(plan.regions, plan.at)]
        self.fr = Region(dev, plan.regions[0], at=plan.fat())                  # the strip: local coordinates, mirrored as region 0
        self.known = 0

    def load(self, packed, note=log, fill=FILL):
        """The whole model, ready for the first turn. packed: host/loader.Packed, note(text): progress, fill: the fill plan of the pools (plan/fill_plan.py)"""
        for r, (rg, pool) in enumerate(zip(self.regions, self.plan.pools)):
            note(f"loading weights, region {r + 1} of {len(self.regions)}")
            load_region(rg, packed, r)
        self.load_embedding(np.load(packed.d / "emb.npy", mmap_mode="r"))
        if self.plan.draft:
            note("loading weights, drafter")
            load_packed(self.dev, self.plan.drafter, packed.d)
        self.fill(fill, packed.z)

    def fill(self, file, z):
        """How positions are spread over the pools' pages (plan/fill_plan.py), data only. Empties the caches: the conversation starts at position 0"""
        fills = json.loads(Path(file).read_text())
        for r, (rg, pool) in enumerate(zip(self.regions, self.plan.pools)):
            if not pool: continue
            f = fills[str(self.plan.rows[r])]
            configure(rg, pool, Fill("".join("g" if is_global(l) else "w" for l in range(*REGIONS[r][:2])), f["segs"], f["ring"], f["win"]), z)
        self.init(0)

    def load_embedding(self, words):
        """words [H, NE, NT * 10] u16 (gen/pack.embedding_words)"""
        f = self.f
        for y, n, i in self.fr.ys:
            for a in range(0, n, 16): self.fr.put("w", words[i + a:i + min(a + 16, n)], 1, y + a, f.NE, min(16, n - a))
        lo = (np.arange(f.NE) * f.NT).astype(U32)
        c = np.stack([lo, np.zeros_like(lo)], 1)
        for y, n, i in self.fr.ys: self.fr.put("ctl", np.broadcast_to(c[None], (n, f.NE, 2)), 1, y, f.NE, n)
        log("embedding uploaded")

    def put(self, sym, data): self.fr.put(sym, np.asarray(data, U32).reshape(1, 1, -1), self.f.XD, self.f.YC, 1, 1)
    def get(self, sym, n, dtype=U32): return self.fr.get(sym, self.f.XD, self.f.YC, 1, 1, n, dtype)[0, 0]

    def init(self, op):
        """0 start, 1 new conversation, 2 remember this position, 3 go back to it. Every PE has run it when this returns (a blocking launch returns earlier, and data does not wait for launches)"""
        self.dev.launch("f_init", op)
        self.fence()
        self.get("cnt", 8)

    def fence(self):
        """One word back from every PE of the band rows and pools: they have all run the launch before. The PEs without work among them have the symbol too (csl/fence.csl): one that has not would halt
        (simulator: FATAL hcf). One transfer per region: single reads of the slices took 0.14 s together."""
        for p, rg in zip(self.plan.pools, self.regions):
            if p is None: continue
            rg.get("ctl", 0, self.plan.RH, p.shape.groups * p.PG, p.height, 1, U32)

    def turn(self, prompt, max_new, stop=(), guesses=GMAX, poll=0.02, timeout=600.0, on_tokens=None, cancelled=None, draft=None):
        """One turn. Returns (tokens, logits 2^EH f32, time stamps, cnt); the conversation then has cnt[6] + cnt[0] positions.
        on_tokens(ids) gets new tokens as they come. cancelled() is asked at every poll: once it is true the turn ends with its next token, behind the whole prompt if that is still being read.
        draft: (tokens of a block, positions that the drafter's context holds[, lead]), ctl[6] to ctl[8] of the driver (docs/drafter.md section 9); a block of 0: lookup guesses; without a lead: LEAD; a lead of 0:
        the program's own. None: the words are not written (a program without a drafter may not have them), so it is as it was, off after loading."""
        prompt = [int(t) for t in prompt]
        assert 0 < len(prompt) <= PMAX and len(stop) <= 3
        self.put("prompt", prompt)
        ctl = [len(prompt), max_new, *(list(stop) + [0xFFFFFFFF] * 3)[:3], guesses]
        if draft is not None:
            if not getattr(self.plan, "draft", None): raise ValueError("this program has no drafter")
            ctl += [int(v) for v in (*draft, LEAD)[:3]]
        self.put("ctl", ctl)
        self.dev.launch("f_run")
        out, t0, last = [], time.monotonic(), (-1, time.monotonic())
        while True:
            c = self.get("cnt", 8)
            g = int(c[1])
            if g > len(out) and (c[2] or on_tokens or g - len(out) >= LMAX // 2): self._read(out, g, on_tokens)
            if c[2]:
                c = self.get("cnt", 8)                                         # (the words are not read at one time: read again after `done`)
                self._read(out, int(c[1]), on_tokens)
                break
            if cancelled and cancelled():
                self.put("ctl", [ctl[0], 1, *ctl[2:]])                         # (if the turn ends by itself meanwhile: the next one writes ctl anew)
                cancelled = None
            now = time.monotonic()
            if (g, int(c[0])) != last[0]: last = ((g, int(c[0])), now)
            if now - last[1] > timeout: raise RuntimeError(f"stall: no new result for {timeout:.0f} s, cnt {c.tolist()}")
            time.sleep(poll)
        a = np.array(out, U32).reshape(-1, 4)
        return a[:, 0].astype(int).tolist(), a[:, 2].copy().view(F32), a[:, 1].astype(np.int64), c

    def generate(self, prompt, max_new, **kw):
        """A prompt of any length: all but its last part are read in turns of one token that nobody needs (it is not fed).
        Cancelled between two parts: no tokens, the rest of the prompt is not read (how far it came: cnt, see turn)"""
        prompt, cancelled = list(prompt), kw.get("cancelled")
        while len(prompt) > PMAX:
            *_, c = self.turn(prompt[:PMAX], 1, guesses=0, draft=kw.get("draft"))                # (the drafter's context grows with the prompt)
            if cancelled and cancelled(): return [], np.zeros(0, F32), np.zeros(0, np.int64), c
            prompt = prompt[PMAX:]
        return self.turn(prompt, max_new, **kw)

    def _read(self, out, g, on_tokens=None):
        n = len(out)
        if g - n > LMAX: raise Overrun(f"{g - n} tokens since the last look at the log")
        while len(out) < g:
            ring = self.get("log", 4 * LMAX).reshape(LMAX, 4)
            assert g - len(out) <= LMAX, "the log was overrun"
            for k in range(len(out), g): out.append(ring[k % LMAX].copy())
        if g > n:
            if int(self.get("cnt", 8)[1]) - n > LMAX: raise Overrun("the log was written over while it was read")          # (the host paused between the count and the ring: some entries may be later tokens)
            if on_tokens: on_tokens([int(x[0]) for x in out[n:]])
