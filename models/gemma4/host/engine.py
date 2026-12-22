"""The whole model on the wafer as the serving layer sees it (framework/serve/session.py, `Engine interface`): turns of the resident conversation."""
import json
import time
from pathlib import Path

import numpy as np

from models.gemma4.config import G
from models.gemma4.host import table
from models.gemma4.host.device import P_MAX, Device, Wafer

CLOCK = 749e6                                                          # Hz, of the CS-3's PEs
LAST = 28, 29                                                          # the layers whose keys and values the drafter reads: window, full
LOG = 2048                                                             # tokens of the driver's log (gen/strip.py LMAX)


def open_wafer(artifact, plan_dir, data, model, q4, mode="hw", threads=8, note=lambda m: None):
    """A loaded Wafer. data: directory of tools/pack_wafer.py, with drafter.npz of tools/pack_drafter.py."""
    from models.gemma4.gen.wafer import plan_from_json
    from models.gemma4.ref.checkpoint import Checkpoint, Q4
    plan = plan_from_json(json.loads((Path(plan_dir) / "plan.json").read_text()))
    codes, ck = Q4(q4), Checkpoint(model)
    note("waiting for a CS-3 and loading the program")
    dev = Device(artifact, mode, threads)
    try:
        w = Wafer(dev, plan)

        def region(r):
            note(f"loading weights, region {r + 1} of {len(plan.regions)}")
            return np.load(Path(data) / f"r{r:02}.npz")
        w.load(region)
        note("loading the vocabulary")
        w.load_strip(lambda lo, hi: table.rows(codes, lo, hi), ck.f32("norm.weight"))
        if plan.strip.draft:
            from models.gemma4.host.drafter import Packed
            note("loading the drafter")
            w.load_drafter(Packed(Path(data) / "drafter.npz").for_target(*(float(ck.f32(f"layers.{l}.self_attn.k_norm.weight")[0]) for l in LAST)))
        dev.launch("f_init", 0)
    except BaseException:
        dev.stop()
        raise
    return w


class Engine:
    has_checkpoint = True

    def __init__(self, wafer: Wafer, guesses=13):
        self.w, self.dev, self.s, self.most = wafer, wafer.dev, wafer.strip, guesses
        self.max_positions = min([p.full[0] * p.full[1] for p in wafer.plan.regions if p.full] or [1 << 18])
        self.guesses = (0, 0)

    # (f_init reaches every PE: csl/driver.csl, csl/wcache.csl, csl/wsoftmax.csl)
    def new_conversation(self): self.dev.launch("f_init", 1)
    def checkpoint(self): self.dev.launch("f_init", 2)
    def restore(self): self.dev.launch("f_init", 3)

    def _wait(self, pause=0.002):
        while True:
            c = self.s.counters()
            if c[2]: return c
            time.sleep(pause)

    def feed(self, ids):
        """Read ids, no answer: turns of one result each, which is dropped. Returns the cycles from the start to the last result."""
        cycles = 0
        for k in range(0, len(ids), P_MAX):
            self.s.start_turn(ids[k:k + P_MAX], 1, guesses=0)
            c = self._wait()
            cycles += int((int(self.s.read_log(1)[0, 1]) - int(c[3])) & 0xFFFFFFFF)
        return cycles

    def room(self, position):
        """Guesses that fit behind a token at this position: they enter one after the other, at the pace of the slowest region, the one with a full layer and a long cache."""
        slow = 35e3 + 110.0 * position / 234
        return min(self.most, max(0, int((10 * 31e3 + 5 * slow + 25e3) / slow) - 2))

    def turn(self, ids, max_new, stops, on_tokens=None, cancelled=None):
        """Read ids and generate. Returns (tokens, their time stamps, cycles from the start to the first token)."""
        head = (len(ids) - 1) // P_MAX * P_MAX
        before = self.feed(ids[:head]) if head else 0
        at = int(self.s.counters()[7]) + len(ids) - head               # position of the first token generated
        self.s.start_turn(ids[head:], max_new, stops, self.room(at))
        out, cut = [], False
        while True:
            c = self.s.counters()
            n = int(c[1])
            if n > len(out):
                g = self.s.read_log(min(n, LOG))                       # a ring: read while it fills
                new = [g[i % LOG] for i in range(len(out), n)]
                out += new
                if on_tokens: on_tokens([int(v[0]) for v in new])
            if c[2] and len(out) >= int(c[1]): break
            if not cut and cancelled and cancelled(): cut = True; self.s.end_soon()
            if n == len(out): time.sleep(0.003)
        self.guesses = (int(c[4]), int(c[5]))
        g = np.array(out, np.uint32).reshape(-1, 2)
        return [int(v) for v in g[:, 0]], g[:, 1].astype(np.int64), before + int((int(g[0, 1]) - int(c[3])) & 0xFFFFFFFF)


EOS = G.eos
