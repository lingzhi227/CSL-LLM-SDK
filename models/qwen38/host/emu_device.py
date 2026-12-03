"""Numpy emulator of the whole engine behind the host device contract (docs/host.md):

    reset()                    GDN conv + recurrent state to zero, cache length 0
    forward(h_bits, position)  bf16 bits [5120] after the embedding -> bf16 bits [5120] after layer 63

Every decoder layer is ref/real_layer.layer_step (the engine's numerics and summation order with the
checkpoint's weights mapped by gen/weights.py): exact head-row RMSNorm, FP8 cell tiles with the
A.reduce / B.reduce orders, the GDN bands (ref.gdn.band_engine) with b / a from the BF16 weights in the
band-row-32 cells (ref.real_layer.gdn_ba_sums), the attention band + core (ref.region_attn), the
LUT SiLU and the 128-group quantizer. Per layer the device keeps what the kernels keep:
  GDN        16 band states in ref.gdn.band_engine's format (conv history hq, hk (3, 128), hv (3, 3, 128)
             of the last 3 bf16 conv inputs; S (3, 128, 128) f32 of the band's value heads)
  attention  the K / V cache (4 groups, positions, 256) as the band's bf16 values; the core reads it as
             f16 (ref.attn.engine_order converts, as csl/attn/cache.csl stores f16)
Every reduction order (A / B reduce, head-row norm, GDN band roots, attention band and core) is the
region plan's (`plan`, a gen/mlp.py SlicePlan; default ref.real_layer.production_plan(), the production
region program with centre roots); `--emu-plan PLAN.json` in host/generate.py picks another.
The cell tiles are prepared once (`prepare`, ~400 MB per layer of input-major codes, ref/cell_tiles.py)
and memory mapped. `trace` (optional) records every layer's [mixer output, MLP output, layer output]
at every position (bf16 bits, (64, 3, 5120), as host/ref_device.py's trace). `layer(l, h, t)` runs one
layer on a given input (teacher forcing with a reference trace).
`versions = R` (streamed verify, docs/mtp.md §4.3): the device keeps the GDN state after each of the last R
positions, as the wafer's state ring does, so `forward(h, p)` may also go back to any p with
position − R < p <= position (a rollback after a rejected draft). Attention needs nothing: slot p is
rewritten by the position that comes back to p, and position p reads slots 0 .. p only.

    python3 -m host.emu_device prepare --model MODEL --cache DIR        # once (~25 GB)
    python3 -m host.generate --device emu --emu-cache DIR ...          # the host loop with this device
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gen import weights as Wt
from host.checkpoint import Checkpoint
from host.config import ModelConfig
from host.numerics import bf16_to_f32, f32_to_bf16
from ref import real_layer as RL
from ref.cell_tiles import CellTiles

F32 = np.float32


def layer_kinds(cfg):
    return ["g" if t == "linear_attention" else "a" for t in cfg.layer_types]


def zero_band_state():
    """One key-head band's state before the first token (ref.gdn.band_engine format)."""
    kw, nh = Wt.KW - 1, 3
    return dict(hq=np.zeros((kw, Wt.KD), F32), hk=np.zeros((kw, Wt.KD), F32), hv=np.zeros((nh, kw, Wt.VD), F32),
                S=np.zeros((nh, Wt.KD, Wt.VD), F32))


class EmuDevice:
    def __init__(self, model_dir, cache_dir, capacity=4096, trace=False, plan=None, n_layers=None, versions=0,
                 fold=False):
        """n_layers (optional): run only the first n decoder layers (test vectors of a region; forward
        then returns h after layer n-1, not a model output). versions: GDN state ring size (0: none).
        fold: the folded RMSNorm numerics (ref.real_layer; an experiment, not built in CSL)."""
        self.versions, self.fold = versions, fold
        self.plan = plan or RL.production_plan()
        if self.plan.attn is not None:                                       # the plan's cache grid
            capacity = min(capacity, self.plan.attn.capacity)
        self.cfg = ModelConfig.load(model_dir)
        self.ckpt = Checkpoint(model_dir)
        self.kinds = layer_kinds(self.cfg)[:n_layers]
        self.capacity = capacity
        cache = Path(cache_dir)
        self.layers, self.tiles = [], []
        for l, kind in enumerate(self.kinds):
            self.layers.append(Wt.layer_dict(self.ckpt, l))                 # memory maps (norms, band params)
            self.tiles.append(dict(mixer=CellTiles.load(kind, cache / f"L{l:02d}" / kind),
                                   m=CellTiles.load("m", cache / f"L{l:02d}" / "m")))
        self.trace = {} if trace else None
        self.layer_seconds = np.zeros(len(self.kinds))
        self.reset()

    def reset(self):
        self.state = []
        for kind in self.kinds:
            if kind == "g":
                self.state.append(dict(bands=[zero_band_state() for _ in range(Wt.NK)]))
            else:
                self.state.append(dict(K=np.zeros((Wt.NKV, self.capacity, Wt.HD), F32),
                                       V=np.zeros((Wt.NKV, self.capacity, Wt.HD), F32)))
        self.position = 0
        self.ring = {}                                  # p -> [GDN layer bands after position p] (versions > 0)
        if self.trace is not None:
            self.trace.clear()

    def layer(self, l, h, position, ln2_ref=None):
        """One decoder layer at `position`; updates the layer's state. Returns layer_step's values."""
        kind, st = self.kinds[l], self.state[l]
        o = RL.layer_step(h, self.layers[l], kind, st, t=position, tiles=self.tiles[l], ln2_ref=ln2_ref,
                          plan=self.plan, fold=self.fold)
        aux = o["mixer.aux"]
        if kind == "g":
            st["bands"] = [e["final"] for e in aux["bands"]]
        else:
            for gq, e in enumerate(aux["groups"]):
                st["K"][gq, position], st["V"][gq, position] = e["K"][position], e["V"][position]
        return o

    def rewind(self, position):
        """Go back to `position` (the next forward computes it again): the GDN states after position − 1 from
        the ring (zero at 0). Needs versions and position − 1 >= self.position − versions."""
        assert self.versions and self.position - self.versions < position <= self.position, \
            (position, self.position, self.versions)
        for l, kind in enumerate(self.kinds):
            if kind == "g":
                self.state[l]["bands"] = (self.ring[position - 1][l] if position > 0
                                          else [zero_band_state() for _ in range(Wt.NK)])
        self.position = position

    def snapshot(self):
        """The conversation state as plain arrays (a resumable long run, tests/check_streamed.py): the GDN
        band states, the version ring, the K/V slots below the position (later slots are rewritten before
        any read), the position."""
        n = self.position
        state = [dict(bands=st["bands"]) if "bands" in st else dict(K=st["K"][:, :n].copy(), V=st["V"][:, :n].copy())
                 for st in self.state]
        return dict(position=n, versions=self.versions, ring=dict(self.ring), state=state)

    def restore(self, snap):
        """Continue from a snapshot (of a device with the same layers; a ring the device does not keep is
        dropped)."""
        self.reset()
        n = self.position = snap["position"]
        for st, sv in zip(self.state, snap["state"]):
            if "bands" in st:
                st["bands"] = sv["bands"]
            else:
                st["K"][:, :n], st["V"][:, :n] = sv["K"], sv["V"]
        if self.versions:
            self.ring = {p: v for p, v in snap["ring"].items() if p > n - 1 - self.versions}
            if n > 0:                                   # a snapshot of a device without versions
                self.ring.setdefault(n - 1, {l: st["bands"] for l, st in enumerate(self.state) if "bands" in st})

    def forward(self, h_bits, position):
        if self.versions and position < self.position:
            self.rewind(position)
        assert position == self.position, (position, self.position)
        assert position < self.capacity, "attention cache capacity"
        h = bf16_to_f32(h_bits)
        rows = []
        for l in range(len(self.kinds)):
            t0 = time.monotonic()
            o = self.layer(l, h, position)
            h = o["out"]
            self.layer_seconds[l] += time.monotonic() - t0
            if not np.isfinite(h).all():
                raise ValueError(f"non-finite hidden state after layer {l} at position {position}")
            if self.trace is not None:
                rows.append(np.stack([f32_to_bf16(o[k]) for k in ("mixer.out", "mlp.out", "out")]))
        if self.trace is not None:
            self.trace[position] = np.stack(rows)
        if self.versions:                               # ring slot p mod R (older entries are dropped)
            self.ring[position] = {l: st["bands"] for l, st in enumerate(self.state) if "bands" in st}
            self.ring.pop(position - self.versions, None)
        self.position += 1
        return f32_to_bf16(h)


# ---------------------------------------------------------------- one-time preparation
def prepare_layer(model_dir, cache_dir, l):
    cfg = ModelConfig.load(model_dir)
    lay = Wt.layer_dict(Checkpoint(model_dir), l)
    kind = layer_kinds(cfg)[l]
    out = Path(cache_dir) / f"L{l:02d}"
    t0 = time.monotonic()
    for k in (kind, "m"):
        if (out / k / "s_b.npy").exists():
            continue
        tmp = out / (k + ".tmp")
        CellTiles.from_tiles(k, Wt.block_tiles(k, lay)).save(tmp)
        tmp.rename(out / k)
    return l, time.monotonic() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--layers", default=None, help="comma list (default all)")
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    n = ModelConfig.load(a.model).layers
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(n))
    a.cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for l, s in ex.map(prepare_layer, [a.model] * len(layers), [a.cache] * len(layers), layers):
            print(json.dumps(dict(layer=l, seconds=round(s, 1))), flush=True)


if __name__ == "__main__":
    main()
