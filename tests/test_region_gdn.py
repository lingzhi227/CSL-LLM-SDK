#!/usr/bin/env cs_python
"""Region test (simulator / CS-3): GDN, attention and MLP blocks on one region at small scale,
W = 16 (hidden 256), H = 34 (one GDN key-head band: 24 v/z, 8 q/k, b/a, spare row), P = 1;
with attention layers ('a', e.g. kinds gmgmgmam) H = 136 (4 GDN bands = 1 KV group).

    python3 gen/mlp.py --W 16 --H 34 --gdn gm --compile --sdk ~/cerebras/sdk/2.10.1
    cs_python tests/test_region_gdn.py --plan csl/mlp/build/w16h34l2p1-tree-gdngm/plan.json   # from this directory
    python3 gen/mlp.py --W 16 --H 136 --gdn gmgmgmam --compile --channels 16 --out debug/full
    cs_python tests/test_region_gdn.py --plan debug/full/plan.json --passes 3 --pos 40

Attention layers: the paged KV pools (gen/kv_pool.py; f16 or FP8 by the plan's attn_kv) start with
random bf16 K, V for positions < --pos (attn_t0, uploaded page by page); pass k runs position pos + k
(the device advances its own counter), appends k, v, and the reference carries the caches across passes
like the GDN state. Checked bit for bit (region 0): the cache slot appended in every pass (f16 values or
FP8 codes + E8M0 scales) and, in the last pass, the attention band records (q/k after norm and RoPE, the
packet segments, sigmoid, o*sigmoid, FP8 operands, scales, landed words, tree totals and maxima); the
attention output itself is checked through o*sigmoid and the final h.

Block 0 = input_layernorm + GDN mixer + residual, block 1 = post_attention_layernorm + MLP +
residual (MLP on rows 0..31, the last two rows send zero packets). Checks bit for bit against
ref/region_gdn.region_order: block 0's A input (heads) and in-projection row sums (row ends), the
band's quantized out-projection operands and scales (v/z band PEs), block 0's column sums, and
the final h. Prints one JSON verdict (and writes it beside the plan).

Wafer plans (gen/wafer.py): one region per INPS entry, the reference chained over the regions.
A host-mediated program runs region by region (WaferDevice.region_pass); an on-fabric hand-off
program (gen/wafer.py --handoff, docs/region-handoff.md) runs one launch per pass (wafer_pass) and the
test reads every region's final h from its heads' y; the hand-off cycles come from the heads'
hand-off stats (csl/mlp/head.csl ST_HO).

With the closed token loop (gen/wafer.py --embed): a synthetic embedding table (one row per head token)
and a 3-id prompt; pass k raises the corner's budget to k + 1 and launches, so every pass's h and token
can be read; the reference feeds the prompt, then its own head token, through the table rows.
Region pipelining (gen/wafer.py --pipeline, docs/pipeline.md): --loop-window W sets the run-time window of the
--loop-once turns (1: the unpipelined protocol on the same program) and --loop-window-reset W2 the window of the
conversation run again after --loop-reset, so one simulation compares the two schedules: the second
conversation's tokens must equal the first's, and the final state (read after it) must equal the reference.

With the vocabulary head (gen/wafer.py --handoff --head, docs/lmhead.md §7): synthetic model.norm and
lm_head rows at the region's hidden size (ref.lmhead.make_inputs); after every pass the test reads the
token (1 word at the head's corner) and the head's logits, and checks both bit for bit against
ref.lmhead.engine_order (= host/vocab.Head(order="engine") at this geometry) on the chained reference's
final h of the last region.

Memcpy-free cells (gen/mlp.py --mcfree): region_uploads loads the cells through their heads; the barrier
and the stats skip the cells (they cannot be read: cell stage durations are null).

GDN state versions (streamed verify, docs/mtp.md §4.3; plans with gen/mlp.py --mtp-k K): `--positions`
gives the position of every pass (e.g. 40-44,42-45,43-46: rollbacks). A pass is stale if
a later pass runs its position or an earlier one again (the positions after a rejected draft), else it is
verified. Stale passes get random inputs, verified ones the position's true input. The host writes the tag
source's ctl (the head next to the corner, gen/ptag.py) where the position does not follow the previous one.
Checked bit for bit: every
pass's h against ref/region_gdn.region_order on ref.gdn.BandVersions (the device's versions, stale slots
included), every verified pass's h against the plain run (positions in order, true inputs: drafted ==
plain), and at the end region 0's whole state rings (S versions, q/k and v conv input rings).
Device results first: after the device part, everything the checks read is saved to <plan dir>/device-<mode>.pkl
before the reference starts, so a long host reference can run elsewhere: `--no-ref` (save, then exit) on the
CS-3, then `--compare-only <plan dir>/device-hw.pkl` (same plan, seed, positions; no SDK needed) on a free node.
Attention layers with rollbacks (docs/mtp.md §7.4): the band takes the pass's position from the tag (its tree
root), the KV pool from the packet's tag word; the reference attends at the scheduled position over the cache
as written so far (stale slots until a verified pass rewrites them), the plain run over the verified ones.

The MTP draft layer (a gen/wafer.py --mtp program, docs/integrated-build.md §4.4; `--loop-verify 0`): the drafts
come from the MTP region through the corner's draft chain (§4.2), so the issue sequence depends on timing and the
checks replay the device's own sequence on the reference (mtp_checks): every output against RefLoop in issue order;
one MTP step per issued token in issue order on ref/mtp_engine (synthetic mtp.* tensors, the window's slots) with
e = its embedding row and g = the vocabulary pass the corner names (prompt k: the region output before it, k = 0
the conversation's latest; a certain token: the region output that produced it; a draft: the MTP output that
produced it, normed with the head's second gain); every issued draft equal to the reference MTP's; the emitted ids
(the last pass at each verified position) against the plain greedy run. Acceptance per pass is logged.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen import attn_band as AB_  # noqa: E402
from gen.mlp import layer_words as kind_words, plan_from_json  # noqa: E402
from ref import attn as RA  # noqa: E402
from ref.gdn import NH, NSEG, SEG, BandVersions, _gate_tab, _silu_tab, make_band_inputs  # noqa: E402
from ref.region_gdn import region_order  # noqa: E402
from gen.weights import pack_ba, pack_words, scale_bits  # noqa: E402
from host.region_uploads import head_row, region_uploads  # noqa: E402
from host.wafer_device import WaferDevice  # noqa: E402
from ref.silu_table import build_table  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--plan", required=True)
p.add_argument("--mode", choices=["sim", "hw"], default="sim")
p.add_argument("--artifact", help="hw: compiled artifact (tar.gz)")
p.add_argument("--seed", type=int, default=5)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--no-barrier", action="store_true", help="f_run only (faster in the simulator; block 0 then includes launch skew)")
p.add_argument("--no-ref", action="store_true",
               help="skip the host reference (full size): save the outputs to <plan dir>/result-region-gdn.npz")
p.add_argument("--warmup", type=int, default=8, help="GDN warm-up steps of the initial band state (ref.gdn)")
p.add_argument("--passes", type=int, default=1,
               help="positions run one after another (one f_run each, new h, GDN state and K/V carried)")
p.add_argument("--pos", type=int, default=40, help="attention: position of the first pass (cached: 0 .. pos-1)")
p.add_argument("--band-stress",
               help="a gen/mlp.py --band-stress build, P-groups: 'seed=S;max=M[;p=F]'. Before every f_run each delay "
                    "field of every band PE (v/z 6, q/k 5, b/a 3, state 4), row end (2) and the tag's source (1) is 0, or "
                    "with probability F (default 0.5) uniform in 1..M (16-cycle units), from numpy default_rng([S, "
                    "group]): a failure replays exactly from the seed (docs/dataflow.md §11)")
p.add_argument("--loop-once", action="store_true",
               help="closed loop: one f_run for all passes (host/wafer_device.run_closed); only the last pass is read")
p.add_argument("--loop-eos", type=int, help="with --loop-once: the EOS id the corner stops at")
p.add_argument("--loop-prompt", type=int, default=3, help="closed loop: prompt ids (longer than the ring: streamed)")
p.add_argument("--loop-ring", help="closed loop: run-time prompt ring and log ring sizes R,M (default: the build's)")
p.add_argument("--loop-reset", action="store_true",
               help="closed loop (--loop-once): then a new conversation on the loaded program "
                    "(WaferDevice.reset_conversation) and the same turns again, whose tokens must equal the first run's")
p.add_argument("--loop-window", type=int,
               help="closed loop, region-pipelined program: the run-time window of the turns (1: unpipelined)")
p.add_argument("--loop-window-reset", type=int,
               help="with --loop-reset: the window of the conversation after the reset (A/B on one program)")
p.add_argument("--loop-more", type=int, default=2, help="closed loop, turns after the first: new ids per turn")
p.add_argument("--stress",
               help="a gen/mlp.py --stress build, closed loop (--loop-once): per turn of the first conversation, debug "
                    "delays separated by ';', each a comma list of c=CYCLES (the corner, before each token), rRp=U / "
                    "rRs=U (region R's heads: U x 16 cycles at each pass start / before each hand-off send), nogate=1 "
                    "(the gates let every pass through); e.g. 'nogate=1,r1p=200;c=3000'. After a reset: none.")
p.add_argument("--loop-verify", type=int, choices=[0, 1, 2],
               help="MTP verify, step 1 (gen/wafer.py --verify K, P-group MLP-only regions; docs/pipeline.md §7): one "
                    "turn of the prompt, then decode with K drafts per pass from the corner's draft ring in this mode "
                    "(0 all right, 1 pass i gets i mod (K + 1) right, 2 all wrong) until --loop-limit tokens. Checked: "
                    "every position's output against the reference for its input id, the corner's whole issue "
                    "sequence (ids and tags) against a host model of it (ref/verdict.py), the emitted ids against "
                    "the plain greedy run")
p.add_argument("--loop-limit", type=int, default=12, help="--loop-verify: tokens to emit (the first included)")
p.add_argument("--loop-poison", type=int,
               help="--loop-verify on a --self-check build: the prompt id at this index gets a NaN embedding row; the "
                    "corner must stop that turn at its output (ERR_NAN) and emit nothing (docs/pipeline.md §7.3)")
p.add_argument("--loop-turns", type=int, default=1,
               help="with --loop-once: turns of one conversation (each next prompt: the last token + 2 new ids)")
p.add_argument("--positions", help="GDN state versions: the position of every pass, comma list of p or a-b "
                                   "(default: --passes positions from --pos)")
p.add_argument("--compare-only", metavar="PKL", help="no device: the reference and the checks on saved device results "
                                                     "(device-<mode>.pkl of a run with the same plan and arguments)")
a = p.parse_args()


def parse_positions(spec):
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


PG = int(json.loads(Path(a.plan).read_text()).get("P", 1))   # P-groups: positions per f_run (gen/mlp.py --positions with --mtp-k)
SCHED = parse_positions(a.positions) if a.positions else list(range(a.pos, a.pos + a.passes * PG))
a.passes = len(SCHED)                         # from here on a "pass" is a position; the device runs PG per f_run
assert PG == 1 or (len(SCHED) % PG == 0 and all(SCHED[g + i] == SCHED[g] + i for g in range(0, len(SCHED), PG)
                                                for i in range(PG))), "P-groups: groups of consecutive positions"
# a pass is verified unless a later pass runs its position or an earlier one (then it was stale)
VERIFIED = [all(q > p_ for q in SCHED[k + 1:]) for k, p_ in enumerate(SCHED)]
REWINDS = any(q != p_ + 1 for p_, q in zip(SCHED, SCHED[1:]))


def POS(k):
    """The position of pass k (beyond the schedule, as the closed loop's later turns: consecutive)."""
    return SCHED[k] if k < len(SCHED) else SCHED[-1] + k - len(SCHED) + 1
plan_json = json.loads(Path(a.plan).read_text())
plan = plan_from_json(plan_json)
MTP_K = plan.mtp_k                            # streamed verify (gen/mlp.py --mtp-k): None = off
VER = MTP_K is not None                       # the band keeps state versions and conv rings (csl/gdn/*_ver.csl)
W, H, L, XR, YH = plan.W, plan.H, plan.L, plan.XR, plan.YH
BANDS = plan.band is not None                # MLP-only regions (e.g. the stress shape, docs/pipeline.md): no GDN band
XB, Y0 = (plan.band.XB, plan.band.Y0) if BANDS else (None, None)
blk0 = plan.band.blocks[0] if BANDS else None
C, R = (blk0.C, blk0.R) if BANDS else (0, 0)
out_dir = Path(a.plan).parent / "out"
T0 = time.monotonic()


def log(msg):
    print(f"[{time.monotonic() - T0:8.1f} s] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- inputs
def make_inputs(seed):
    rng = np.random.default_rng(seed)

    def codes(shape):
        c = rng.integers(0, 256, shape, dtype=np.uint8)
        return np.where((c & 127) == 127, c - 1, c).astype(np.uint8)

    def bf16(v):
        return (np.asarray(v, np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)

    HD, FD = 16 * W, 32 * H
    layers = []
    for kind in plan.kinds:
        wg = codes((FD, HD))
        wu = codes((FD, HD)) if kind == "m" else None      # mixer layers: gate half only
        wd = codes((HD, FD if kind == "m" else 16 * H))
        used_a = np.zeros(FD, bool)                 # in-projection / gate rows that exist
        used_b = np.zeros(wd.shape[1], bool)        # out-projection / down inputs that exist
        if kind == "g":                             # GDN: 32 outputs per row (b/a: BF16, below); 16 B inputs
            for y in range(H):
                b = y % BAND_H
                n = 32 if b < 3 * 8 + NSEG else 0
                used_a[32 * y:32 * y + n] = True
                if b < 3 * 8:
                    used_b[16 * y:16 * y + 16] = True          # 16 inputs per v/z row end
        elif kind == "a":                           # attention: 32 outputs per band row; 16 B inputs per q/gate row
            for y in range(H):
                b = y % AGR
                used_a[32 * y:32 * y + 32] = b < ABR
                used_b[16 * y:16 * y + 16] = b < ABR and AROLES[b]["kind"] in (AB_.KIND_Q, AB_.KIND_G)
        else:                                       # MLP on the whole 128-groups of rows
            used_a[:32 * plan.mlp_rows] = True
            used_b[:32 * plan.mlp_rows] = True
            wu[~used_a] = 0
        wg[~used_a] = 0
        wd[:, ~used_b] = 0
        sc = lambda *s: bf16(rng.uniform(5e-4, 5e-3, s))                  # noqa: E731  BF16, as the checkpoint
        ly = dict(wg=wg, wu=wu, wd=wd, sg=sc(H, W), su=sc(H, W), sd=sc(W, H))
        if kind == "g":                             # in_proj_b / in_proj_a rows of every band: BF16
            ly["w_ba"] = bf16(rng.normal(0.0, 0.05, (H // BAND_H, 2 * NH, HD)))
        layers.append(ly)
    w = bf16(rng.normal(0.0, 0.1, (L, HD)))
    w1 = (np.float32(1.0) + w).astype(np.float32)
    h0 = bf16(rng.standard_normal(HD))
    bands = []
    for g in range(plan.kinds.count("g")):                # every GDN layer and band: own parameters, state
        bl = []
        for kb in range(NB):
            band = make_band_inputs(1, seed + 31 * g + 7 * kb, warmup=a.warmup)
            band.pop("sums")
            bl.append(band)
        bands.append(bl)
    attn = []                                     # [attention layer][KV group]: ref.region_attn's `at`
    for la in range(NAL):                         # q/k norm gains (one per layer, as region_arrays), cache
        w1a = np.zeros((ABR, 32), np.float32)
        for b, r in enumerate(AROLES):
            if r["kind"] in (AB_.KIND_Q, AB_.KIND_K):
                w1a[b] = (np.float32(1.0) + bf16(rng.normal(0.0, 0.2, 32))).astype(np.float32)
        gl = []
        for gq in range(NKV):
            K, V = np.zeros((ACAP, 256), np.float32), np.zeros((ACAP, 256), np.float32)
            K[:a.pos] = bf16(rng.standard_normal((a.pos, 256)))
            V[:a.pos] = bf16(rng.standard_normal((a.pos, 256)))
            gl.append(dict(w1=w1a, K=K, V=V, inv_freq=INV_FREQ, t=a.pos))
        attn.append(gl)
    return dict(h0=h0, w1=w1, layers=layers, bands=bands, attn=attn)


BAND_H = 34
NB = H // BAND_H                              # GDN key-head bands
# attention area (gen/region_attn.AttnArea): KV groups of AGR rows (band rows 0 .. ABR-1), each with a paged
# KV pool of RG pages (ANR positions each) beside the band (gen/kv_pool.py)
NAL = plan.kinds.count("a")                   # attention layers = attention steps per pass
if NAL:
    from gen.region_attn import BAND_ROWS as ABR, GROUP_ROWS as AGR, rope_constants  # noqa: E402
    from ref import rope as RP  # noqa: E402
    AR = plan.attn
    from gen import kv_pool as KP_  # noqa: E402
    from ref import kv_pages as RK_  # noqa: E402
    NKV, XA, ANR, RG, ANP = H // AGR, plan.XA, AR.NR, AR.R, AR.pool.NP
    ACAP, AHALVES, ADIMS = AR.capacity, AR.cache_halves(), AR.pool.col_dims
    ALW = KP_.layer_words(AR.kv, ANR)                 # u16 words per layer on a cache PE
    GNR = [AR.group_band(g_).pool.NR for g_ in range(len(AR.ys))]                 # per KV group (far pools: NR 132)
    GLW = [KP_.layer_words(AR.kv, n_) for n_ in GNR]
    AROLES = [AB_.band_role(dict(root=AR.band.root - AR.band.Y0, start_eq=0), b) for b in range(ABR)]
    assert 0 < a.pos and max(SCHED) < ACAP, f"positions up to {max(SCHED)}: the grid holds {ACAP}"
    assert SCHED[0] == a.pos and (not REWINDS or plan.attn.band.tag_c is not None), \
        "attention layers: positions from --pos; rollbacks need the tagged attention area (gen/mlp.py --mtp-k K)"
    ANV = plan.attn.band.NV                       # band tree slots (streamed verify: + the position, last)
    assert rope_constants() == {k: float(getattr(RP, k.upper())) for k in rope_constants()}, "RoPE constants"
    try:                                      # the model's rotary frequencies (any f32 vector would do here)
        from gen.weights import rotary_inv_freq
        INV_FREQ = rotary_inv_freq()
    except (OSError, ValueError):
        INV_FREQ = (np.float32(1.0) / (np.float32(1e7) ** (np.arange(0, 64, 2).astype(np.float32) / 64))).astype(np.float32)
# contiguous runs of heads/cells (x) and row ends (y): (first coordinate, count, first block index)
X_RUNS = [(0, W, 0)] if XR == W else [(0, XR, 0), (XR + 1 + plan.SW, W - XR, XR)]
Y_RUNS = [(1, H, 0)] if YH == 0 else [(0, YH, 0), (YH + 1, H - YH, YH)]
REGION_X = [(0, XR + 1)] + ([(XR + 1 + plan.SW, W - XR)] if XR < W else [])
# wafer plans (gen/wafer.py): NR regions, each with its own layers; the host hands h on
WAFER = plan_json.get("wafer")
NRG = WAFER["NR"] if WAFER else 1
ORIGINS = list(zip(WAFER["OX"], WAFER["OY"])) if WAFER else [(0, 0)]
OX0, OY0 = ORIGINS[0]                                 # region 0's origin (its reads below)
HANDOFF = (WAFER or {}).get("handoff") or None       # on-fabric hand-off program (plan of gen/handoff.py)
HEAD = (WAFER or {}).get("head") or None             # the vocabulary head (gen/wafer.py --head)
EMBED = (WAFER or {}).get("embed") or None           # the closed token loop (gen/wafer.py --embed)
ST_HO = 8 + L                                        # csl/mlp/head.csl: hand-off stats
INPS = [make_inputs(a.seed + 101 * ri) for ri in range(NRG)]
inp = INPS[0]


def layer_words(d, kind):
    """Cell words (gen/weights.pack_words, the one packer of the cell format) and block scales
    [gate | half 0, up | half 1, down] of one layer."""
    words = pack_words("m" if kind == "m" else "g", d["wg"], d.get("wu"), d["wd"], H=H, W=W)
    if kind == "g":                                  # b/a rows: BF16 weights in the A-tile slot
        for kb in range(H // BAND_H):
            words[BAND_H * kb + 32, :, :256] = pack_ba(d["w_ba"][kb])
    scales = np.stack([d["sg"], d["su"], d["sd"].T], axis=2).astype(np.float32)
    return words.astype(np.uint32), scales


NVZ = NH * 8
NG = len(inp["bands"])                        # GDN layers = band steps (P = 1)
BSTRESS = None
if a.band_stress:                             # run-time delays (gen/mlp.py --band-stress; docs/dataflow.md §11)
    BSTRESS = {"p": 0.5}
    BSTRESS.update({k: float(v) if k == "p" else int(v) for k, v in (kv.split("=") for kv in a.band_stress.split(";") if kv)})
    assert {"seed", "max"} <= set(BSTRESS) and 1 <= BSTRESS["max"] < 1 << 16, BSTRESS
    assert plan_json.get("band_stress"), "--band-stress needs a gen/mlp.py --band-stress build"
# delay fields per program (csl/gdn/region_*_ver.csl, region_ba.csl DBG; csl/mlp/rowend.csl DBG; head.csl TAG_DLY)
BS_FIELDS = dict(vz=6, qk=5, ba=3, st=4, re=2, ab=7, pool=6)


def band_stress_delays(g):
    """The delay fields of f_run group g: {kind: (..., fields) uint32}, seeded by (seed, g)."""
    rng = np.random.default_rng([BSTRESS["seed"], g])
    def draw(*shape):
        v = rng.integers(1, BSTRESS["max"] + 1, size=shape)
        return np.where(rng.random(shape) < BSTRESS["p"], v, 0).astype(np.uint32)
    NBND = len(plan.band.ys)
    out = dict(vz=draw(NBND, NVZ, BS_FIELDS["vz"]), qk=draw(NBND, NSEG, BS_FIELDS["qk"]),
               ba=draw(NBND, 1, BS_FIELDS["ba"]), st=draw(NBND, NVZ, C, BS_FIELDS["st"]),
               re=draw(sum(ny for _, ny, _ in Y_RUNS), BS_FIELDS["re"]), tag=draw(1)[0])
    if NAL:                                   # attention bands (7 fields) and their pools (cache 6; softmax reads 3)
        out["ab"] = draw(len(AR.ys), ABR, BS_FIELDS["ab"])
        out["pool"] = [[draw(gy, KP_.WB, BS_FIELDS["pool"]) for _, _, gy in band_stress_pool_rects(g)]
                       for g in range(len(AR.ys))]
    return out


def band_stress_pool_rects(g):
    """(x, y, rows) of KV group g's pool strips, region coordinates: sub-pool 0 beside the band, then the far ones."""
    return [(XA + 1, AR.ys[g], RG)] + [(xs, y0, gy) for xs, y0, gy, _ in AR.far_rects(g)]


def band_stress_words(f):
    """Delay fields (..., n) -> the 4 pkts words (..., 4): field i in word i // 2, low half first."""
    f = np.concatenate([f, np.zeros(f.shape[:-1] + (8 - f.shape[-1],), np.uint32)], -1)
    return (f[..., 0::2] | (f[..., 1::2] << 16)).astype(np.uint32)
WTOT = sum(kind_words(k) for k in plan.kinds)


def pack_region(inp):
    """One region's inputs in gen/weights.region_arrays' layout (host/region_uploads.py uploads them)."""
    packed = [layer_words(d, k) for d, k in zip(inp["layers"], plan.kinds)]
    weights = np.concatenate([w.astype(np.uint16) for w, _ in packed], axis=2)    # u16: full size is GBs
    scales = np.concatenate([s for _, s in packed], axis=2)
    del packed
    assert weights.shape[2] == WTOT
    weights = np.concatenate([weights, scale_bits(scales)], axis=2)       # cells: words, then BF16 scales
    head_w1 = inp["w1"].reshape(L, W, 16).transpose(1, 0, 2).reshape(W, L * 16)
    vz_cw = np.zeros((NB, NVZ, NG, 4, 16), np.float32)
    vz_hist = np.zeros((NB, NVZ, NG, 4, 16), np.float32)
    qk_cw = np.zeros((NB, NSEG, NG, 4, 2 * SEG), np.float32)
    qk_hist = np.zeros((NB, NSEG, NG, 4, 2 * SEG), np.float32)
    ba_par = np.zeros((NB, NG, 2 * NH), np.float32)
    S_in = np.zeros((NB, NVZ, C, NG, 128), np.float32)
    w_in = np.zeros((NB, NVZ, C, NG), np.float32)
    for g, kb, b in [(g, kb, b) for g, bl in enumerate(inp["bands"]) for kb, b in enumerate(bl)]:
        for y in range(NVZ):
            hh, r = divmod(y, 8)
            ch = slice(16 * r, 16 * (r + 1))
            vz_cw[kb, y, g] = b["cw_v"][hh][:, ch]
            vz_hist[kb, y, g, :3] = b["hv"][hh][:, ch]
        for i in range(NSEG):
            ch = slice(SEG * i, SEG * (i + 1))
            qk_cw[kb, i, g, :, :SEG], qk_cw[kb, i, g, :, SEG:] = b["cw_k"][:, ch], b["cw_q"][:, ch]
            qk_hist[kb, i, g, :3, :SEG], qk_hist[kb, i, g, :3, SEG:] = b["hk"][:, ch], b["hq"][:, ch]
        ba_par[kb, g] = np.concatenate([b["A_log"], b["dt_bias"]])
        S_in[kb, :, :, g] = np.concatenate([b["S"][h].T.reshape(R, C, 128) for h in range(NH)], 0)
        w_in[kb, :, :, g] = np.tile(b["weight"].reshape(R, C), (NH, 1))
    out = dict(cells=weights, head_w1=head_w1, gdn_vz_cw=vz_cw, gdn_vz_hist=vz_hist, gdn_qk_cw=qk_cw,
               gdn_qk_hist=qk_hist, gdn_ba_par=ba_par, gdn_S=S_in, gdn_w_in=w_in,
               **({"gdn_t0": SCHED[0]} if VER else {}))
    if NAL:                                   # attention, in region_arrays' layout + the cached prefix
        inv = np.zeros((ABR, 16), np.float32)
        for b, r in enumerate(AROLES):
            if r["rope"]:
                inv[b] = INV_FREQ[16 * r["slice"]:16 * r["slice"] + 16]
        out.update(attn_w1=np.stack([inp["attn"][la][0]["w1"] for la in range(NAL)]), attn_inv=np.stack([inv] * NAL),
                   attn_K=np.stack([[at["K"] for at in gl] for gl in inp["attn"]]),
                   attn_V=np.stack([[at["V"] for at in gl] for gl in inp["attn"]]), attn_t0=a.pos)
    return out


PACKS = [pack_region(i) for i in INPS]
if HEAD:                                             # synthetic model.norm and lm_head at this hidden size
    from gen import lmhead as LMH
    from ref import lmhead as RLH
    HPLAN = LMH.plan_from_spec(HEAD["spec"])
    assert HPLAN.g.D == 16 * W, (HPLAN.g.D, W)
    _, HEAD_NORM, HEAD_TABLE, _ = RLH.make_inputs(HPLAN.g, 1, a.seed + 7)
if EMBED:                                            # a synthetic embedding table (one row per head token) and prompt
    _rng_e = np.random.default_rng(a.seed + 9)
    EMB_TABLE = RLH.bits(RLH.bf16_rne(_rng_e.normal(0, 0.02, (HPLAN.g.V, 16 * W)).astype(np.float32)))
    PROMPT = [int(t) for t in _rng_e.choice(HPLAN.g.V, min(a.loop_prompt, a.passes), replace=False)]
    PROMPT_MORE = [[int(t) for t in _rng_e.choice(HPLAN.g.V, a.loop_more, replace=False)] for _ in range(a.loop_turns - 1)]
    if a.loop_poison is not None:                   # a NaN row (bf16 0x7FC0) for that prompt id (the reference never runs it)
        EMB_TABLE = EMB_TABLE.copy()
        EMB_TABLE[PROMPT[a.loop_poison]] = 0x7FC0
    assert a.passes >= len(PROMPT), "the closed loop runs the prompt first"
    assert a.loop_turns == 1 or a.loop_once or a.loop_verify is not None, "turns: --loop-once or --loop-verify"
# pass k > 0 starts from a new h (as the next position's embedding would); the band state carries
_rng_h = np.random.default_rng(a.seed + 1000)
_rand_h = lambda: (_rng_h.standard_normal(16 * W).astype(np.float32).view(np.uint32) & 0xFFFF0000).view(np.float32)  # noqa: E731
if a.positions:                               # a schedule: the verified input of every position (the plain run's)
    H_TRUE = {SCHED[0]: inp["h0"]}
    for _p in sorted(set(SCHED))[1:]:
        H_TRUE[_p] = _rand_h()
    H0S = [H_TRUE[p_] if v else _rand_h() for p_, v in zip(SCHED, VERIFIED)]   # stale passes: other inputs
else:
    H0S = [inp["h0"]] + [_rand_h() for _ in range(a.passes * a.loop_turns - 1)]
NV_, NC_ = (plan.band.NV, plan.band.NC) if BANDS else (1, 0)
if REWINDS:
    assert VER, "rollbacks: a streamed-verify plan (gen/mlp.py --mtp-k K)"
    assert not EMBED, "the closed loop feeds its own tokens"
    top = SCHED[0] - 1
    for p_ in SCHED:                          # a rollback to p needs the state of p - 1 still in the ring
        assert top - (p_ - 1) <= MTP_K, f"position {p_} after {top}: more than k = {MTP_K} stale positions"
        top = max(top, p_)

log("inputs packed")

MTPW = (WAFER or {}).get("mtp") or None              # the MTP draft layer (gen/wafer.py --mtp)
if MTPW:
    from gen import mtp as MTPG
    from ref import mtp_engine as MTE
    MPLAN = MTPG.plan_from_json(json.loads((Path(__file__).resolve().parents[1] / MTPW["build"] / "plan.json")
                                           .read_text()))
    assert HEAD and EMBED and MPLAN.dims.D == 16 * W, (MPLAN.dims, W)
    MTP_T = MTE.synthetic_tensors(MPLAN.dims, a.seed + 13)     # mtp.*: its own synthetic layer (norm: the 2nd gain)


STRESS_SPECS = []                               # --stress, per turn (run() fills it)


class RefLoop:
    """The reference in the device's order for the verify loop: the output id of input id t at position p. GDN
    regions keep their band state in versions (ref.gdn.BandVersions, k + 1 slots, from t0 = the first position),
    so a rollback is a step at an earlier p; attention layers keep K / V with slot = position (a stale slot is
    rewritten before any read: the mask comes from p); MLP-only regions have no state (p is ignored)."""

    def __init__(self, t0):
        self.v = ([[[BandVersions(MTP_K, b, t0) for b in bl] for bl in i["bands"]] for i in INPS]
                  if BANDS else None)
        self.a = [[[dict(at) for at in gl] for gl in i["attn"]] for i in INPS] if NAL else None
        self.cache = {}

    def step(self, p, t):
        if self.v is None and self.a is None and t in self.cache:
            return self.cache[t]
        from gen.weights import lmhead_tiles
        h = (EMB_TABLE[t].astype(np.uint32) << np.uint32(16)).view(np.float32)
        for ri in range(NRG):
            inp_ = dict(INPS[ri], h0=h)
            if self.v is not None:
                inp_["bands"] = [[dict(b, **r.band_state(p)) for b, r in zip(bl, rl)]
                                 for bl, rl in zip(INPS[ri]["bands"], self.v[ri])]
            if self.a is not None:
                inp_["attn"] = [[dict(at, t=p) for at in gl] for gl in self.a[ri]]
            h, blks = region_order(inp_, plan)
            if self.a is not None:
                for la, blk in enumerate([bb for bb, kd in zip(blks, plan.kinds) if kd == "a"]):
                    for gq, e in enumerate(blk["attn"]):
                        self.a[ri][la][gq] = dict(self.a[ri][la][gq], K=e["K_after"], V=e["V_after"])
            if self.v is not None:
                for gi, blk in enumerate([bb for bb, kd in zip(blks, plan.kinds) if kd == "g"]):
                    for kb, e in enumerate(blk["band"]):
                        self.v[ri][gi][kb].store(p, e["final"])
        tiles = self.cache.setdefault("tiles", lmhead_tiles(HPLAN.g, HEAD_TABLE))
        hb = (np.ascontiguousarray(np.asarray(h, np.float32)).view(np.uint32)[None] >> np.uint32(16)).astype(np.uint16)
        _, tk, n = RLH.engine_order(HPLAN, tiles, hb, HEAD_NORM)
        o = int(tk[0])
        self.n = RLH.bits(n[0, :HPLAN.g.D])        # the vocabulary pass's normed hidden (bf16 bits): the MTP's g
        if self.v is None and self.a is None:
            self.cache[t] = o
        return o


def verify_model(prompt, p0, limit, ring, mode, k, step):
    """The corner's VERIFY behaviour (csl/lmhead/corner.csl) on the reference (step(p, t): the output id of id t at
    position p, in issue order): every issued position as [input id, tag, output id], the emitted ids, and the
    position whose output was emitted last. Outputs come back in issue order, so that order does not depend on
    timing."""
    from collections import deque
    from ref import verdict as V
    PG, PB, FB = k + 1, 1 << 17, 1 << 18
    NG = int(HEAD["loop"].get("group", PG))           # positions per region pass (1: region-paced)
    vd, q, out, emitted, vpass, q_last = V.Verdict(k, eos=(), max_new=limit), deque(), [], [], [0], [None]
    pos = p0
    for t in prompt:
        q.append((t, PB | pos))
        pos += 1
    last_pp = pos - 1
    while len(q) % NG:
        q.append((prompt[-1], FB | pos))
        pos += 1

    def act(acts, p_out):
        cert = None
        for a_ in acts:
            if a_[0] == "issue":
                q.append((a_[2], a_[1]))
                if not a_[1] & V.DRAFT_BIT:
                    cert = a_[1]
            elif a_[0] == "emit":
                emitted.append(a_[1])
                q_last[0] = p_out
            elif a_[0] == "end":
                vpass[0] += 1
        if cert is not None:
            for j in range(1, PG):
                qp = V.tag_p(cert) + j
                d = ring[qp % len(ring)]
                if not (mode == 0 or (mode == 1 and j <= vpass[0] % PG)):
                    d = 1 if d == 0 else d - 1
                for a_ in vd.draft(V.tag(qp, V.tag_pass(cert), True), d):
                    if a_[0] == "issue":
                        q.append((a_[2], a_[1]))
    while q:
        t, tg = q.popleft()
        o = step(V.tag_p(tg), t)
        out.append([t, tg, o])
        if tg & PB:
            if V.tag_p(tg) == last_pp:
                emitted.append(o)
                q_last[0] = last_pp
                act(vd.start(last_pp, o), last_pp)
        elif not tg & FB:
            act(vd.main(tg, o), V.tag_p(tg))
    return out, emitted, q_last[0]


class MtpRef:
    """The MTP draft layer on the reference: one ref/mtp_engine step per issued token (KV in the window's slots,
    position = the token's), its output through the vocabulary head with the second gain (mtp.norm)."""

    def __init__(self):
        from gen.weights import lmhead_tiles
        self.eng = MTE.MtpEngine(MPLAN, MTP_T)
        self.kv = self.eng.new_cache()
        self.tiles = lmhead_tiles(HPLAN.g, HEAD_TABLE)

    def step(self, tok, g_bits, t):
        """(draft id, m bits) of the step on (embedding row of tok, g) at position t."""
        y = np.asarray(self.eng.step(EMB_TABLE[tok], g_bits, t, self.kv)["y_bits"], np.uint16)
        _, tk, m = RLH.engine_order(HPLAN, self.tiles, y[None], MTP_T["norm"])
        return int(tk[0]), RLH.bits(m[0, :HPLAN.g.D])


def mtp_checks(ent, prompt, p0, plain, emitted, model_ref, mref, conv):
    """A device turn of a --mtp program (entries [input id, tag, output id, TSC] in issue order) replayed on the
    reference (module docstring): outputs, MTP steps, drafts, emitted ids, acceptance. conv: the conversation so far
    ({"last_n": the latest region output's g, None before the first}), updated."""
    from ref import verdict as V
    PB = 1 << 17                                    # csl/lmhead/corner.csl PROMPT_BIT (FILL_BIT 1 << 18: P > 1 only)
    n_of, m_of, d_of, last_at = [], {}, {}, {}
    outs_wrong, drafts_wrong, drafts, k_prompt = 0, 0, 0, 0
    for i, (x, tg, o, _) in enumerate(ent):
        p = V.tag_p(tg)
        outs_wrong += int(o != model_ref.step(p, x))
        n_of.append(model_ref.n)
        if tg & PB:                                 # a prompt token: a KV-only step
            if k_prompt == 0:                       # the conversation's latest region output (the first: its own)
                g = conv["last_n"] if conv["last_n"] is not None else model_ref.n
            else:
                g = n_of[last_at[p - 1]]
            k_prompt += 1
            mref.step(x, g, p & 0xFFFF)
        else:
            j = last_at[p - 1]                      # the token issued at p - 1 just before: what produced this one
            if tg & V.DRAFT_BIT:
                drafts += 1
                drafts_wrong += int(x != d_of[j])
                g = m_of[j]
            else:
                g = n_of[j]
            d_of[i], m_of[i] = mref.step(x, g, p & 0xFFFF)
        last_at[p] = i
    conv["last_n"] = n_of[-1] if n_of else conv["last_n"]
    from host.mtp_log import turn_acceptance            # the one derivation of the passes (host/session.py too)
    acc = turn_acceptance(ent, p0, len(prompt), emitted, HEAD["loop"]["verify"])
    emit = acc["emitted_ids"]
    last_pp = p0 + len(prompt) - 1
    chain_ok = all(ent[last_at[last_pp + k]][0] == emit[k - 1] for k in range(1, len(emit)))
    return dict(outputs_wrong=outs_wrong, drafts=drafts, drafts_wrong=drafts_wrong, emitted_ids=emit,
                emitted_vs_plain=int(emit != plain[:len(emit)]) + int(len(emit) != emitted) + int(not chain_ok),
                passes=len(acc["passes"]), accepted=[ps["accepted"] for ps in acc["passes"]], hist=acc["hist"],
                tokens_per_pass=acc["tokens_per_pass"], E=acc["E"], last_verified=acc["last_verified"])


def verify_turn(dev, apply_stress=None):
    """--loop-verify: per turn (--loop-turns; the next turn's prompt: the last emitted id, then --loop-more new ids,
    at the position after the last verified one; --stress: turn t's delays): the plain greedy run on the reference
    (the draft ring; GDN regions: from the conversation's verified state), the corner's model, one device turn, the
    checks."""
    import copy
    k = HEAD["loop"]["verify"]
    DR = min(HEAD["loop"]["draft_max"], 32)
    turns, p0, model_ref, prompt = [], (a.pos if VER else 0), None, PROMPT
    model_ref = RefLoop(p0)
    mref, conv = (MtpRef(), dict(last_n=None)) if MTPW else (None, None)

    def e_chain_errors():
        """Region 0's heads' stats[ST_E_ERR] summed (the e chain: sends that found two waiting; cumulative over the
        turns, must stay 0); None without an MTP on the wafer."""
        if not (WAFER or {}).get("mtp"):
            return None
        st_e = 8 + L + 5 + (1 if plan_json.get("stress") else 0)   # csl/mlp/head.csl ST_E_ERR (no profile)
        return sum(int(np.asarray(dev.d2h("stats", OX0 + x0, OY0 + YH, nx, 1, st_e + 1)).reshape(nx, -1)[:, st_e].sum())
                   for x0, nx, _ in head_row(plan).x_runs)

    def partial(turns):                           # each turn's result as it ends
        (Path(a.plan).parent / f"result-verify-{a.mode}.partial.json").write_text(
            json.dumps(dict(k=k, mode=a.loop_verify, turns=turns), indent=1) + "\n")

    for t_ in range(a.loop_turns):
        if t_ > 0:
            prompt = [turns[-1]["emitted_ids"][-1]] + PROMPT_MORE[t_ - 1]
        if STRESS_SPECS and apply_stress is not None:
            apply_stress(STRESS_SPECS[min(t_, len(STRESS_SPECS) - 1)])
        plain_ref = copy.deepcopy(model_ref)      # the conversation's state so far (verified positions)
        n = p0 + len(prompt) - 1                  # the prompt's last position
        for i, t in enumerate(prompt):
            tok = plain_ref.step(p0 + i, t)
        plain = []
        for j in range(a.loop_limit + k + 1):
            plain.append(tok)
            tok = plain_ref.step(n + 1 + j, tok)
        if MTPW:                                  # the drafts come from the MTP region (§4.2)
            r_ = dev.run_verify(prompt, p0, a.loop_limit, [0], 0, stall_s=7200.0 if a.mode == "sim" else 120.0)
            res = dict(turn=t_, p0=p0, prompt=len(prompt), positions=len(r_["entries"]), emitted=r_["emitted"],
                       error=r_["error"], host_s=r_["host_s"], entries=r_["entries"],
                       **mtp_checks(r_["entries"], prompt, p0, plain, r_["emitted"], model_ref, mref, conv))
            n_l = 4 + 4 * int(HEAD["loop"]["maxp"]) + 2       # csl/lmhead/corner.csl lrec (VERIFY, TWO)
            res["mtp_passes"] = int(dev.d2h("lrec", *dev.corner(), 1, 1, n_l)[0, 0][n_l - 2])   # LREC_MTP: MTP outputs
            seen_p, res["reruns"] = set(), 0
            for e_ in r_["entries"]:                           # positions issued again (after a rejection)
                q_ = e_[1] & 0x1FFFF
                res["reruns"] += int(q_ in seen_p)
                seen_p.add(q_)
            res["stress"] = STRESS_SPECS[min(t_, len(STRESS_SPECS) - 1)] if STRESS_SPECS else None
            res["e_err"] = e_chain_errors()
            res["passed"] = (not r_["error"] and res["outputs_wrong"] == 0 and res["drafts_wrong"] == 0
                             and res["emitted_vs_plain"] == 0 and not res["e_err"])
            log(f"verify turn {t_} (MTP): {'ok' if res['passed'] else 'FAILED'} ({res['positions']} positions, "
                f"{r_['emitted']} emitted, {res['outputs_wrong']} outputs wrong, {res['drafts']} drafts, "
                f"{res['drafts_wrong']} wrong; passes {res['passes']}, accepted {res['accepted']}, E {res['E']}; "
                f"MTP outputs {res['mtp_passes']}, positions run again {res['reruns']}, e-chain errors {res['e_err']})")
            turns.append(res)
            partial(turns)
            p0 = res["last_verified"] + 1
            continue
        assert len(prompt) + len(plain) <= DR, "the draft ring holds the turn's positions"
        ring = [0] * DR
        for i, v in enumerate(plain):
            ring[(n + 1 + i) % DR] = v
        model, m_emit, q_last = verify_model(prompt, p0, a.loop_limit, ring, a.loop_verify, k, model_ref.step)
        log(f"verify turn {t_}: model {len(model)} positions, {len(m_emit)} emitted; device turn at {p0}")
        r_ = dev.run_verify(prompt, p0, a.loop_limit, ring, a.loop_verify,
                            stall_s=7200.0 if a.mode == "sim" else 120.0)
        ent = r_["entries"]
        e_err = e_chain_errors()                    # the e chain (region 0's heads): sends that found two waiting
        if a.loop_poison is not None and t_ == 0:     # fail-stop: the poisoned position's output is ERR_NAN
            bad = p0 + a.loop_poison
            first_err = next((i for i, e in enumerate(ent) if e[2] == 0xFFFFFFFE), None)
            res = dict(turn=t_, p0=p0, poisoned_position=bad, positions=len(ent), emitted=r_["emitted"],
                       error=r_["error"], first_error=None if first_err is None else ent[first_err][1] & 0x1FFFF,
                       entries=ent, host_s=r_["host_s"])
            res["passed"] = bool(r_["error"]) and res["first_error"] == bad and r_["emitted"] == 0
            log(f"verify turn {t_} (poisoned at {bad}): {'ok' if res['passed'] else 'FAILED'} (error {r_['error']}, "
                f"first ERR_NAN at {res['first_error']}, emitted {r_['emitted']})")
            turns.append(res)
            break
        wrong_out = sum(int(e[2] != m[2]) for e, m in zip(ent, model))
        seq_diff = int(len(ent) != len(model)) + sum(int(e[0] != m[0] or e[1] != m[1]) for e, m in zip(ent, model))
        res = dict(turn=t_, p0=p0, prompt=len(prompt), positions=len(ent), emitted=r_["emitted"],
                   model_positions=len(model), outputs_wrong=wrong_out, issue_sequence_diff=seq_diff,
                   emitted_vs_plain=int(m_emit != plain[:len(m_emit)]) + int(r_["emitted"] != len(m_emit)),
                   stress=STRESS_SPECS[min(t_, len(STRESS_SPECS) - 1)] if STRESS_SPECS else None,
                   cycles=[int(v) for v in np.diff([e[3] for e in ent]) % (1 << 32)], host_s=r_["host_s"],
                   entries=ent, emitted_ids=m_emit, last_verified=q_last)
        res["e_err"] = e_err
        res["passed"] = wrong_out == 0 and seq_diff == 0 and res["emitted_vs_plain"] == 0 and not e_err
        log(f"verify turn {t_}: {'ok' if res['passed'] else 'FAILED'} ({len(ent)} positions, {r_['emitted']} emitted, "
            f"{wrong_out} outputs wrong, issue sequence diff {seq_diff}, e-chain errors {e_err})")
        turns.append(res)
        partial(turns)
        p0 = q_last + 1
    return dict(verify=dict(k=k, mode=a.loop_verify, limit=a.loop_limit, turns=turns,
                            passed=all(t_["passed"] for t_ in turns)))


def run(r, DT, ORD):
    kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False)

    def d2h(sym, x0, y0, w, h, n, bits=32):
        buf = np.zeros(w * h * n, np.uint32)
        r.memcpy_d2h(buf, r.get_id(sym), x0, y0, w, h, n,
                     data_type=DT.MEMCPY_32BIT if bits == 32 else DT.MEMCPY_16BIT, **kw)
        return buf.reshape(h, w, n) if bits == 32 else (buf & 0xFFFF).reshape(h, w, n)

    dev = WaferDevice(r, DT, ORD, origins=ORIGINS, heads=head_row(plan), log=log, handoff=HANDOFF, head=HEAD,
                      embed=EMBED, mtp=MTPW)
    if a.loop_ring:                                 # smaller rings at run time (the build's are the maxima)
        dev.ring_override = tuple(int(v) for v in a.loop_ring.split(","))
    dev.stress = bool(plan_json.get("stress"))       # the stall report then compares the heads' pass counts

    def apply_stress(spec):
        """The debug delays of one turn (--stress): every region's heads get [hand-off counts, start, send, nogate]
        in their 16-bit weights (csl/mlp/head.csl DBG), the corner its token delay in x."""
        kv = dict(item.split("=") for item in spec.split(",") if item) if spec else {}
        for r, (ox, oy) in enumerate(ORIGINS):
            cnt = np.asarray(HANDOFF["counts"][r], np.uint32).reshape(-1, 2)
            extra = [int(kv.get(f"r{r}p", 0)), int(kv.get(f"r{r}s", 0)), int(kv.get("nogate", 0))]
            words = np.concatenate([cnt, np.tile(np.asarray(extra, np.uint32), (len(cnt), 1))], axis=1)
            for x0, nx, j0 in head_row(plan).x_runs:
                dev.h2d("weights", words[j0:j0 + nx], ox + x0, oy + YH, nx, 1, 5, bits=16)
        if getattr(dev, "mtp", None) and MTP_STRESS:  # gen/mtp.py --stress: the MTP heads (MX + 1 .. MX + W, MY) get
            mp_, (mx, my) = dev.mtp_plan, dev.mtp_origin    # [y count, 0, start (m=), send (ms=), 0]
            mw = np.zeros((mp_.W, 5), np.uint32)
            mw[:, 0] = np.asarray(HANDOFF["mtp"]["counts"], np.uint32)
            mw[:, 2], mw[:, 3] = int(kv.get("m", 0)), int(kv.get("ms", 0))
            dev.h2d("weights", mw[None], mx + 1, my, mp_.W, 1, 5, bits=16)
        cx, cy = dev.corner()
        dev.h2d("x", np.asarray([int(kv.get("c", 0))], np.uint32)[None, None], cx, cy, 1, 1, 1)
        log(f"stress: {kv or 'none'}")
    STRESS = a.stress.split(";") if a.stress else []
    MTP_STRESS = bool(getattr(dev, "mtp", None)) and bool(json.loads(
        (Path(__file__).resolve().parents[1] / dev.mtp["build"] / "plan.json").read_text()).get("stress"))   # gen/mtp.py --stress
    STRESS_SPECS[:] = STRESS
    assert not STRESS or dev.stress, "--stress needs a gen/mlp.py --stress build"
    if a.loop_window is not None:                   # region pipelining: the run-time window (docs/pipeline.md)
        assert dev.loop_window() is not None, "--loop-window needs a gen/wafer.py --pipeline program"
        dev.window_override = a.loop_window
    for ri, pk in enumerate(PACKS):
        dev.upload(ri, region_uploads(plan, pk, a.mode))
    if MTPW:                                        # the MTP draft layer (its head gain: the second)
        dev.upload_mtp(MTP_T)
    if HEAD:
        dev.upload_head(HEAD_TABLE, HEAD_NORM, None if a.mode == "sim" else 32,
                        norm2_bits=MTP_T["norm"] if MTPW else None)
    if EMBED:
        dev.upload_embed(EMB_TABLE)
    log("uploaded; launching f_init")
    if os.environ.get("DIAG_FINIT_S"):              # diagnosis (docs/debugging.md): f_init launched, the simulator
        log("DIAG: f_init launched non-blocking")      # left running DIAG_FINIT_S seconds, then stopped (the CTF trace
        r.launch("f_init", nonblock=True)              # of uploads + f_init is flushed by rt.stop())
        time.sleep(float(os.environ["DIAG_FINIT_S"]))
        log("DIAG: stopping")
        return {"diag": True}
    if HANDOFF or not a.no_barrier:
        dev.arm()                                    # f_init: every PE arms its first job / step
        log("f_init returned")
    if not a.no_barrier:
        for ox, oy in ORIGINS:                      # host barrier, every region:
            for x0, nx in REGION_X:                 # region PEs (memcpy-free cells: the head row, row ends),
                if plan.mcfree:
                    d2h("stats", ox + x0, oy + YH, nx, 1, 1)
                else:
                    d2h("stats", ox + x0, oy, nx, H + 1, 1)
            if plan.mcfree:
                d2h("stats", ox + XR, oy, 1, H + 1, 1)
            for kb in range(NB):
                d2h("fts", ox + XB, oy + plan.band.ys[kb], 1, NVZ + NSEG + 1, 1)    # band PEs,
                d2h("ts", ox + XB + 1, oy + plan.band.ys[kb], C, NVZ, 1)           # state PEs,
            log(f"barrier: region at ({ox}, {oy}): heads, row ends and GDN bands read")
            for ya in (AR.ys if NAL else []):
                d2h("ts", ox + XA, oy + ya, 1, ABR, 1)                             # attention band PEs,
                d2h("ts", ox + XA + 1, oy + ya, KP_.WB, RG, 1)                       # KV pools,
            for gq_ in (range(len(AR.ys)) if NAL else []):
                for xs, y0, gy, _ in AR.far_rects(gq_):                              # their far sub-pools
                    d2h("ts", ox + xs, oy + y0, KP_.WB, gy, 1)
    log("barrier passed; launching f_run")
    if a.loop_verify is not None:                   # MTP verify, step 1 (docs/pipeline.md §7)
        assert EMBED and HEAD["loop"].get("verify"), "--loop-verify: a gen/wafer.py --verify program"
        return verify_turn(dev, apply_stress)
    h_passes = []                                   # [pass][region]: the region's final h (u32)
    head_out = dict(token=[], logits=[], fts=[], kts=[])  # [pass]: the vocabulary head's token, logits, records
    akv = []                                        # [pass][group][half]: region 0's cache row of the pass
    npass = a.passes
    forced = [(k, t) for k, t in enumerate(PROMPT)] if EMBED else []   # [(pass, input id)] the host chose
    turns = []                                      # [(first pass, passes, prompt ids)] (--loop-once)
    STALL_S = 7200.0 if a.mode == "sim" else 120.0  # a simulated pass of a 2-region wafer takes minutes
    if EMBED and a.loop_once:                       # each turn from one f_run, at the wafer's own pace
        eos, prompt, k0, logs = [] if a.loop_eos is None else [a.loop_eos], PROMPT, 0, []
        head_out["once"] = []
        for t in range(a.loop_turns):
            if t > 0:                               # the same conversation: the last token, then new ids
                prompt = [logs[-1]] + PROMPT_MORE[t - 1]
                forced += [(k0 + i, v) for i, v in enumerate(prompt)]
            if STRESS:
                apply_stress(STRESS[min(t, len(STRESS) - 1)])
            toks, tsc_, once = dev.run_closed(prompt, a.passes, eos, stall_s=STALL_S)
            turns.append((k0, len(toks), len(prompt)))
            logs += [int(v) for v in toks]
            k0 += len(toks)
            head_out["once"].append(dict(once, passes=len(toks), window=dev.loop_window(), tsc=[int(v) for v in tsc_]))
            log(f"closed loop turn {t}, one f_run: {len(toks)} passes, {once['polls']} log reads, "
                f"{once['refills']} prompt refills")
        npass = k0
        head_out["loop_log"] = logs
        if a.loop_reset:                            # conversation B = A's turns again, from a reset
            dev.plans = [plan] * NRG
            dev.reset_conversation(PACKS)              # the state A started from (the test's, per region)
            if a.loop_window_reset is not None:
                dev.window_override = a.loop_window_reset
            if STRESS:
                apply_stress("")
            again, prompt = [], PROMPT
            head_out["reset_once"] = []
            for t in range(a.loop_turns):
                if t > 0:
                    prompt = [again[-1]] + PROMPT_MORE[t - 1]
                toks, tsc_, once = dev.run_closed(prompt, a.passes, eos, stall_s=STALL_S)
                again += [int(v) for v in toks]
                head_out["reset_once"].append(dict(once, passes=len(toks), window=dev.loop_window(),
                                                   tsc=[int(v) for v in tsc_]))
                log(f"after the reset, turn {t}: {len(toks)} passes (window {dev.loop_window()})")
            head_out["loop_reset"] = again
    if PG > 1:                                      # P-groups: PG positions per f_run (GDN regions, no head)
        assert not (EMBED or HANDOFF), "P-groups: region passes without head or hand-off"
        for k in range(0, npass, PG):
            if k > 0 and POS(k) != POS(k - 1) + 1:  # not the next position: the group's tag at its source
                for ox, oy in ORIGINS:
                    dev.h2d("ctl", np.full((1, 1, 1), POS(k), np.uint32), ox + plan.ptag.x_src, oy + plan.ptag.y_src, 1, 1, 1)
            if BSTRESS is not None:
                d = band_stress_delays(k // PG)
                for ox, oy in ORIGINS:
                    for kb, yb_ in enumerate(plan.band.ys):
                        dev.h2d("pkts", band_stress_words(d["vz"][kb])[:, None], ox + XB, oy + yb_, 1, NVZ, 4)
                        dev.h2d("pkts", band_stress_words(d["qk"][kb])[:, None], ox + XB, oy + yb_ + NVZ, 1, NSEG, 4)
                        dev.h2d("pkts", band_stress_words(d["ba"][kb])[:, None], ox + XB, oy + yb_ + NVZ + NSEG, 1, 1, 4)
                        dev.h2d("pkts", band_stress_words(d["st"][kb]), ox + XB + 1, oy + yb_, C, NVZ, 4)
                    j = 0
                    for y0, ny, _ in Y_RUNS:
                        w = d["re"][j:j + ny]
                        dev.h2d("x", (w[:, 0] | (w[:, 1] << 16)).astype(np.uint32).reshape(ny, 1, 1), ox + XR, oy + y0, 1, ny, 1)
                        j += ny
                    dev.h2d("ctl", np.array([POS(k), d["tag"]], np.uint32).reshape(1, 1, 2),
                            ox + plan.ptag.x_src, oy + plan.ptag.y_src, 1, 1, 2)
                    for g_, ya in enumerate(AR.ys if NAL else []):
                        dev.h2d("fts", band_stress_words(d["ab"][g_])[:, None], ox + XA, oy + ya, 1, ABR, 4)
                        for (xs, y0, gy), f_ in zip(band_stress_pool_rects(g_), d["pool"][g_]):
                            dev.h2d("pkts", band_stress_words(f_), ox + xs, oy + y0, KP_.WB, gy, 4)
                fl_ = [np.asarray(v) for k_, v in d.items() if k_ != "pool"] + [f_ for fs in d.get("pool", []) for f_ in fs]
                log(f"band stress (seed {BSTRESS['seed']}, group {k // PG}): delays set, "
                    f"{sum(int((v > 0).sum()) for v in fl_)} fields > 0, max {max(int(v.max()) for v in fl_)}")
            h = np.concatenate([np.asarray(H0S[k + i], np.float32) for i in range(PG)])
            rows = []
            for ri in range(NRG):
                h = dev.region_pass(ri, h, PG)
                rows.append(h.reshape(PG, -1))
            h_passes += [[r_[i].view(np.uint32) for r_ in rows] for i in range(PG)]
            for i in range(PG if NAL else 0):        # the page holding each position (KVPool.where)
                akv.append([])
                for gq_ in range(len(AR.ys)):
                    xp, yp = AR.page_xy(gq_, AR.group_band(gq_).pool.where(POS(k + i))[0])
                    akv[-1].append([d2h("kv", OX0 + xp + x0 - (XA + 1), OY0 + yp, len(offs), 1, NAL * GLW[gq_] // 2)[0]
                                    for x0, offs in AHALVES])
            log(f"positions {POS(k)} .. {POS(k + PG - 1)}: {NRG} region(s) run, h read")
    for k in range(npass if PG == 1 else 0):
        h = np.asarray(H0S[k], np.float32)          # the position's input h (region 0)
        row = []
        if k > 0 and POS(k) != POS(k - 1) + 1:  # not the next position: the pass's tag at its source
            for ox, oy in ORIGINS:                  # (the head next to the corner, gen/ptag.py)
                dev.h2d("ctl", np.full((1, 1, 1), POS(k), np.uint32), ox + plan.ptag.x_src, oy + plan.ptag.y_src, 1, 1, 1)
        if EMBED and a.loop_once:                   # only the last pass's outputs are still there
            if k < npass - 1:
                h_passes.append(None)
                akv.append(None)
                continue
            row = [dev.heads_y(ri).view(np.uint32) for ri in range(NRG)]
        elif EMBED:                                 # closed loop, one pass at a time: raise the budget, launch
            if k == 0:
                dev.loop_budget(len(PROMPT), 0, PROMPT)
            dev.loop_budget(len(PROMPT), k + 1)
            r.launch("f_run", nonblock=False)
            row = [dev.heads_y(ri).view(np.uint32) for ri in range(NRG)]
        elif HANDOFF:                               # one launch: all regions, h handed on by the heads
            dev.wafer_pass(h)
            row = [dev.heads_y(ri).view(np.uint32) for ri in range(NRG)]
        if HANDOFF:
            if HEAD:                                # the token, then the head's logits and records
                from host import lmhead_uploads as HU  # noqa: E402
                hd = lambda sym, x0, y0, w, h_, n: d2h(sym, HEAD["origin"][0] + x0, HEAD["origin"][1] + y0, w, h_, n)  # noqa: E731
                head_out["token"].append(dev.token())
                head_out["logits"].append(dev.head_logits())
                head_out["fts"].append(HU.read_heads(HPLAN.g, hd, "rec", LMH.N_FTS))
                head_out["kts"].append(hd("rec", HPLAN.g.XR, HPLAN.g.YH, 1, 1, LMH.N_KTS)[0, 0])
        if not HANDOFF:
            for ri in range(NRG):                   # regions in order (csl/lib/runctl.csl)
                h = dev.region_pass(ri, h)
                row.append(h.view(np.uint32))
        h_passes.append(row)
        if NAL:                                     # the page holding this pass's position (KVPool.where)
            akv.append([])
            for gq_ in range(len(AR.ys)):
                xp, yp = AR.page_xy(gq_, AR.group_band(gq_).pool.where(POS(k))[0])
                akv[-1].append([d2h("kv", OX0 + xp + x0 - (XA + 1), OY0 + yp, len(offs), 1, NAL * GLW[gq_] // 2)[0]
                                for x0, offs in AHALVES])
        log(f"pass {k}: {NRG} region(s) run, h read")
    if EMBED and not a.loop_once:                   # the corner's token log of the closed loop
        head_out["loop_log"] = [int(t) for t in dev.loop_log(npass)[0]]
    # every region's head stats of the last pass (hand-off stats included)
    ho_stats = [np.concatenate([d2h("stats", ox + x0, oy + YH, nx, 1, ST_HO + 5)[0] for x0, nx, _ in X_RUNS])
                for ox, oy in ORIGINS] if HANDOFF else None
    # region 0's intermediates of the last pass
    f = np.float32
    yb = plan.band.ys if BANDS else []
    att = {}
    if NAL:                                         # region 0, last pass: band records, owners' o / ob
        att = dict(akv=akv,
                   prec=[d2h("prec", OX0 + XA, OY0 + ya, 1, ABR, NAL * PG * AB_.RECW)[:, 0]
                         .reshape(ABR, NAL, PG, AB_.RECW)[:, :, PG - 1] for ya in AR.ys],      # the last position's
                   bts=[d2h("ts", OX0 + XA, OY0 + ya, 1, ABR, NAL * PG * AB_.N_BTS)[:, 0].astype(np.int64)
                        .reshape(ABR, NAL, PG, AB_.N_BTS)[:, :, PG - 1]
                        for ya in AR.ys])
    return dict(att, npass=npass, forced=forced, turns=turns, h_passes=h_passes, ho_stats=ho_stats, head_out=head_out, head_y=np.concatenate([d2h("y", OX0 + x0, OY0 + YH, nx, 1, 48 * PG)[0] for x0, nx, _ in X_RUNS]),
                end_y=np.concatenate([d2h("y", OX0 + XR, OY0 + y0, 1, ny, 64 * PG)[:, 0] for y0, ny, _ in Y_RUNS]),
                stats=np.concatenate([d2h("stats", OX0 + x0, OY0 + YH, nx, 1, 8)[0] for x0, nx, _ in X_RUNS]),
                cell_stats=None if plan.mcfree else
                np.concatenate([d2h("stats", OX0 + x0, OY0 + y0, nx, ny, 8) for x0, nx, _ in X_RUNS
                                for y0, ny, _ in Y_RUNS][:1] if len(X_RUNS) == 1 else
                               [d2h("stats", OX0 + X_RUNS[0][0], OY0 + Y_RUNS[0][0], X_RUNS[0][1], Y_RUNS[0][1], 8)]),
                end_stats=np.concatenate([d2h("stats", OX0 + XR, OY0 + y0, 1, ny, 8)[:, 0] for y0, ny, _ in Y_RUNS]),
                ends=np.concatenate([d2h("stats", OX0 + x0, OY0 + YH, nx, 1, 8 + L)[0, :, 8:] for x0, nx, _ in X_RUNS]),
                q16=[d2h("q16", OX0 + XB, OY0 + y, 1, NVZ, NG * 16, bits=16)[:, 0].astype(np.uint16)
                     .reshape(NVZ, NG, 16) for y in yb],      # per layer (P-groups: its group's last position)
                scl=[d2h("scl", OX0 + XB, OY0 + y, 1, NVZ, NG)[:, 0].view(f).reshape(NVZ, NG) for y in yb],
                S=[d2h("S", OX0 + XB + 1, OY0 + y, C, NVZ, NG * NV_ * 128).view(f) for y in yb],
                vz_ring=[d2h("cring", OX0 + XB, OY0 + y, 1, NVZ, NG * NC_ * 16, bits=16)[:, 0].reshape(NVZ, NG, NC_, 16)
                         for y in yb] if VER else None,
                qk_ring=[d2h("cring", OX0 + XB, OY0 + y + NVZ, 1, NSEG, NG * NC_ * 32, bits=16)[:, 0].reshape(NSEG, NG, NC_, 32)
                         for y in yb] if VER else None,
                vz_fts=d2h("fts", OX0 + XB, OY0 + Y0, 1, NVZ, NG * 9)[:, 0].astype(np.int64).reshape(NVZ, NG, 9)
                if BANDS else np.zeros((NVZ, 0, 9), np.int64),
                ba_fts=d2h("fts", OX0 + XB, OY0 + Y0 + NVZ + NSEG, 1, 1, 9)[0, 0].astype(np.int64)
                if BANDS else np.zeros(9, np.int64))


if a.compare_only:                            # device results saved by an earlier run (below)
    g = pickle.loads(Path(a.compare_only).read_bytes())
    log(f"device results from {a.compare_only}")
elif a.mode == "hw":
    from cerebras.sdk.client import SdkRuntime  # noqa: E402 pylint: disable=import-error
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder  # noqa: E402 pylint: disable=import-error
    with SdkRuntime(a.artifact, simulator=False, disable_version_check=True) as rt:
        g = run(rt, MemcpyDataType, MemcpyOrder)
else:
    from cerebras.sdk.runtime.sdkruntimepybind import (  # noqa: E402 pylint: disable=import-error,no-name-in-module
        SdkRuntime, MemcpyDataType, MemcpyOrder, SimfabConfig, SdkTarget, get_platform)
    rt = SdkRuntime(str(out_dir), get_platform(None, SimfabConfig(num_threads=a.threads, suppress_trace=not os.environ.get("DIAG_TRACE"),
                                                                  dump_core=False), SdkTarget.WSE3))
    rt.load()
    rt.run()
    try:
        g = run(rt, MemcpyDataType, MemcpyOrder)
    finally:
        rt.stop()
if g.get("diag"):
    sys.exit(0)
if a.loop_verify is not None:                 # the verify turn's checks are done (verify_turn)
    v_ = g["verify"]
    print(json.dumps(dict(v_, turns=[{k_: t_[k_] for k_ in t_ if k_ not in ("entries", "cycles")}
                                     for t_ in v_["turns"]]), indent=1))
    out_json = Path(a.plan).parent / f"result-verify-{a.mode}.json"
    out_json.write_text(json.dumps(v_, indent=1) + "\n")
    log(f"verify: {'PASSED' if v_['passed'] else 'FAILED'} -> {out_json}")
    sys.exit(0 if v_["passed"] else 1)
if not a.compare_only:                        # the device results first: the reference may run elsewhere
    _dev = Path(a.plan).parent / f"device-{a.mode}.pkl"
    _dev.write_bytes(pickle.dumps(dict(g, args=vars(a))))
    log(f"device results saved: {_dev} ({_dev.stat().st_size / 1e6:.1f} MB)")

st = g["stats"].astype(np.int64)             # heads: [0] start (f_run), 8 + b: end of block b
ends = np.concatenate([st[:, :1], g["ends"].astype(np.int64)], axis=1)        # (W, 1 + L)
dur = np.diff(ends, axis=1)                   # per head, per block; block 0 from the head's own start
# heads start one by one (f_run reaches PEs in turn): block 0 from the last head's start is the
# smallest per-head value; later blocks are the same at every head
cyc = dict(blocks=[dict(kind=k, cycles=int(np.min(dur[:, i]) if i == 0 else np.median(dur[:, i])))
                   for i, k in enumerate(plan.kinds)],
           band_quantized_after_sums=[float(np.median(g["vz_fts"][:, t, 8] - g["vz_fts"][:, t, 0])) for t in range(NG)])
es = g["end_stats"].astype(np.int64)
cs = None if g["cell_stats"] is None else g["cell_stats"].astype(np.int64)        # memcpy-free cells: none
med = lambda v: float(np.median(v))                                                  # noqa: E731
cmed = lambda f: None if cs is None else med(f(cs))                                 # noqa: E731
cyc["last_block_stages"] = dict(           # per-PE durations of the last block (its own TSC)
    cell_gate_up_tile=cmed(lambda c: c[..., 5] - c[..., 4]), cell_down_tile=cmed(lambda c: c[..., 7] - c[..., 6]),
    cell_x_to_p_wait=cmed(lambda c: c[..., 6] - c[..., 5]), rowend_silu_mul=med(es[:plan.mlp_rows, 5] - es[:plan.mlp_rows, 4]),
    rowend_quantize=med(es[:plan.mlp_rows, 7] - es[:plan.mlp_rows, 6]),
    head_norm=med(st[:, 7] - st[:, 6]), head_norm_to_quant=med(st[:, 4] - st[:, 7]), head_quantize=med(st[:, 5] - st[:, 4]))
if HANDOFF:      # hand-off cycles of the last pass (docs/region-handoff.md)
    hs = [np.asarray(s, np.int64) for s in g["ho_stats"]]             # per region: (heads, ST_HO + 5)
    pass_cyc = [med(s[:, 2] - s[:, 0]) for s in hs]                    # pass start -> last residual
    cyc["handoff"] = []
    for h in HANDOFF["handoffs"]:
        if h["dst"] == "head" or h["src"] == "embed":     # the head: cyc["head"]; the table: no TSC
            continue
        s, d = hs[h["src"]], hs[h["dst"]]
        ent = HANDOFF["entries"][h["dst"]]
        cyc["handoff"].append(dict(
            h, sync_span=int(d[:, ST_HO + 2].max() - s[:, ST_HO + 3].min()),     # synchronized TSCs (sim)
            sync_tail=int(d[:, ST_HO + 2].max() - s[:, ST_HO + 3].max()),
            entry_stream=[int(d[j, ST_HO + 2] - d[j, ST_HO + 1]) for j in ent][:8],   # same-PE durations
            send_max=int(np.max(s[:, ST_HO + 4] - s[:, ST_HO + 3])),
            sink_wait_med=med(d[:, ST_HO + 2] - d[:, ST_HO]),
            src_wait_med=med(s[:, ST_HO + 2] - s[:, ST_HO]) if h["src"] > 0 else 0.0,
            src_pass_med=pass_cyc[h["src"]]))
    cyc["region_pass"] = pass_cyc
    cyc["f_run_skew"] = [int(s[:, ST_HO].max() - s[:, ST_HO].min()) for s in hs]
    cyc["wafer_pass_sync"] = int(hs[-1][:, 2].max() - hs[0][:, ST_HO].min())   # f_run at region 0 -> last residual
    if HANDOFF.get("ring"):    # ring test: region 0's heads time the whole wafer pass on their own TSC
        s0 = hs[0]
        ring = s0[:, ST_HO + 2] - s0[:, ST_HO + 3]                    # own send start -> ring arrival
        passes_ = [med(s[:, ST_HO + 3] - s[:, ST_HO + 2]) for s in hs[1:]]   # arrival -> send start
        cyc["ring"] = dict(ring_med=med(ring), ring_max=int(ring.max()), passes=passes_,
                           handoffs_sum=med(ring) - sum(passes_), handoffs=len(HANDOFF["handoffs"]))
    # per region and head (head-row order): hand-off stats ST_HO + 0..4 relative to the first f_run in the region
    cyc["handoff_heads"] = [(s[:, ST_HO:ST_HO + 5] - s[:, ST_HO].min()).tolist() for s in hs]
if a.no_ref:
    np.savez(Path(a.plan).parent / "result-region-gdn.npz", seed=a.seed, warmup=a.warmup, plan=json.dumps(plan_json),
             head_y=g["head_y"], end_y=g["end_y"], stats=g["stats"], ends=g["ends"], q16=np.stack(g["q16"]),
             scl=np.stack(g["scl"]), S=np.stack(g["S"]), vz_fts=g["vz_fts"])
    out = dict(plan=plan.tag, seed=a.seed, mode=a.mode, handoff=bool(HANDOFF), exact=None, cycles=cyc)
    print(json.dumps(out, indent=1))
    (Path(a.plan).parent / "result-region-gdn.json").write_text(json.dumps(out, indent=1) + "\n")
    sys.exit(0)

# ---------------------------------------------------------------- compare
u32 = lambda v: np.ascontiguousarray(np.asarray(v, np.float32)).view(np.uint32)      # noqa: E731
states = [[list(bl) for bl in i["bands"]] for i in INPS]      # per region: GDN parameters per layer and band
# per region, GDN layer and band: the state versions as the device keeps them (ref.gdn.BandVersions; streamed
# verify), else None: today's band carries its state from pass to pass (in `states`)
rings = [[[BandVersions(MTP_K, b, SCHED[0]) for b in bl] for bl in i["bands"]] for i in INPS] if VER else None


def bands_at(ri, p_, rg):
    """The band inputs of region ri's GDN layers for a step at position p_: parameters + versioned state."""
    if rg is None:
        return states[ri]
    return [[dict(b, **r.band_state(p_)) for b, r in zip(bl, rl)] for bl, rl in zip(states[ri], rg[ri])]


def store_bands(ri, p_, rg, blks):
    for gi, blk in enumerate([bb for bb, kd in zip(blks, plan.kinds) if kd == "g"]):
        for kb, e in enumerate(blk["band"]):
            if rg is None:
                states[ri][gi][kb] = dict(states[ri][gi][kb], **e["final"])
            else:
                rg[ri][gi][kb].store(p_, e["final"])


plain_h = {}                                  # the plain run (positions in order, true inputs): [position][region]

def store_attn(ri, st, blks):
    """The caches after a pass (slot = position: a stale pass's entries stay until rewritten)."""
    for la, blk in enumerate([bb for bb, kd in zip(blks, plan.kinds) if kd == "a"]):
        for gq, e in enumerate(blk["attn"]):
            st[ri][la][gq] = dict(st[ri][la][gq], K=e["K_after"], V=e["V_after"])


def attn_at(ri, p_, st):
    """Region ri's attention states for a pass at position p_."""
    return [[dict(at, t=p_) for at in gl] for gl in st[ri]]


if REWINDS:
    prings = [[[BandVersions(MTP_K, b, SCHED[0]) for b in bl] for bl in i["bands"]] for i in INPS]
    pstates = [[list(gl) for gl in i["attn"]] for i in INPS]
    for p_ in sorted(set(SCHED)):
        h, plain_h[p_] = H_TRUE[p_], []
        for ri in range(NRG):
            h, blks_p = region_order(dict(INPS[ri], h0=h, bands=bands_at(ri, p_, prings), attn=attn_at(ri, p_, pstates)),
                                     plan)
            store_bands(ri, p_, prings, blks_p)
            store_attn(ri, pstates, blks_p)
            plain_h[p_].append(h)
        log(f"plain reference: position {p_}")        # progress (a CS-3 run's watchdog reads run.log)
    log(f"plain reference: positions {sorted(set(SCHED))}")
astates = [[list(gl) for gl in i["attn"]] for i in INPS]      # per region: K/V cache, position per layer, group
h_final_passes = []                           # [pass][region] mismatching h values
h_last_refs = []                              # [pass] the last region's final h (reference)
kv_appended = [0, 0]                          # region 0: differing appended k, v entries (every pass)
loop_in = []                                  # closed loop: the reference's input token of every pass
plain_mism = 0                                # verified passes' h values that differ from the plain run's
NPASS = g["npass"]                            # passes run (--loop-once --loop-eos: up to the EOS)
FORCED = dict(g["forced"])                    # closed loop: the inputs the host chose (prompts)
for k in range(NPASS):                        # the reference runs the positions in order,
    if EMBED:                                 # the embedding row of the prompt's id, then of the last token
        from gen.weights import lmhead_tiles
        if k == 0:
            LOOP_TILES = lmhead_tiles(HPLAN.g, HEAD_TABLE)
        t_in = FORCED[k] if k in FORCED else loop_ref_tok
        loop_in.append(int(t_in))
        H0S[k] = (EMB_TABLE[t_in].astype(np.uint32) << np.uint32(16)).view(np.float32)
    h, row = H0S[k], []                       # each through the regions in order
    for ri in range(NRG):
        astates[ri] = attn_at(ri, POS(k), astates)     # the pass's position (a rollback: an earlier one)
        h_ref, blks = region_order(dict(INPS[ri], h0=h, bands=bands_at(ri, POS(k), rings), attn=astates[ri]), plan)
        hk = g["h_passes"][k]                 # None: not read (--loop-once reads the last pass only)
        row.append(0 if hk is None else int(np.sum(np.asarray(hk[ri], np.uint32) != u32(h_ref))))
        if REWINDS and VERIFIED[k] and hk is not None:   # drafted == plain: a verified pass's h
            plain_mism += int(np.sum(np.asarray(hk[ri], np.uint32) != u32(plain_h[POS(k)][ri])))
        store_bands(ri, POS(k), rings, blks)
        for la, blk in enumerate([bb for bb, kd in zip(blks, plan.kinds) if kd == "a"]):
            for gq, e in enumerate(blk["attn"]):
                at = astates[ri][la][gq]
                if ri == 0 and g["akv"][k] is not None:   # the slot this pass appended at position t (KVPool.where)
                    t, jt = at["t"], AR.group_band(gq).pool.where(at["t"])[1]
                    for (x0, offs), words in zip(AHALVES, g["akv"][k][gq]):
                        for i, o in enumerate(offs):
                            c = KP_.COLS.index(o)                    # the slice of this column
                            blk = words[i].view(np.uint16).reshape(NAL, GLW[gq])[la]
                            want = RK_.slot_words(e["K_after"][t, ADIMS[c]], e["V_after"][t, ADIMS[c]], AR.kv)
                            dw = len(want[0])
                            kv_appended[0] += int(np.sum(blk[jt * dw:(jt + 1) * dw] != want[0]))
                            vb = GNR[gq] * dw
                            kv_appended[1] += int(np.sum(blk[vb + jt * dw:vb + (jt + 1) * dw] != want[1]))
                            if AR.kv == "fp8":
                                kv_appended[1] += int(blk[2 * vb + jt] != want[2])
                astates[ri][la][gq] = dict(at, K=e["K_after"], V=e["V_after"], t=at["t"] + 1)
        if ri == 0:
            blocks, h_ref0 = blks, h_ref      # block-level checks below: region 0, last pass
        h = h_ref
    h_final_passes.append(row)
    log(f"reference: pass {k} (position {POS(k)})")   # progress (a CS-3 run's watchdog reads run.log)
    h_last_refs.append(h)                     # the last region's final h of the pass (the head's input)
    if EMBED:                                 # this pass's token (the next pass's input after the prompt)
        _, tk, _ = RLH.engine_order(HPLAN, LOOP_TILES, (u32(h)[None] >> np.uint32(16)).astype(np.uint16), HEAD_NORM)
        loop_ref_tok = int(tk[0])
h_ref = h_ref0
hy = np.ascontiguousarray(g["head_y"]).reshape(W, 3, PG, 16)[:, :, PG - 1]          # the last position's
h_dev, col0, a0 = (np.ascontiguousarray(hy[:, k, :]).reshape(-1).view(np.float32) for k in range(3))
rows = np.ascontiguousarray(g["end_y"]).view(np.float32).reshape(-1, PG, 64)[:, PG - 1]   # (H, 64)
b0 = blocks[0]
want_rows = (b0["gate"].reshape(H, 32) if b0["up"] is None else
             np.concatenate([b0["gate"].reshape(H, 32), b0["up"].reshape(H, 32)], axis=1))
rows = rows[:, :want_rows.shape[1]]           # mixer block 0: only the gate half is summed
mism = lambda x, y: int(np.sum(u32(x) != u32(y)))                                     # noqa: E731
exact = dict(a0=mism(a0, b0["a"]), inproj_row_sums=mism(rows, want_rows), gdn_q16=0, gdn_scale=0, gdn_S=0,
             gdn_conv_rings=0 if VER else None, verified_vs_plain=plain_mism if REWINDS else None)
for gi, kb, e in [(gi, kb, e) for gi, blk in enumerate([bb for bb, k in zip(blocks, plan.kinds) if k == "g"])
                  for kb, e in enumerate(blk["band"])]:
    q16_ref = np.concatenate([np.asarray(e["heads"][h]["q16"]).reshape(-1) for h in range(NH)]).reshape(NVZ, 16)
    scl_ref = np.repeat([np.asarray(e["heads"][h]["scale"]).reshape(-1)[0] for h in range(NH)], 8).astype(np.float32)
    exact["gdn_q16"] += int(np.sum(g["q16"][kb][:, gi] != q16_ref.astype(np.uint16)))
    exact["gdn_scale"] += mism(g["scl"][kb][:, gi], scl_ref)
    if not VER:                               # today's band: S after the last pass
        S_dev = g["S"][kb].reshape(NH, R, C, NG, 128)[:, :, :, gi].reshape(NH, R * C, 128).transpose(0, 2, 1)
        exact["gdn_S"] += sum(mism(S_dev[h], e["heads"][h]["S"]) for h in range(NH))
        continue
    rg = rings[0][gi][kb]                     # region 0 after every pass: all versions, conv input rings
    for sv in range(NV_):
        S_dev = g["S"][kb].reshape(NH, R, C, NG, NV_, 128)[:, :, :, gi, sv].reshape(NH, R * C, 128).transpose(0, 2, 1)
        exact["gdn_S"] += sum(mism(S_dev[h], rg.S[sv, h]) for h in range(NH))
    b16 = lambda v: u32(v) >> np.uint32(16)                                           # noqa: E731
    for y in range(NVZ):
        hh, r = divmod(y, 8)
        exact["gdn_conv_rings"] += int(np.sum(g["vz_ring"][kb][y, gi] != b16(rg.cv[hh][:, 16 * r:16 * (r + 1)])))
    for i in range(NSEG):
        ch = slice(SEG * i, SEG * (i + 1))
        exact["gdn_conv_rings"] += int(np.sum(g["qk_ring"][kb][i, gi]
                                              != b16(np.concatenate([rg.ck[:, ch], rg.cq[:, ch]], 1))))
if NAL:                                       # attention band records and the cores' o / ob (region 0, last pass)
    f32_of = lambda w: np.asarray(w, np.uint32).view(np.float32)                    # noqa: E731
    f16_of = lambda w: np.stack([np.asarray(w, np.uint32) & 0xFFFF, np.asarray(w, np.uint32) >> 16],  # noqa: E731
                                -1).astype(np.uint16).reshape(-1)
    detail = {}                               # the first mismatches of each check: [la, gq, row, index, device, reference]

    def tally(cat, x, y, at, bits):
        dt, ft = (np.uint32, np.float32) if bits == 32 else (np.uint16, np.float16)
        xb = np.asarray(x, dt).reshape(-1) if bits == 16 else u32(x).reshape(-1)
        yb = np.asarray(y).view(dt).reshape(-1) if bits == 16 else u32(y).reshape(-1)
        idx = np.nonzero(xb != yb)[0]
        lst = detail.setdefault(cat, [])
        for i in idx[:max(0, 32 - len(lst))]:
            lst.append([*at, int(i), f"{int(xb[i]):#x}", f"{int(yb[i]):#x}",
                        float(xb[i:i + 1].view(ft)[0]), float(yb[i:i + 1].view(ft)[0])])
        return int(len(idx))
    bad = {k: 0 for k in ("qk_normed_roped", "v_bf16", "segments_f16", "sigmoid", "gated", "scales", "operands",
                          "landed", "totals", "maxima")}
    for la, blk in enumerate([bb for bb, kd in zip(blocks, plan.kinds) if kd == "a"]):
        for gq, e in enumerate(blk["attn"]):
            for y, r in enumerate(AROLES):
                rec, kind = g["prec"][gq][y, la], r["kind"]
                if kind in (AB_.KIND_Q, AB_.KIND_K, AB_.KIND_V):
                    cat = "v_bf16" if kind == AB_.KIND_V else "qk_normed_roped"
                    bad[cat] += tally(cat, f32_of(rec[0:32]), e["xr"][0, y], (la, gq, y), 32)
                    bad["segments_f16"] += tally("segments_f16", f16_of(rec[32:48]), e["seg"][0, y], (la, gq, y), 16)
                else:
                    bad["sigmoid"] += tally("sigmoid", f32_of(rec[0:32]), e["sig"][0, y], (la, gq, y), 32)
                    bad["operands"] += tally("operands", f16_of(rec[32:48]), e["ops"][0, y], (la, gq, y), 16)
                    bad["gated"] += tally("gated", f32_of(rec[48:80]), e["y"][0, y], (la, gq, y), 32)
                    bad["scales"] += tally("scales", f32_of(rec[80:81]), e["scale"][0, y:y + 1], (la, gq, y), 32)
                if kind == AB_.KIND_Q:
                    bad["landed"] += tally("landed", f32_of(rec[81:82]), e["scale"][0, y + 1:y + 2], (la, gq, y), 32)
                    bad["landed"] += tally("landed", f16_of(rec[82:90]), e["ops"][0, y + 1, 16:32], (la, gq, y), 16)
                if r["root"]:                     # [totals | maxima], ANV each (tagged: the position last)
                    tot, mx = f32_of(rec[48:48 + ANV]), f32_of(rec[48 + ANV:48 + 2 * ANV])
                    if ANV > AB_.NV:
                        tot, mx = tot.copy(), mx.copy()
                        bad["totals"] += int(tot[-1] != np.float32(POS(NPASS - 1))) + int(mx[-1] != 0)
                    bad["totals"] += tally("totals", tot[:AB_.NV], e["totals"][0], (la, gq, y), 32)
                    bad["maxima"] += tally("maxima", mx[:AB_.NV], e["maxima"][0], (la, gq, y), 32)
    exact.update({f"attn_{k}": v for k, v in bad.items()}, attn_k_appended=kv_appended[0], attn_v_appended=kv_appended[1])
    ups = [(b, 11 if r["kind"] == AB_.KIND_Q else 10) for b, r in enumerate(AROLES) if r["kind"] in (AB_.KIND_Q, AB_.KIND_G)]
    cyc["attn_band_sums_to_last_up_word"] = [int(max(bts[b, la, s] - bts[b, la, 0] for b, s in ups))
                                             for bts in g["bts"] for la in range(NAL)]
for kk, name in (("m", "mlp"), ("g", "gdn"), ("a", "attn")):     # block 0 includes the launch skew
    v = [c["cycles"] for i, c in enumerate(cyc["blocks"]) if c["kind"] == kk and i > 0]
    if v:
        cyc[f"{name}_block_median"] = float(np.median(v))
exact.update(h_final_passes=int(np.sum(h_final_passes)), gdn_col_sums=mism(col0, b0["down"]) if plan.kinds[0] == "g" else None, h_final=mism(h_dev, h_ref))
if HEAD:                                      # the vocabulary head on the chained reference's final h
    from gen.weights import lmhead_tiles
    hb = (np.stack([u32(v) for v in h_last_refs]) >> np.uint32(16)).astype(np.uint16)
    lg_ref, tok_ref, _ = RLH.engine_order(HPLAN, lmhead_tiles(HPLAN.g, HEAD_TABLE), hb, HEAD_NORM)
    tok_dev = np.array(g["head_out"]["token"])
    nread = len(tok_dev)                      # passes whose head outputs were read (the last ones)
    exact.update(head_logits=mism(np.stack(g["head_out"]["logits"]), lg_ref[-nread:]),
                 head_tokens=int(np.sum(tok_dev != tok_ref[-nread:])))
    head_info = dict(tokens_device=[int(t) for t in tok_dev], tokens_engine=[int(t) for t in tok_ref],
                     ties=[int(np.sum(v == v.max())) for v in lg_ref])
    if EMBED:                                 # the loop: the corner's log, and the inputs it fed back
        exact["loop_log_tokens"] = int(np.sum(np.array(g["head_out"]["loop_log"]) != tok_ref))
        if "loop_reset" in g["head_out"]:          # the conversation again from a reset = the fresh run
            b, a_ = g["head_out"]["loop_reset"], g["head_out"]["loop_log"]
            exact["loop_reset_tokens"] = int(len(b) != len(a_)) + sum(x != y for x, y in zip(b, a_))
        if a.loop_once:                           # each turn stopped at its first generated EOS, else ran them all
            exact["loop_eos_stop"] = 0
            for k0, n, npr in g["turns"]:
                gen_eos = [k for k in range(k0 + npr - 1, k0 + n) if a.loop_eos is not None and tok_ref[k] == a.loop_eos]
                exact["loop_eos_stop"] += int(gen_eos != ([k0 + n - 1] if n < a.passes else []))
            head_info.update(once=g["head_out"]["once"], turns=g["turns"])
            if "reset_once" in g["head_out"]:
                head_info["reset_once"] = g["head_out"]["reset_once"]
            # the corner's pass-to-pass cycles of every turn's prompt passes (region pipelining: one region pass)
            for key in ("once", "reset_once"):
                for o in g["head_out"].get(key, []):
                    d = np.diff(np.asarray(o["tsc"], np.int64)) % (1 << 32)
                    o["cycles"] = [int(v) for v in d]
        head_info.update(prompt=PROMPT, forced=g["forced"], inputs_reference=loop_in, loop_log=g["head_out"]["loop_log"])
    if HANDOFF:                               # the head's hand-off and pass (last pass, heads' and corner's TSC)
        fts = np.asarray(g["head_out"]["fts"][-1], np.int64)                  # (C, N_FTS): run start first factor send
        kts = np.asarray(g["head_out"]["kts"][-1], np.int64)                  # (N_KTS)
        src = np.asarray(g["ho_stats"][-1], np.int64)                          # the last region's heads
        head_info["cycles"] = dict(
            handoff_sync_tail=int(fts[:, 1].max() - src[:, ST_HO + 3].max()),  # last sink in - last source send start
            entry_stream=[int(fts[c, 1] - fts[c, 2]) for c in HANDOFF["head"]["entries"]],   # same-PE
            head_pass=int(kts[5] - fts[:, 1].min()),                          # first head start -> token (cross-PE)
            wafer_pass_sync=int(kts[5] - np.asarray(g["ho_stats"][0], np.int64)[:, ST_HO].min()))  # f_run at region 0 -> token
    cyc["head"] = head_info
exact["passed"] = all(v == 0 for v in exact.values() if v is not None)
out = dict(plan=plan.tag, seed=a.seed, mode=a.mode, handoff=bool(HANDOFF), exact=exact, cycles=cyc,
           passes=a.passes, regions=NRG, h_final_mismatches=h_final_passes, mtp_k=MTP_K, positions=SCHED,
           verified=VERIFIED, band_stress=BSTRESS,
           rel_h_change=float(np.linalg.norm(h_dev - H0S[-1]) / np.linalg.norm(H0S[-1])))
if NAL and any(detail.values()):
    out["attn_mismatches"] = {k: v for k, v in detail.items() if v}
print(json.dumps(out, indent=1))
(Path(a.plan).parent / "result-region-gdn.json").write_text(json.dumps(out, indent=1) + "\n")
