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

With the vocabulary head (gen/wafer.py --handoff --head, docs/lmhead.md §7): synthetic model.norm and
lm_head rows at the region's hidden size (ref.lmhead.make_inputs); after every pass the test reads the
token (1 word at the head's corner) and the head's logits, and checks both bit for bit against
ref.lmhead.engine_order (= host/vocab.Head(order="engine") at this geometry) on the chained reference's
final h of the last region.

Memcpy-free cells (gen/mlp.py --mcfree): region_uploads loads the cells through their heads; the barrier
and the stats skip the cells (they cannot be read: cell stage durations are null).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen import attn_band as AB_  # noqa: E402
from gen.mlp import layer_words as kind_words, plan_from_json  # noqa: E402
from ref import attn as RA  # noqa: E402
from ref.gdn import NH, NSEG, SEG, _gate_tab, _silu_tab, make_band_inputs  # noqa: E402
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
p.add_argument("--loop-once", action="store_true",
               help="closed loop: one f_run for all passes (host/wafer_device.run_closed); only the last pass is read")
p.add_argument("--loop-eos", type=int, help="with --loop-once: the EOS id the corner stops at")
p.add_argument("--loop-prompt", type=int, default=3, help="closed loop: prompt ids (longer than the ring: streamed)")
p.add_argument("--loop-ring", help="closed loop: run-time prompt ring and log ring sizes R,M (default: the build's)")
p.add_argument("--loop-reset", action="store_true",
               help="closed loop (--loop-once): then a new conversation on the loaded program "
                    "(WaferDevice.reset_conversation) and the same turns again, whose tokens must equal the first run's")
p.add_argument("--loop-turns", type=int, default=1,
               help="with --loop-once: turns of one conversation (each next prompt: the last token + 2 new ids)")
a = p.parse_args()
plan_json = json.loads(Path(a.plan).read_text())
plan = plan_from_json(plan_json)
W, H, L, XR, YH = plan.W, plan.H, plan.L, plan.XR, plan.YH
XB, Y0 = plan.band.XB, plan.band.Y0
blk0 = plan.band.blocks[0]
C, R = blk0.C, blk0.R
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
    assert 0 < a.pos and a.pos + a.passes <= ACAP, f"positions {a.pos} + {a.passes}: the grid holds {ACAP}"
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
               gdn_qk_hist=qk_hist, gdn_ba_par=ba_par, gdn_S=S_in, gdn_w_in=w_in)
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
    PROMPT_MORE = [[int(t) for t in _rng_e.choice(HPLAN.g.V, 2, replace=False)] for _ in range(a.loop_turns - 1)]
    assert a.passes >= len(PROMPT), "the closed loop runs the prompt first"
    assert a.loop_turns == 1 or a.loop_once, "turns: --loop-once"
# pass k > 0 starts from a new h (as the next position's embedding would); the band state carries
_rng_h = np.random.default_rng(a.seed + 1000)
H0S = [inp["h0"]] + [(_rng_h.standard_normal(16 * W).astype(np.float32).view(np.uint32) & 0xFFFF0000)
                     .view(np.float32) for _ in range(a.passes * a.loop_turns - 1)]

log("inputs packed")


def run(r, DT, ORD):
    kw = dict(streaming=False, order=ORD.ROW_MAJOR, nonblock=False)

    def d2h(sym, x0, y0, w, h, n, bits=32):
        buf = np.zeros(w * h * n, np.uint32)
        r.memcpy_d2h(buf, r.get_id(sym), x0, y0, w, h, n,
                     data_type=DT.MEMCPY_32BIT if bits == 32 else DT.MEMCPY_16BIT, **kw)
        return buf.reshape(h, w, n) if bits == 32 else (buf & 0xFFFF).reshape(h, w, n)

    dev = WaferDevice(r, DT, ORD, origins=ORIGINS, heads=head_row(plan), log=log, handoff=HANDOFF, head=HEAD,
                      embed=EMBED)
    if a.loop_ring:                                 # smaller rings at run time (the build's are the maxima)
        dev.ring_override = tuple(int(v) for v in a.loop_ring.split(","))
    for ri, pk in enumerate(PACKS):
        dev.upload(ri, region_uploads(plan, pk, a.mode))
    if HEAD:
        dev.upload_head(HEAD_TABLE, HEAD_NORM, None if a.mode == "sim" else 32)
    if EMBED:
        dev.upload_embed(EMB_TABLE)
    log("uploaded; launching f_init")
    if HANDOFF or not a.no_barrier:
        dev.arm()                                    # f_init: every PE arms its first job / step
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
            for ya in (AR.ys if NAL else []):
                d2h("ts", ox + XA, oy + ya, 1, ABR, 1)                             # attention band PEs,
                d2h("ts", ox + XA + 1, oy + ya, KP_.WB, RG, 1)                       # KV pools,
            for gq_ in (range(len(AR.ys)) if NAL else []):
                for xs, y0, gy, _ in AR.far_rects(gq_):                              # their far sub-pools
                    d2h("ts", ox + xs, oy + y0, KP_.WB, gy, 1)
    log("barrier passed; launching f_run")
    h_passes = []                                   # [pass][region]: the region's final h (u32)
    head_out = dict(token=[], logits=[], fts=[], kts=[])  # [pass]: the vocabulary head's token, logits, records
    akv = []                                        # [pass][group][half]: region 0's cache row of the pass
    npass = a.passes
    forced = [(k, t) for k, t in enumerate(PROMPT)] if EMBED else []   # [(pass, input id)] the host chose
    turns = []                                      # [(first pass, passes, prompt ids)] (--loop-once)
    if EMBED and a.loop_once:                       # each turn from one f_run, at the wafer's own pace
        eos, prompt, k0, logs = [] if a.loop_eos is None else [a.loop_eos], PROMPT, 0, []
        head_out["once"] = []
        for t in range(a.loop_turns):
            if t > 0:                               # the same conversation: the last token, then new ids
                prompt = [logs[-1]] + PROMPT_MORE[t - 1]
                forced += [(k0 + i, v) for i, v in enumerate(prompt)]
            toks, _, once = dev.run_closed(prompt, a.passes, eos)
            turns.append((k0, len(toks), len(prompt)))
            logs += [int(v) for v in toks]
            k0 += len(toks)
            head_out["once"].append(dict(once, passes=len(toks)))
            log(f"closed loop turn {t}, one f_run: {len(toks)} passes, {once['polls']} log reads, "
                f"{once['refills']} prompt refills")
        npass = k0
        head_out["loop_log"] = logs
        if a.loop_reset:                            # conversation B = A's turns again, from a reset
            dev.plans = [plan] * NRG
            dev.reset_conversation(pk)                 # the state A started from (the test's, not zero)
            again, prompt = [], PROMPT
            for t in range(a.loop_turns):
                if t > 0:
                    prompt = [again[-1]] + PROMPT_MORE[t - 1]
                toks, _, once = dev.run_closed(prompt, a.passes, eos)
                again += [int(v) for v in toks]
                log(f"after the reset, turn {t}: {len(toks)} passes")
            head_out["loop_reset"] = again
    for k in range(npass):
        h = np.asarray(H0S[k], np.float32)          # the position's input h (region 0)
        row = []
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
                xp, yp = AR.page_xy(gq_, AR.group_band(gq_).pool.where(a.pos + k)[0])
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
    yb = plan.band.ys
    att = {}
    if NAL:                                         # region 0, last pass: band records, owners' o / ob
        att = dict(akv=akv,
                   prec=[d2h("prec", OX0 + XA, OY0 + ya, 1, ABR, NAL * AB_.RECW)[:, 0].reshape(ABR, NAL, AB_.RECW) for ya in AR.ys],
                   bts=[d2h("ts", OX0 + XA, OY0 + ya, 1, ABR, NAL * AB_.N_BTS)[:, 0].astype(np.int64).reshape(ABR, NAL, AB_.N_BTS)
                        for ya in AR.ys])
    return dict(att, npass=npass, forced=forced, turns=turns, h_passes=h_passes, ho_stats=ho_stats, head_out=head_out, head_y=np.concatenate([d2h("y", OX0 + x0, OY0 + YH, nx, 1, 48)[0] for x0, nx, _ in X_RUNS]),
                end_y=np.concatenate([d2h("y", OX0 + XR, OY0 + y0, 1, ny, 64)[:, 0] for y0, ny, _ in Y_RUNS]),
                stats=np.concatenate([d2h("stats", OX0 + x0, OY0 + YH, nx, 1, 8)[0] for x0, nx, _ in X_RUNS]),
                cell_stats=None if plan.mcfree else
                np.concatenate([d2h("stats", OX0 + x0, OY0 + y0, nx, ny, 8) for x0, nx, _ in X_RUNS
                                for y0, ny, _ in Y_RUNS][:1] if len(X_RUNS) == 1 else
                               [d2h("stats", OX0 + X_RUNS[0][0], OY0 + Y_RUNS[0][0], X_RUNS[0][1], Y_RUNS[0][1], 8)]),
                end_stats=np.concatenate([d2h("stats", OX0 + XR, OY0 + y0, 1, ny, 8)[:, 0] for y0, ny, _ in Y_RUNS]),
                ends=np.concatenate([d2h("stats", OX0 + x0, OY0 + YH, nx, 1, 8 + L)[0, :, 8:] for x0, nx, _ in X_RUNS]),
                q16=[d2h("q16", OX0 + XB, OY0 + y, 1, NVZ, NG * 16, bits=16)[:, 0].astype(np.uint16).reshape(NVZ, NG, 16) for y in yb],
                scl=[d2h("scl", OX0 + XB, OY0 + y, 1, NVZ, NG)[:, 0].view(f) for y in yb],
                S=[d2h("S", OX0 + XB + 1, OY0 + y, C, NVZ, NG * 128).view(f) for y in yb],
                vz_fts=d2h("fts", OX0 + XB, OY0 + Y0, 1, NVZ, NG * 9)[:, 0].astype(np.int64).reshape(NVZ, NG, 9),
                ba_fts=d2h("fts", OX0 + XB, OY0 + Y0 + NVZ + NSEG, 1, 1, 9)[0, 0].astype(np.int64))


if a.mode == "hw":
    from cerebras.sdk.client import SdkRuntime  # noqa: E402 pylint: disable=import-error
    from cerebras.appliance.pb.sdk.sdk_common_pb2 import MemcpyDataType, MemcpyOrder  # noqa: E402 pylint: disable=import-error
    with SdkRuntime(a.artifact, simulator=False, disable_version_check=True) as rt:
        g = run(rt, MemcpyDataType, MemcpyOrder)
else:
    from cerebras.sdk.runtime.sdkruntimepybind import (  # noqa: E402 pylint: disable=import-error,no-name-in-module
        SdkRuntime, MemcpyDataType, MemcpyOrder, SimfabConfig, SdkTarget, get_platform)
    rt = SdkRuntime(str(out_dir), get_platform(None, SimfabConfig(num_threads=a.threads, suppress_trace=True,
                                                                  dump_core=False), SdkTarget.WSE3))
    rt.load()
    rt.run()
    try:
        g = run(rt, MemcpyDataType, MemcpyOrder)
    finally:
        rt.stop()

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
states = [[list(bl) for bl in i["bands"]] for i in INPS]      # per region: GDN state per layer and band
astates = [[list(gl) for gl in i["attn"]] for i in INPS]      # per region: K/V cache, position per layer, group
h_final_passes = []                           # [pass][region] mismatching h values
h_last_refs = []                              # [pass] the last region's final h (reference)
kv_appended = [0, 0]                          # region 0: differing appended k, v entries (every pass)
loop_in = []                                  # closed loop: the reference's input token of every pass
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
        h_ref, blks = region_order(dict(INPS[ri], h0=h, bands=states[ri], attn=astates[ri]), plan)
        hk = g["h_passes"][k]                 # None: not read (--loop-once reads the last pass only)
        row.append(0 if hk is None else int(np.sum(np.asarray(hk[ri], np.uint32) != u32(h_ref))))
        for gi, blk in enumerate([bb for bb, kd in zip(blks, plan.kinds) if kd == "g"]):
            for kb, e in enumerate(blk["band"]):
                states[ri][gi][kb] = dict(states[ri][gi][kb], **e["final"])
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
    h_last_refs.append(h)                     # the last region's final h of the pass (the head's input)
    if EMBED:                                 # this pass's token (the next pass's input after the prompt)
        _, tk, _ = RLH.engine_order(HPLAN, LOOP_TILES, (u32(h)[None] >> np.uint32(16)).astype(np.uint16), HEAD_NORM)
        loop_ref_tok = int(tk[0])
h_ref = h_ref0
hy = np.ascontiguousarray(g["head_y"]).reshape(W, 3, 16)
h_dev, col0, a0 = (np.ascontiguousarray(hy[:, k, :]).reshape(-1).view(np.float32) for k in range(3))
rows = np.ascontiguousarray(g["end_y"]).view(np.float32)                              # (H, 64)
b0 = blocks[0]
want_rows = (b0["gate"].reshape(H, 32) if b0["up"] is None else
             np.concatenate([b0["gate"].reshape(H, 32), b0["up"].reshape(H, 32)], axis=1))
rows = rows[:, :want_rows.shape[1]]           # mixer block 0: only the gate half is summed
mism = lambda x, y: int(np.sum(u32(x) != u32(y)))                                     # noqa: E731
exact = dict(a0=mism(a0, b0["a"]), inproj_row_sums=mism(rows, want_rows), gdn_q16=0, gdn_scale=0, gdn_S=0)
for gi, kb, e in [(gi, kb, e) for gi, blk in enumerate([bb for bb, k in zip(blocks, plan.kinds) if k == "g"])
                  for kb, e in enumerate(blk["band"])]:
    q16_ref = np.concatenate([np.asarray(e["heads"][h]["q16"]).reshape(-1) for h in range(NH)]).reshape(NVZ, 16)
    scl_ref = np.repeat([np.asarray(e["heads"][h]["scale"]).reshape(-1)[0] for h in range(NH)], 8).astype(np.float32)
    exact["gdn_q16"] += int(np.sum(g["q16"][kb][:, gi] != q16_ref.astype(np.uint16)))
    exact["gdn_scale"] += mism(g["scl"][kb][:, gi], scl_ref)
    S_dev = g["S"][kb].reshape(NH, R, C, NG, 128)[:, :, :, gi].reshape(NH, R * C, 128).transpose(0, 2, 1)
    exact["gdn_S"] += sum(mism(S_dev[h], e["heads"][h]["S"]) for h in range(NH))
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
                if r["root"]:
                    bad["totals"] += tally("totals", f32_of(rec[48:60]), e["totals"][0], (la, gq, y), 32)
                    bad["maxima"] += tally("maxima", f32_of(rec[60:72]), e["maxima"][0], (la, gq, y), 32)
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
           passes=a.passes, regions=NRG, h_final_mismatches=h_final_passes,
           rel_h_change=float(np.linalg.norm(h_dev - H0S[-1]) / np.linalg.norm(H0S[-1])))
if NAL and any(detail.values()):
    out["attn_mismatches"] = {k: v for k, v in detail.items() if v}
print(json.dumps(out, indent=1))
(Path(a.plan).parent / "result-region-gdn.json").write_text(json.dumps(out, indent=1) + "\n")
