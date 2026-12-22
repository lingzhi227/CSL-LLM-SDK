#!/usr/bin/env python3
"""First feasibility estimate: how long may one GPU round trip take before a split decode step stops paying?

Wafer times are measured or derived from CS-3 records (data/derived/wafer_blocks.json).  GPU times are NOT measured yet: they are
lower bounds, bytes that must be read from HBM divided by the peak HBM bandwidth, with no kernel launch, no compute and no
framework.  The link is a single unknown, the round trip R per crossing pair.

Splits (N = round trips per decode step):
  e   "state split"      growing KV of full attention on the GPU, everything else on the wafer; N = full-attention layers
  d   "attention-FFN"    every attention / GDN mixer on the GPU, FFN / experts on the wafer;     N = layers
Each in two cuts:
  scan    only the KV scan moves (wafer sends q, k, v; GPU returns the attended value); projections stay on the wafer
  block   the whole mixer block moves (wafer sends the hidden vector); the GPU also reads the projection weights, batch 1

R is everything between "the last word leaves the wafer PE that owns the vector" and "the answer is back in the wafer PE that needs
it", minus the GPU's HBM read: fabric hops to the wafer's edge, the NIC, the network, the GPU wake-up, and the way back.

Two break-even values, one decode step of one session, no speculation:
  R_wafer(c) = (wafer time of what moves - GPU time of what moves) / N             equal speed with all-on-wafer
  R_gpu(c)   = (T_gpu_only(c) - T_wafer(c) + wafer time of what moves - GPU time) / N   equal speed with all-on-GPU
R_wafer uses a GPU lower bound, so it is an UPPER bound on the allowance.  R_gpu uses the same lower bound for the GPU-only step, so with
N t_gpu <= T_gpu_only it is a LOWER bound on the allowance against a real GPU with the same weights format.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W = json.load(open(ROOT / "data/derived/wafer_blocks.json"))
US = 1e6 / W["clock_hz"]                              # microseconds per cycle
A100 = 2039e9                                         # bytes/s, peak HBM2e of one A100 80 GB (NVIDIA datasheet; NERSC Perlmutter architecture page)
A100_40 = 1555e9                                      # one A100 40 GB, HBM2 (NERSC Perlmutter architecture page)
GPUS = {"1xA100-80": A100, "4xA100-80": 4 * A100,     # 4 = one Perlmutter node.  ASSUMPTION: ideal sharding, GPU-to-GPU traffic free
        "1xA100-40": A100_40, "4xA100-40": 4 * A100_40}


# ---- model shapes (checkpoint config files) -> bytes ------------------------------------------------------------------------
# kv: bytes per position and full-attention layer.  scan_up / scan_down: bytes of one crossing of the "scan" cut, 16-bit values.
# proj: projection weights of one full-attention block, 16-bit unless noted.  step: weight bytes a GPU reads for one token.
def qwen():
    h, q, kv, gate = 5120, 24 * 256, 4 * 256, 24 * 256
    proj_w = h * (q + gate + 2 * kv) + q * h
    gdn_w = h * 16480 + 6144 * h                       # in- and out-projection of a Gated DeltaNet layer (layer-plan.md)
    mlp_w = 3 * h * 17408
    layers = 48 * gdn_w + 16 * proj_w + 64 * mlp_w     # values; FP8 checkpoint: one byte each
    head = 248320 * h * 2
    return dict(kv=2 * kv * 2, kv_note="BF16 K and V; the wafer stores FP8 (2,112 B)", proj=proj_w * 1, gdn_proj=gdn_w * 1,
                gdn_state=48 * 128 * 128 * 4, scan_up=(q + 2 * kv) * 2, scan_down=q * 2, block_msg=h * 2, step=layers + head, hidden=h)


def gptoss():
    h, q, kv = 2880, 64 * 64, 8 * 64
    proj = (h * (q + 2 * kv) + q * h) * 2
    expert = 3 * h * 2880 * (4 + 8 / 32) / 8           # MXFP4: 4 bits and a shared 8-bit exponent per 32 weights
    step = 24 * (proj + 4 * expert + 32 * h * 2) + 201088 * h * 2
    return dict(kv=2 * kv * 2, kv_note="16-bit K and V, as on the wafer", proj=proj, scan_up=(q + 2 * kv) * 2, scan_down=q * 2,
                block_msg=h * 2, step=step, hidden=h)


def dsv2():
    h = 2048
    proj = (h * 16 * 192 + h * 576 + 512 * 16 * 256 + 16 * 128 * h) * 2
    expert = 3 * h * 1408 * 2
    step = 27 * proj + 26 * (8 * expert + 64 * h * 2) + 3 * h * 10944 * 2 + 102400 * h * 2
    return dict(kv=(512 + 64) * 2, kv_note="MLA latent 512 and rotary key 64, 16-bit, as on the wafer", proj=proj,
                scan_up=(16 * 576 + 576) * 2, scan_down=16 * 512 * 2, block_msg=h * 2, step=step, hidden=h)


SHAPE = {"qwen38_27b": qwen(), "gptoss20b": gptoss(), "deepseek_v2_lite": dsv2()}


def wafer_points(m):
    """[(context, token us, attention block us, KV scan us)] on the wafer, one token without speculation."""
    d, out = W[m], []
    if m == "gptoss20b":
        v2 = {85: 361_128, 8000: 391_755, 32000: 440_445, 64000: 493_681, 130000: 589_004}   # hw-005, no guess accepted
        for r, (n, t) in zip(d["blocks"], sorted(v2.items())):
            out.append((r["context"], t, r["full_attention_block"], r["kv_pool_round_trip"]))
    elif m == "qwen38_27b":
        rest = d["attention_block_without_kv_scan"]
        for want in (1500, 8700, 16900, 33300, 44191):
            r = min(d["blocks"], key=lambda r: abs(r["context"] - want))
            out.append((r["context"], r["token_cycles"], r["attention_block"], r["attention_block"] - rest))
    else:
        rest = d["attention_block_without_kv_scan"]
        for r in [dict(context=500, token_cycles=d["token_cycles_short"], attention_block=d["attention_block_short"])] + d["blocks"]:
            out.append((r["context"], r["token_cycles"], r["attention_block"], r["attention_block"] - rest))
    return [(c, *(v * US for v in x)) for c, *x in out]


def compute(m, bw):
    s, d, rows = SHAPE[m], W[m], []
    nf, nl = d["full_attention_layers"], d["layers"]
    for c, token, block, scan in wafer_points(m):
        g_scan = s["kv"] * c / bw * 1e6
        g_proj = s["proj"] / bw * 1e6
        gpu_only = (s["step"] + nf * s["kv"] * c) / bw * 1e6
        r = dict(model=m, context=c, wafer_token_us=token, wafer_full_attention_block_us=block, wafer_kv_scan_us=scan,
                 gpu_kv_scan_lb_us=g_scan, gpu_projection_read_lb_us=g_proj, gpu_only_token_lb_us=gpu_only)
        # split e
        for cut, w_t, g_t in (("scan", scan, g_scan), ("block", block, g_scan + g_proj)):
            r[f"e_{cut}_N"] = nf
            r[f"e_{cut}_R_wafer_us"] = w_t - g_t
            r[f"e_{cut}_R_gpu_us"] = (gpu_only - token) / nf + w_t - g_t
        # split d: all mixers move.  Cut "block" only (a GDN or window layer has no growing scan to separate)
        if m == "qwen38_27b":
            gdn_w, gdn_g = d["gdn_block"] * US, (s["gdn_proj"] + 2 * s["gdn_state"]) / bw * 1e6
            moved_w, moved_g = 16 * block + 48 * gdn_w, 16 * (g_scan + g_proj) + 48 * gdn_g
        elif m == "gptoss20b":
            moved_w = 12 * block + 12 * W[m]["blocks"][0]["window_attention_block"] * US
            moved_g = 12 * (g_scan + g_proj) + 12 * (g_proj + s["kv"] * 128 / bw * 1e6)
        else:
            moved_w, moved_g = nl * block, nl * (g_scan + g_proj)
        r["d_block_N"] = nl
        r["d_block_R_wafer_us"] = (moved_w - moved_g) / nl
        r["d_block_R_wafer_if_gpu_free_us"] = moved_w / nl
        r["d_block_R_gpu_us"] = (gpu_only - token + moved_w - moved_g) / nl
        r["e_block_R_wafer_if_gpu_free_us"] = block
        r["e_scan_R_wafer_if_gpu_free_us"] = scan
        rows.append(r)
    return rows


def main():
    out = []
    for g, bw in GPUS.items():
        for m in SHAPE:
            for r in compute(m, bw):
                out.append(dict(gpu=g, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}))
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(ROOT / "data/derived/breakeven.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    for m in SHAPE:
        s = SHAPE[m]
        print(f"\n== {m}: KV {s['kv']} B/pos/layer; messages scan {s['scan_up']} up {s['scan_down']} down, block {s['block_msg']} each way; "
              f"weights read per token {s['step'] / 1e9:.2f} GB; projections {s['proj'] / 1e6:.0f} MB")
        print("  ctx   T_wafer  blk   scan | gpu scan proj  gpu-only |  e/scan: Rw   Rg |  e/block: Rw   Rg |  d/block: Rw  (free)  Rg      [us, 1xA100-80]")
        for r in [r for r in out if r["model"] == m and r["gpu"] == "1xA100-80"]:
            print(f"{r['context']:7d} {r['wafer_token_us']:7.0f} {r['wafer_full_attention_block_us']:6.1f} {r['wafer_kv_scan_us']:6.1f} |"
                  f" {r['gpu_kv_scan_lb_us']:6.1f} {r['gpu_projection_read_lb_us']:5.1f} {r['gpu_only_token_lb_us']:8.0f} |"
                  f" {r['e_scan_R_wafer_us']:8.1f} {r['e_scan_R_gpu_us']:6.0f} | {r['e_block_R_wafer_us']:8.1f} {r['e_block_R_gpu_us']:6.0f} |"
                  f" {r['d_block_R_wafer_us']:7.1f} {r['d_block_R_wafer_if_gpu_free_us']:6.1f} {r['d_block_R_gpu_us']:6.0f}")
        four = [r for r in out if r["model"] == m and r["gpu"] == "4xA100-80"]
        print("  4xA100, e/scan (context, R_wafer, R_gpu):", [(r["context"], round(r["e_scan_R_wafer_us"], 1), round(r["e_scan_R_gpu_us"], 1)) for r in four])
    extras()


def extras():
    """Numbers quoted in docs/first-estimate.md that are not in the table."""
    print("\n== smallest context at which R_wafer (e/scan) exceeds a given round trip, linear between points")
    for m in SHAPE:
        for g, bw in GPUS.items():
            rows = compute(m, bw)
            for R in (5, 10, 33, 65, 131):
                pts = [(r["context"], r["e_scan_R_wafer_us"]) for r in rows]
                hit = next((c for c, v in pts if v >= R), None)
                for (c0, v0), (c1, v1) in zip(pts, pts[1:]):
                    if v0 < R <= v1:
                        hit = round(c0 + (R - v0) / (v1 - v0) * (c1 - c0)); break
                print(f"  {m:17s} {g:10s} R = {R:3d} us: {hit}")
    print("\n== sign change of R_wafer (e/scan): beyond this context the HBM read alone is slower than the wafer's scan")
    for m in SHAPE:
        for g, bw in GPUS.items():
            pts = [(r["context"], r["e_scan_R_wafer_us"]) for r in compute(m, bw)]
            z = [round(c0 + v0 / (v0 - v1) * (c1 - c0)) for (c0, v0), (c1, v1) in zip(pts, pts[1:]) if v0 > 0 >= v1]
            print(f"  {m:17s} {g:10s} {z or 'none in range'}")
    print("\n== on-wafer part of a crossing (derived from probe_routing-001: 2.33 cycles/hop on long rows, 1.125 cycles/word streamed)")
    for m, s in SHAPE.items():
        for lanes in (1, 8):
            ser = (s["scan_up"] + s["scan_down"]) / 4 * 1.125 / lanes * US
            print(f"  {m:17s} {lanes} lane(s): serialisation {ser:5.1f} us + 2 x 400 hops {2 * 400 * 2.33 * US:4.1f} us (2 x 1,170 hops {2 * 1170 * 2.33 * US:4.1f} us)")
    print("\n== HBM bandwidth to follow the wafer's pipelined rate (measured prompt-reading rate at short context, positions/s)")
    for m, rate, ctxs in (("gptoss20b", 8315, (32_000, 130_000)), ("deepseek_v2_lite", 6424, (32_000, 130_000)), ("qwen38_27b", 1559, (32_000, 44_000, 131_072))):
        nf = W[m]["full_attention_layers"]
        for c in ctxs:
            need = rate * nf * SHAPE[m]["kv"] * c
            print(f"  {m:17s} at {c:7d}: {need / 1e12:5.1f} TB/s = {need / A100:5.1f} A100-80")
    print("\n== Qwen3.8-27B beyond the wafer's 44,352 positions: split e/scan against the GPU lower bound, ms per token")
    q, rest = SHAPE["qwen38_27b"], W["qwen38_27b"]["token_cycles_short"] * US - 16 * (18_491 - 12_100) * US
    print(f"  wafer part without the KV scan: {rest:.0f} us")
    for c in (131_072, 262_144):
        for g, bw in GPUS.items():
            scan = 16 * q["kv"] * c / bw * 1e6
            gpu = (q["step"] + 16 * q["kv"] * c) / bw * 1e6
            print(f"  {c:7d} {g}: GPU-only >= {gpu / 1e3:5.1f}; split = {rest / 1e3:.2f} + {scan / 1e3:5.2f} (HBM read, lower bound) + 16 R -> "
                  + ", ".join(f"R={R} us: {(rest + scan + 16 * R) / 1e3:5.2f}" for R in (33, 131, 1300)))
    print("\n== Qwen3.8-27B, R_gpu with speculative verify (E = 2.67 tokens per pass, measured in int-run-001): the wafer streams positions region by region,")
    print("   so its part of a pass grows by 1 + (E - 1) / 4 (mtp.md section 3); the GPU-only pass is charged nothing for the extra positions")
    f = 1 + (2.67 - 1) / 4
    for c in (8_703, 44_191):
        for g, bw in GPUS.items():
            gpu, scan = (q["step"] + 16 * q["kv"] * c) / bw * 1e6, q["kv"] * c / bw * 1e6
            print(f"  {c:6d} {g}: R_gpu = {(gpu - f * (rest + 16 * scan)) / (16 * f):6.1f} us (one token per pass: {(gpu - rest - 16 * scan) / 16:6.1f})")
    print("\n== split f: GPT-OSS-20B drafts on the wafer, a larger model verifies on GPUs")
    tw = 361_128 * US
    tg = SHAPE["gptoss20b"]["step"] / A100 * 1e6
    print(f"  one draft token: wafer {tw:.0f} us (measured, short context, no guesses), A100 >= {tg:.0f} us; allowance per verify round "
          + ", ".join(f"k={k}: {k * (tg - tw) / 1e3:.1f} ms" for k in (2, 4, 8)))


if __name__ == "__main__":
    main()
