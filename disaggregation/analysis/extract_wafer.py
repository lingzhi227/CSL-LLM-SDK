#!/usr/bin/env python3
"""Reduce the copied CS-3 records in data/raw/ to the per-block times the model needs.

Writes data/derived/wafer_blocks.json. Nothing is estimated here: every value is either read from a record ("measured")
or computed from records by the rule written next to it ("derived").  Cycles at 749 MHz (the wafer's counter against the
host clock, probe_routing-001).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw", ROOT / "data/derived/wafer_blocks.json"
CLOCK = 749e6


def delta(a, b):                                   # 32-bit time stamps of one PE, wrap-safe
    return (a.astype(np.int64) - b.astype(np.int64)) & 0xFFFFFFFF


def gptoss():
    """Whole wafer, run wafer-hw-003 (version 2, first build, time stamps on).  After each prompt the host read the stamps
    of the last step from regions 0 and 3.  Stream PEs stamp the end of every block; a block = the difference of two ends in
    the same PE, median over 360 PEs.  Block order in a region: w m f m w m f m w m f m (w = sliding window attention,
    f = full attention, m = MoE).  `pool` = at the mid PEs, from sending q/k/v to the KV pool until the attended value is
    back (csl/mid.csl, stats 4 -> 5), median over the PEs that send a query; it is taken at the last attention block, a full one."""
    z = np.load(RAW / "gptoss20b_wafer-hw-003_stamps.npz", allow_pickle=False)
    ctx = dict(long_8000=8_000, long_32000=32_000, long_64000=64_000, long_130000=130_000)
    tokens = json.load(open(RAW / "gptoss20b_cycles-per-token.json"))
    rows = []
    for name in ["chat_lisbon", "long_8000", "long_32000", "long_64000", "long_130000"]:
        rec = tokens["wafer-hw-003"][name]
        s = z[f"{name}.3.stream"]                  # region 3: layers 18-23 then the vocabulary head
        ends = s[:, 8:]
        blocks = [int(np.median(delta(ends[:, b], ends[:, b - 1]))) for b in range(1, 12)]  # blocks 1 .. 11 of 12
        kinds = list("mfmwmfmwmfm")
        mid = z[f"{name}.3.mid"]
        pool = delta(mid[:, 5], mid[:, 4])
        pool = pool[(pool > 0) & (pool < 10**6)]
        rows.append(dict(context=rec["n_prompt"] + rec["n_generated"],
                         full_attention_block=int(np.median([b for b, k in zip(blocks, kinds) if k == "f"])),
                         window_attention_block=int(np.median([b for b, k in zip(blocks, kinds) if k == "w"])),
                         moe_block=int(np.median([b for b, k in zip(blocks, kinds) if k == "m"])),
                         kv_pool_round_trip=int(np.median(pool))))
    # whole token without an accepted guess: version 1 ran without guesses (hw-001 / hw-002); version 2 from the first
    # generated token of each turn in hw-005 (the interval in which no guess can have been accepted yet)
    v1 = {v["n_prompt"]: v["cycles_per_token"]["median"] for r in ("wafer-hw-001", "wafer-hw-002") for v in tokens[r].values()}
    v2 = {v["n_prompt"]: v["cycles_per_token"]["first"] for v in tokens["wafer-hw-005"].values()}
    v3 = {v["n_prompt"]: v["cycles_per_token"]["first"] for v in tokens["wafer-hw-003"].values()}
    return dict(layers=24, full_attention_layers=12, blocks=rows, token_cycles_v1_no_guesses=v1,
                token_cycles_v2_hw003_first=v3, token_cycles_v2_hw005_first=v2)


def qwen():
    """b16-session-hw-003: the 44,352-position program without drafts, one conversation from position 0 to the limit; medians of
    cycles per pass over 1,024 positions (measured).  GDN and MLP blocks do not depend on the context (measured at 5 depths:
    10,719-10,734 and 9,056-9,069 cycles, kv-pages.md section 7.1), so
        attention_block(c) = (pass(c) - pass(short)) / 16 + 18,491        (derived; 18,491 measured at positions 0..31)
    The rc2 pool (136 pages per group) has direct measurements of the attention block at 5 depths; they are kept apart."""
    d = json.load(open(RAW / "qwen38_b16-session-hw-003_by-position.json"))
    short = d["turn1_by_position"][0]["median"]
    rows = []
    for r in d["by_position"]:
        lo, hi = r["positions"]
        rows.append(dict(context=(lo + hi) // 2, token_cycles=r["median"],
                         attention_block=round((r["median"] - short) / 16 + 18_491)))
    rc2 = [dict(context=c, attention_block=a, gdn_block=g, mlp_block=m, region_pass=p) for c, a, g, m, p in [
        (31, 18_491, 10_719, 9_061, 347_779), (1_025, 22_247, 10_719, 9_059, 363_064), (4_097, 34_514, 10_721, 9_056, 411_925),
        (9_217, 55_143, 10_724, 9_061, 494_940), (18_433, 91_581, 10_734, 9_069, 640_830)]]
    return dict(layers=64, full_attention_layers=16, gdn_layers=48, token_cycles_short=short, gdn_block=10_719, mlp_block=9_061,
                attention_block_short=18_491, attention_block_without_kv_scan=12_100, blocks=rows, rc2_pool=rc2)


def dsv2():
    """region1-hw-001: blocks of one full region at several depths (measured; pool kernels before the rewrite of 3 December).
    wafer-hw-005: the whole model, plain decoding, cycles per token (measured).  For the production kernels
        attention_block(c) = 9,543 + (token(c) - token(short)) / 27       (derived; 9,543 measured at position 0)"""
    reg = json.load(open(RAW / "dsv2lite_region1-hw-001.json"))
    w = json.load(open(RAW / "dsv2lite_wafer-hw-005.json"))["prompts"]
    it = w.items() if isinstance(w, dict) else [(p.get("name", i), p) for i, p in enumerate(w)]
    short = float(np.median([p["cycles_per_token"] for k, p in it if p["prompt_tokens"] < 200])) \
        if any("prompt_tokens" in p for _, p in it) else None
    rows = []
    for k, p in it:
        n = p.get("prompt_tokens") or int(str(k).split("_")[1]) if not str(k).startswith("a_") else None
        if n:
            rows.append(dict(context=n, token_cycles=p["cycles_per_token"]))
    if short is None:
        short = float(np.median([p["cycles_per_token"] for k, p in it if str(k).startswith("a_")]))
    for r in rows:
        r["attention_block"] = round(9_543 + (r["token_cycles"] - short) / 27)
    return dict(layers=27, full_attention_layers=27, token_cycles_short=short, mlp_block=6_210, attention_block_short=9_543,
                attention_block_without_kv_scan=9_543 - 3_130, blocks=rows,
                region1=[{k: r[k] for k in ("t", "attention_block", "mlp_block", "pass_total")} for r in reg["positions"]])


def main():
    out = dict(clock_hz=CLOCK, gptoss20b=gptoss(), qwen38_27b=qwen(), deepseek_v2_lite=dsv2())
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["gptoss20b"], indent=0)[:2600])
    print(json.dumps(out["deepseek_v2_lite"])[:1500])
    q = out["qwen38_27b"]["blocks"]
    print([(r["context"], r["attention_block"]) for r in q[::6]], q[-1])


if __name__ == "__main__":
    main()
