#!/usr/bin/env python3
"""First-order answer to "when do I add a GPU, when a WSE-3?" from our measured parts and the published averages of a real agent trace.  MODELLED: no queueing, no cost, no energy, one model at a time.

Agent trace: GitHub Copilot sessions, June 2026, Azure Public Dataset, CC-BY 4.0 (arXiv 2608.00101): sums over 9.3 M model calls from the dataset's README; the share of time from the paper, section 4.2.
Qwen3.8-27B, 16 full-attention layers: 4,096 B of KV per position and layer on a GPU (16 bit), 2,112 B on the wafer (FP8).  Run from analysis/."""
import csv
import json

import placement as p

CALLS = 9.3e6
PROMPT, OUT, NEW = 631.4e9 / CALLS, 4.91e9 / CALLS, (631.4e9 - 540.95e9) / CALLS          # tokens per call: whole prompt, written, not cached
GAP_S = 46.5                                                               # seconds between two model calls of a session, mean over 1.77 M calls of the trace, pauses over an hour cut off [computed, sim/traces.py]:
#                                                                            after a tool 11 s (median 1.3 s, 91 % of the calls), after the user 385 s (median 150 s)
KV_GPU, KV_WAFER = 16 * 4096, 16 * 2112                                                    # bytes per position
CARD = {"A100 40 GB": (35e9, 1107e9), "A100 80 GB": (74e9, 1398e9)}                        # memory left for KV [ASSUMED]; bytes/s of our scan for several conversations at 44K [measured, G2: batch 4 and 16]
WAFER_KV_POSITIONS = 883_350 * 49_152 * (1.50e9 / (48_400 * 49_152)) / KV_WAFER            # a wafer used for nothing but KV, as densely as our Qwen3.8 pool (63 % of the SRAM) [MODELLED]
WAFER_SCAN_S = 16 * (111.3 + 2 * p.SUBPOOL_US) * 1e-6                                       # all layers once, at full depth

rows = []
print(f"one call of the trace: prompt {PROMPT / 1e3:.1f}K tokens, of which {NEW / 1e3:.1f}K not cached; {OUT:.0f} written; reading : writing = {NEW / OUT:.0f} : 1\n")
print("1. Devices that only hold and scan KV (Qwen3.8): how many positions can one serve when every conversation wants r tokens/s?")
for name, (cap, bw) in CARD.items():
    print(f"   {name}: full at {cap / KV_GPU / 1e3:.0f}K positions; memory can be read completely {bw / cap:.0f} times per second, so above that r the card cannot be filled")
print(f"   wafer used only for KV: {WAFER_KV_POSITIONS / 1e3:.0f}K positions at any r up to {1 / WAFER_SCAN_S:.0f}")
for r in (10, 20, 30, 50, 100, 200, 300, 400):
    n = {k: WAFER_KV_POSITIONS / min(cap / KV_GPU, bw / KV_GPU / r) for k, (cap, bw) in CARD.items()}
    rows.append(dict(tokens_per_s_per_conversation=r, **{f"{k} per KV wafer": round(v, 1) for k, v in n.items()}))
    print(f"   r = {r:3d}: one such wafer = " + ",  ".join(f"{v:4.1f} x {k}" for k, v in n.items()))

G = {"Qwen3.8-27B": ("s1-qwen-4x40-001", "4 x A100 40 GB"), "GPT-OSS-20B": ("s1-oss-40-002", "1 x A100 40 GB")}      # vLLM 0.19, gpu/vllm_serve.py
served = {m: json.load(open(p.ROOT / f"data/gpu/{f}.json")) for m, (f, _) in G.items()}
write_g = {m: {r["conversations"]: r["ms_per_step"] for r in d["write"] if r["context"] == 65536 and "ms_per_step" in r} for m, d in served.items()}
read_g = {m: next(r for r in d["read"] if (r["old"], r["new"]) == (58112, 9728)) for m, d in served.items()}                            # 9.7K new tokens after 58K old ones: the average call of the trace.  (Qwen's rows with
#                                                                                                                                         old 0 / 9728 and old 32768 of that run hit leftovers in the cache and are not used)
ms_w = {"Qwen3.8-27B": p.placements(65536, 10, "1x40")["best mix"][0] / 1e3, "GPT-OSS-20B": 0.659}      # ms per token at about 64K tokens: wafer + one A100 over a 10 us link [composed]; wafer alone [measured]
read_w = {"Qwen3.8-27B": (40417 - 8192) / (25.9 - 4.2), "GPT-OSS-20B": (130000 - 32000) / (20.6 - 4.2)}   # tokens/s the wafer reads at depth, from measured prompts (Qwen: between 8K and 40K, GPT-OSS: between 32K and 130K)
print("\n2. What one agent call costs, one conversation at a time")
for m in ms_w:
    rw, ww, rg, wg = NEW / read_w[m], OUT * ms_w[m] / 1e3, NEW / 9728 * read_g[m]["difference_s"], OUT * write_g[m][1] / 1e3
    print(f"   {m}: wafer reads {rw:.1f} s ({read_w[m]:.0f} tokens/s) and writes {ww:.1f} s, {100 * rw / (rw + ww):.0f} % of its time is reading.   {G[m][1]}: reads {rg:.1f} s ({9728 / read_g[m]['difference_s']:.0f} tokens/s after 58K old ones), writes {wg:.1f} s")
    print(f"       call: wafer alone {rw + ww:.1f} s;  GPU reads, wafer writes {rg + ww:.1f} s (moving the new KV not counted);  GPUs alone {rg + wg:.1f} s")
    b = max(write_g[m]); print(f"       GPUs with {b} conversations: {write_g[m][b]:.1f} ms per token each = {1e3 / write_g[m][b]:.0f} tokens/s each, {1e3 * b / write_g[m][b]:.0f} together; writing one call {OUT * write_g[m][b] / 1e3:.1f} s")
    print(f"       calls per hour and wafer: {3600 / (rw + ww):.0f} if it reads and writes, {3600 / ww:.0f} if it only writes")

m, kv, U = "Qwen3.8-27B", PROMPT * KV_GPU, 100
ww, rg, wg = OUT * ms_w[m] / 1e3, NEW / 9728 * read_g[m]["difference_s"], OUT * write_g[m][16] / 1e3
print(f"\n3. {U} sessions, Qwen3.8-27B; {GAP_S:.0f} s between the calls of a session (user and tools), average load, no waiting in queues, no bursts")
print(f"   KV of a session at {PROMPT / 1e3:.0f}K tokens: {kv / 1e9:.1f} GB in 16 bit, {PROMPT * KV_WAFER / 1e9:.1f} GB in FP8; all {U}: {U * kv / 1e9:.0f} GB")
cyc = GAP_S + rg + ww
print(f"   GPU nodes read, wafers write: a call {rg + ww:.1f} s, {U * (rg + ww) / cyc:.0f} sessions in a call; busy wafers {U * ww / cyc:.1f} (one conversation at a time) or {U * ww / cyc / 4:.1f} (four, not built); busy nodes of four A100 for reading {U * rg / cyc:.1f}")
cyc = GAP_S + rg + wg
print(f"   GPU nodes alone, 16 conversations each: a call {rg + wg:.1f} s, {U * (rg + wg) / cyc:.0f} sessions in a call; busy nodes {U * wg / cyc / 16:.1f} for writing and {U * rg / cyc:.1f} for reading")
with open(p.ROOT / "data/derived/sizing.csv", "w", newline="") as f:
    o = csv.DictWriter(f, list(rows[0])); o.writeheader(); o.writerows(rows)
