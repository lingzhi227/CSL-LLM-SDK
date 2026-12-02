# Engine emulator: the 64 layers in numpy with the engine's numerics

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the far KV pools (its context was 18,496 positions). rc3 builds them: 44,352 positions: see [architecture](architecture.md#7-the-paged-fp8-kv-cache).

`host/emu_device.py` is a device for the host loop (the [host.md](host.md) contract: `reset()`,
`forward(h_bits, position)`) that runs every decoder layer as `ref/real_layer.layer_step`: the engine's
numerics and summation orders, with the checkpoint's weights mapped by `gen/weights.py`. Its purpose: find out
without hardware whether a device with the engine's numerics passes the gate
([numerics and quality §3](numerics-and-quality.md#3-the-cpu-reference-gate)). If the emulator fails, the wafer
will too. The verdicts in this note apply the gate's strict, tie-aware rule: the device's token must be one of
the CPU reference's exactly tied maxima, with the reference fed the device's own prefix.

| File | Does |
|---|---|
| `host/emu_device.py` | `EmuDevice`: per-layer state (GDN: 16 band states; attention: K/V cache), `forward`, `trace`; `prepare` (the cell tiles cache) |
| `ref/cell_tiles.py` | the cell sums (FP8 tiles, per-cell sequential f32 sums, scale, A.reduce / B.reduce), bit-identical to `ref.region_gdn.cell_partials` + `line_sum`, ~40x faster (input-major codes, threads) |
| `ref/real_layer.py` | one layer; `gdn_ba_sums` = the b / a path in the band-row-32 cells |

The analysis scripts behind the measurements below (the fast-vs-reference cell-sum check, the per-step gate
table, per-layer drift of two traces, logit noise, per-layer local errors with teacher forcing, the
attention-core variants, the region-order check) are development-tree tools, not in this release. In this
release, `tests/long_oracle.py` applies the gate to a run
([developer guide §8](developer-guide.md#8-the-cpu-reference-gate)).

```
python3 -m host.emu_device prepare --model MODEL --cache CACHE            # once: 64 layers, ~25 GB, ~1 min
python3 -m host.generate --model MODEL --workload host/workloads/sunny_morning.json \
    --device emu --emu-cache CACHE --trace emu-trace.npz --out emu.json
python3 -m host.generate ... --device reference --force emu.json --trace ref-trace.npz --out oracle.json
```

The third command is the oracle mode: the CPU reference is fed the emulator's generated ids.

## Numerics emulated (per layer, one position)

Every reduction order is the **region plan's** (`EmuDevice(plan=...)`, `host/generate.py --emu-plan PLAN.json`;
default `ref.real_layer.production_plan()`, the production region program,
`gen/mlp.py --W 320 --H 544 --gdn gmgmgmam*4 --centre --attn-NR 136`): the A.reduce / B.reduce / norm.reduce trees
with centre roots and the head / cell coordinates, the GDN state blocks' norm root (`plan.band`), the attention
band and its paged KV pool (`plan.attn.pool`: 136 pages × NR 136, FP8 = 18,496 positions per KV group;
[kv-pages.md](kv-pages.md)). A check compared the emulator's layers bit for bit with
`ref.region_gdn.region_order` (the composition the region programs are tested against), with the real weights at
full size: region 0, blocks gmgmgmam, positions 0 and 1. (The first runs below used `slice_plan(W, H, 1)`, edge
roots, and are marked so.)

* exact head-row RMSNorm (`ref.mlp_slice.norm_order`: halving sums per head, norm.reduce order, Newton rsqrt),
  n = bf16((h·r)·(1 + w))
* FP8 128-group quantization of n, cell tiles (16 inputs per A cell, 16 / 32 per B cell), sequential f32 cell
  sums, f32(f32(s_x·s_w)·2^16) scale, A.reduce / B.reduce tree orders
* GDN: `ref.gdn.band_engine` per key-head band (conv, LUT SiLU, q/k norms, `gates.csl` beta / decay, the state
  block's engine order, gated norm, FP8 out-projection operands); b / a: `ref.real_layer.gdn_ba_sums` (below)
* attention: `ref.region_attn.attention_block` (band norms, device RoPE, cache, the core, sigmoid gate, FP8
  operands)
* MLP: LUT SiLU·up, 128-group quantize, down tiles; residuals h = bf16(h + bf16(sum))

**b / a (in_proj_b / in_proj_a, BF16 weights)**, `ref.real_layer.gdn_ba_sums(n, w_ba)`: the heads send the
unquantized bf16 n to the cells of band row 32 (region row 32 + 34 kb); cell (row, j) holds W[o][16j + c] for
o = [b 3kb, b 3kb+1, b 3kb+2, a 3kb, a 3kb+1, a 3kb+2] and computes
`acc[o] = 0; for c in 0..15: acc[o] = f32(acc[o] + f32(w[o][16j+c] · n[16j+c]))` (the bf16 × bf16 products are
exact in f32); the 320 partials go through A.reduce; the band rounds the sums to bf16. Weight layout in the cell
(`gen/weights.ba_cell_words`): the GDN block's mixer A-tile slot (256 words), word 6c + o = bf16 bits of
W[o][16j + c], words 96..255 zero.

## Verdict on sunny_morning with the earlier attention core

**With the production order and the earlier attention core (`unnormalized` below), the engine's numerics fail
the strict rule at one step** (generated index 15, position 42): the device's argmax is 64190 by one bf16 step
over 1814 (17.375 vs 17.25), the oracle's is 1814 by one step (17.5 vs 17.375; unrounded 17.491 vs 17.360). All
other 38 steps pass. This is the step where an earlier CS-3 run went 1814 → 64190. The region-0 wafer run
(layers 0..2, 32 positions, CS-3) is bit-exact against this emulator, so the emulator is the device's numerics
model.

The pass or fail of this rule is decided by chance at the steps where the oracle leads by one bf16 step (here
15, 18 and 23; unrounded oracle margins 0.13, 0.12, 0.03): any device that is not bit-identical to the oracle
shifts the unrounded top-2 margin by σ ≈ 0.17 (all variants below), and the model amplifies any bit-level
difference to the same ≈ 4 % relative L2 at layer 63. The torch reference itself does the same: its chunked
prefill against the sequential oracle differs at position 28 by 0.26 % after layer 3 (emulator 0.28 %) and
**4.4 % in the final normed h** (emulator 4.2 %), and it ties exactly at steps 15 and 18 (it passes there only
by the lowest-index rule). No numeric change short of bit-identity with the oracle's CPU arithmetic makes the
strict rule pass reliably; the variants below move the coin flips, not the noise.

## Production order and attention-core variants

The engine's attention core is `eager_kernel` (`csl/attn`, `ref.attn.engine_order`; bit-exact on the CS-3 in run
`region-attn-eager-mp-hw-001`), and the emulator uses it. The table below was measured with the earlier core as
the default: that core is the `unnormalized` row; the `eager_kernel` row is the current engine.

All variants are forced on the same ids, with the production plan. Attention local error by teacher forcing;
drift = relative L2 of h after layer 63 against the oracle (median over the decode positions); σ = standard
deviation of the unrounded top-2 margin shift over the 39 steps. Logits bf16 [unrounded].

| variant | attention local error median / p90 / max | drift L63 | σ | step 15: 1814 / 64190 | step 18: 733 / 42166 | strict rule |
|---|---|---|---|---|---|---|
| oracle | | | | 17.5 [17.491] / 17.375 [17.360] | 17.25 [17.230] / 17.125 [17.106] | |
| unnormalized (the earlier engine core) | 1.7 % / 2.5 % / 4.3 % | 3.8 % | 0.174 | 17.25 [17.263] / **17.375** [17.358] | 17.125 / 17.0 | **FAIL** (15) |
| s_bf16 | 0.86 % / 1.4 % / 2.1 % | 4.0 % | 0.164 | 17.25 / 17.25 (tie → 1814) | 17.375 / 17.0 | pass |
| eager_kernel (= the engine) | 1.0e-6 / 0.16 % / 1.9 % | 4.0 % | 0.178 | 17.375 [17.355] / 17.375 [17.427] (tie → 1814) | 17.25 [17.248] / 17.25 [17.282] (tie → 733) | pass (index rule at 15, 18) |
| eager_attn | 4.4e-7 / 0.13 % / 1.9 % | 4.0 % | 0.180 | 17.375 / 17.25 | 17.125 [17.149] / **17.25** [17.250] | **FAIL** (18) |
| edge order (earlier) | 1.7 % (edge teacher) | 4.0 % | 0.165 | tie → 1814 | tie → 733 | pass |

* `s_bf16`: the earlier core with the reduced score of every position rounded to bf16 on the softmax PE
  (Veltkamp) before the max / exp. Halves the attention error.
* `eager_kernel`: the eager dtype chain in the kernel's dataflow and summation orders: s rounded to bf16 as
  above; e = 2^15 exp(s − m) (f32, the global max); l = the lsum tree, r = 1/l (owner's Newton) **sent back to
  the softmax PEs before PV**; p = bf16(e·r) (Veltkamp), PV with 2^15·p as the f16 operand (exact),
  o = bf16(acc·2^-15) (no 1/l after PV). It equals `ref.attn.eager_bf16` bit for bit on synthetic inputs and
  brings the attention local error to the GDN mixer's size (GDN: 1.2e-5 / 0.14 % / 1.1 %). It is the smallest
  change with that property: `s_bf16` alone leaves 0.9 %; the normalized bf16 p (which needs l before PV) is the
  other half.
* `eager_attn`: `ref.attn.eager_bf16` (numpy f32 matmul orders), the upper bound of eager fidelity.
* None of them changes the drift after layer 63 (≈ 4 %) or σ: the drift is already 0.15 % after layer 1 and
  0.46 % after layer 2, before the first attention layer, from the GDN state (bit-exact locally at the first
  positions, 1e-5 .. 1e-3 later) and FP8 code flips that the network amplifies.

## Results: sunny_morning, edge-root order

These runs used `slice_plan(W, H, 1)` (edge roots), not the production plan, and the earlier attention core;
the centre-order results are in the previous section.

**Strict rule: pass.** The emulator, prefilling one position at a time and decoding greedily, produced 39 tokens
to EOS, identical to the workload's expected ids (the chunked CPU reference and two CS-3 runs). The torch
reference device in oracle mode on these ids has the emulator's token among its tied maxima at all 39 steps; at
every step the oracle's logit of the emulator's token equals its maximum.

| step (position) | token | oracle ties | oracle gap | emulator gap |
|---|---|---|---|---|
| 0 (27) | 760 | 760 | 0.25 | 0.375 |
| 11 (38) | 11 | **11 = 13** | 0 | 0.125 |
| 12 (39) | 46040 | 46040 | 0.25 | 0.25 |
| 15 (42) | 1814 | 1814 | 0.125 | **0** (1814 = 64190, lowest index) |
| 18 (45) | 733 | 733 | 0.125 | **0** (733 = 42166, lowest index) |
| 23 (50) | 27323 | 27323 | 0.125 | 0.5 |
| 32 (59) | 59505 | **43405 = 59505** | 0 | 0.25 |
| 35 (62) | 24832 | **24832 = 91491** | 0 | 0.125 |
| other 31 steps | | single id | 0.375 .. 14.6 | |

**The pass is narrow.** The emulator's top-2 gap differs from the oracle's by −0.5 .. +0.375 (distribution over
the 39 steps: −0.5 ×1, −0.25 ×3, −0.125 ×9, 0 ×8, +0.125 ×14, +0.25 ×3, +0.375 ×1). At steps 15 and 18 the
oracle leads by one bf16 step (0.125) and the emulator ties exactly; the lowest-index rule happened to pick the
same id. A step with a 1-step oracle lead fails when the emulator's gap moves by ≤ −0.25 (4 of 39 here) and is
decided by the index order when it moves by −0.125 (9 of 39). sunny_morning has 3 such steps; longer replies
will have more. For calibration, the torch reference against itself (chunked prefill vs this sequential oracle,
steps 0..32 where the ids agree) moves the gap by the same amounts (−0.5 ×1, −0.375 ×1, −0.25 ×2, −0.125 ×8,
0 ×11, +0.125 ×6, +0.25 ×2, +0.375 ×2): the engine's numerics are as far from the oracle as the chunked reference
is.

**Logits** (the host head on both traces' layer-63 outputs): per step the emulator's logit of its token differs
from the oracle's by 0 .. 0.25 (median 0.125, one bf16 step at 16..32); the largest difference over the
vocabulary is 0.33 .. 0.61 (1.5 at the first step); relative L2 of the logit vector 2.2 .. 5 % (8 % at the first
step).

**Per-layer drift** (h after each layer, emulator vs oracle on the same ids), median over the 39 decode
positions:

| after layer | 0 (g) | 3 (a) | 7 (a) | 15 (a) | 31 (a) | 47 (a) | 63 (a) |
|---|---|---|---|---|---|---|---|
| rel. L2 | 1e-5 | 0.36 % | 0.84 % | 1.2 % | 2.1 % | 2.4 % | 4.0 % |

At position 27 (the last prompt position) the largest bf16-code distance over the values with |h| ≥ 1 % of
max |h| grows from 1 (layer 0) to 5 (layer 3), 19 (15), 29 (31), 42 (47), 62..108 (51..63); 4–5 % of the values
stay bit-equal from layer 10 on. The relative error grows by a median 0.043 % per GDN layer and 0.066 % per
attention layer (48 GDN layers ≈ 2.4 %, 16 attention layers ≈ 1.6 % of the 4 % at layer 63). At three prompt
positions (24..26: `<think>`, `\n\n`, `</think>`) layer 63 differs by 11–22 %; these positions only feed the
caches.

**Runtime** (a 28-core host, 28 threads): 28 s per position (64 layers; GDN layer ≈ 0.3 s, attention layer
≈ 0.9 s), 2,024 s for the run; the cell tiles of the 64 layers are 25 GB of memory-mapped codes.

**Local errors** (teacher forcing, edge order): every block gets the oracle's input (its state built from the
oracle's inputs with the engine's numerics); block output vs the oracle's, relative L2 over all 66 positions:

| block | median | p90 | max |
|---|---|---|---|
| attention mixer | 1.7 % | 2.5 % | 4.3 % |
| GDN mixer | 1.2e-5 | 0.14 % | 1.1 % |
| MLP (after GDN / attention) | 4e-7 | 0.015 % | 1.2 % |

With the earlier core the attention mixer dominates: its local error grows with depth (decode medians 0.18 % at
layer 3, 0.7 % at 7, 1–2.5 % from layer 15 on). That core keeps s and l in f32 and p in f16 and normalizes after
PV, while the eager reference rounds s and p to bf16 ([attn-core.md](attn-core.md): that core is 4–7× closer to
float64 than eager), so most of this is the reference's own rounding. The `eager_kernel` core of the previous
section follows the eager rounding and brings this error to the GDN mixer's size.
