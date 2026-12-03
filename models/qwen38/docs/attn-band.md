# Attention band: the row ends of one KV group around the attention core

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the far KV pools (its context was 18,496 positions). rc3 builds them: 44,352 positions: see [architecture](architecture.md#7-the-paged-fp8-kv-cache).

This note describes the attention mixer's row ends: the band of one KV group that turns the A-phase sums
into q, k, v and the gate (RMSNorm, partial RoPE), feeds the attention core, and turns its output into the
FP8 input of the out-projection. It follows the band from its standalone test to the release program:

* §1-§7: the standalone band test (simulator, SDK 2.10.1, `--arch=wse3`). One KV group, 112 row ends + the
  attention core (8 × 8 cache PEs, 64 positions), 4 decode steps in one launch: every row-end value, the FP8
  operands and scales at the out-projection row ends, and the core's o/ob are **bit-exact** against
  `ref.attn.band_engine_order`; **8,791 cycles** from the A-phase sums at the row ends to the quantized
  o-projection input at the out-projection row ends. This test did not run on the CS-3.
* §8-§10: the band in the region program, with a cache grid behind it; run on the CS-3 (§10).
* §11: the paged FP8 KV cache behind the band ([kv-pages](kv-pages.md)), which is the form the release
  program uses.

| File | Contents |
|---|---|
| `gen/attn_band.py` | band geometry (row roles, dim slices), routes (gather chains, packet and output paths, landing), colors and resources, layout + `spec.json` |
| `csl/attn/band_math.csl` | row-end arithmetic: bf16 RNE, sum of squares (tree), normalize, RoPE, sigmoid, f16 |
| `csl/attn/region_band.csl` | the band row end in the region program (§8-§11) |
| `csl/attn/rope_math.csl` | cos / sin of the position on the RoPE rows (§9) |
| `framework/csl/lib/reduce_op.csl` | line reduce with a per-call op (sum or max) on the collectives cfg/res structs |
| `gen/region_attn.py` | the band and its KV pool in the region (§8, §10, §11) |
| `ref/attn.py` | `band_engine_order` (bit-exact), `band_host_inputs`; `engine_order(..., col_dims)` for any slice-to-column map |
| `ref/rope.py` | the device's cos / sin, op for op |

The standalone band program (`band.csl`: q / k / v / gate roles, band tree + broadcast, gather chain, ob
receive, FP8 quantize and landing), the grid core it feeds (`cache.csl`, packet layout `'vkq'`, `pk.oret`: the
owner returns ob to the row ends) and the band's component tests (the Transformers eager chain from the pinned
source with torch, and the device run: exactness, accuracy against eager and float64, cycles) are in the
development tree, not in this release.

## 1. What the row ends compute (`Qwen3_5Attention.forward`, eager path, bf16 model)

For one KV group (query heads 6g..6g+5, KV head g), per decode step at position t:

```
qp    = bf16(q_proj sums)  viewed (6, 512) and chunked:  q = qp[:, :256], gate = qp[:, 256:]
q     = bf16( (f32(q)·rsqrt(mean(q²) + 1e-6)) · (1 + w_q) )        Qwen3_5RMSNorm, per head (256)
k     = the same with w_k on bf16(k_proj sums);  v = bf16(v_proj sums)
q, k  = RoPE on dims 0..63 (theta 1e7; text: the three mrope sections share position t):
        x[d] = bf16( bf16(x[d]·cos[d]) + bf16(−x[d+32]·sin[d]) ),  x[d+32] = bf16( bf16(x[d+32]·cos[d]) + bf16(x[d]·sin[d]) )
cache append k, v;  o = attention core (attn-core.md)
y     = bf16( bf16(o) · bf16(sigmoid(gate)) )                         attn_output * sigmoid(gate)
o_proj input: per 128-group (h, dims 0..127 / 128..255): s = max|y|·(1/448), FP8 E4M3 codes of y/s   (BlockFP8Linear)
```

A component test script runs exactly this with torch on the functions extracted from the pinned
`modeling_qwen3_5.py` (Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding, apply_rotary_pos_emb,
eager_attention_forward) and the quantizer lines of the CPU reference's `checkpoint.py` (`BlockFP8Linear`), and
writes the test inputs.

## 2. Placement

```
 x = 0 .. 8 (grid columns)                        x = 9: band (row ends)
 rows 0 .. 111   fillers: the packet path (attn.q,   slice group g = rows 14g .. 14g+13:
                 west then south) and the output       q0 g0 q1 g1 q2 g2 q3 g3 q4 g4 q5 g5 k v
                 path (attn.done, north then east)     group g holds dim slice c = 7 − g
 rows 112 ..     cache grid (core), slice group g in column XG[g] = [0 1 2 3 5 6 7 8][g], softmax column 4
```

* **Row roles.** A row end holds the 32 A-phase outputs of one (role, slice): q_proj rows of head h
  (the q half of its 512), the gate rows of the same dims, or k_proj / v_proj rows; the A-phase
  weight rows are permuted at load time to this order. 8 slice groups × 14 = 112 of the band's 136
  rows (24 spare).
* **Dim slices** (shared with the cache columns): slice 0 = dims 0..15 and 32..47, slice 1 = 16..31
  and 48..63, slice c ≥ 2 = 32c .. 32c+31. Every RoPE pair (d, d+32) is inside one row end, so RoPE
  needs no exchange; only slices 0 and 1 rotate. The cache core only needs some fixed partition of
  the dims, so any slice map works (`ref.attn.engine_order(col_dims=...)`).
* **Paths.** Slice group g's packet leaves its v row end (row 14g+13) west along that row and
  turns south into grid column XG[g]; the owner of that column (top cache row) returns ob north up
  the same column, east along row 14g and down the group's rows. XG increases with g, so the 8
  packet paths never cross each other, nor do the 8 output paths (each pair on one color).

## 3. Dataflow per decode step

| # | where | what |
|---|---|---|
| 1 | band root (row 56) | go word on band.bc; every row end starts after an equalizing wait (spread ≤ 16 cycles) |
| 2 | q, k rows | x = bf16(sums) (Veltkamp, straight from the input words), Σx² (exact squares, 5-level halving tree) into slot h / 6 of a 12-vector |
| 3 | band | **band.tree** phase 1 (sum, two-level tree over 112 rows, segment 10, centre root) + **band.bc** of the 12 totals |
| 4 | q, k rows | r = rsqrt(total/256 + 1e-6) (scalar Newton), xn = bf16((x·r)·(1+w)); slices 0, 1: RoPE (3 bf16 roundings as eager); f16 |
| 5 | slice group | **band.gather**: q0 → q1 → … → q5 → k → v, each sends its own 16 words then forwards; v sends [v \| k \| q5 … q0] on attn.q |
| 6 | grid | attention core (packet layout `'vkq'`); the owner sends ob[0..5][slice] (192 f32) on attn.done |
| 7 | gate rows | s = bf16(sigmoid(bf16(gate))) (computed during the core), y = bf16(ob[h]·s), absmax into slot 6·half + h |
| 8 | band | band.tree phase 2 (max, same tree) + band.bc of the 12 group maxima |
| 9 | gate rows | scale = max·f32(1/448), FP8 operands of y (`csl/lib/fp8.csl quantize_f16`); keep operands 0..15, send [scale \| operands 16..31] to the q row above (**band.land**) |

**Out-projection input** (the layout the region program uses, §8): 16 FP8 operands (as the B-phase f16 operand, E4M3·2^-8) plus
1 group scale per row end, on the band's 96 q and gate rows (384 of a region's 544 rows for the
4 groups). Gate row (h, c) holds dims slice(c)[0:16], the q row above it slice(c)[16:32]; a
128-group (h, half) is the 8 row ends of slices 0–3 (4–7) of head h, so every row end carries
exactly one scale, as the MLP B packet [scale, 16 f16 pairs]. The landing is one hop. 12 inputs per
row (6144 / 512) would make most row ends straddle two 128-groups (two scales, two partial sums in
the B tile); 16 per row costs the B tile 16 × 16 instead of 12 × 16 weights per PE.

## 4. Numerics

* q, k, v (after norm and RoPE), the f16 packet segments, the band tree totals and maxima, sigmoid,
  o·sigmoid, the scales, the FP8 operands and the landed operands are checked **bit for bit**
  against `ref.attn.band_engine_order` (and o, ob of the core against `engine_order`).
* o·sigmoid keeps f32 subnormals (the PE's @fmuls / @fsubs do not flush them; the reference flushed
  them until a full-size CS-3 run with random weights gave 8 subnormal y, `rfar3-hw-003`). They
  quantize to ±0, so the out-projection and h are the same either way.
* Against the Transformers eager chain (same inputs): q, k and v after norm and RoPE are
  **identical** (0 of 6,144 / 1,024 / 1,024 values differ: the bf16 RNE points, the f32 products of
  bf16 values and the RoPE roundings are the eager ones; the different summation order of Σx² and
  the Newton rsqrt never changed a bf16 result here). sigmoid differs in 2 of 6,144 values by one
  bf16 ulp (exp polynomial 2.7e-6 + Newton 1/(1+e) vs torch's f32 sigmoid).
* Everything after the core differed from eager as the earlier core deviation implied (s, p, l in
  f32 / f16 instead of bf16, [attn-core](attn-core.md) §9; §5 has the counts of that build). The core now
  follows the eager dtype chain instead (next paragraph).

**Core numerics: the eager chain in the kernel's dataflow (the engine's numerics).** The
unnormalized core put the emulator's attention mixer at 1.7 % median local error against torch
(GDN: 1e-5), and with the production order the tie-aware gate failed on `sunny_morning` at step 15 by
one bf16 step ([emulator](emulator.md)). The core now computes the eager chain in the kernel's dataflow (a
variant first written for the emulator), which equals `ref.attn.eager_bf16` bit for bit on synthetic inputs;
`ref.attn.engine_order` is that variant (checked bit for bit by a script of the development tree), so the
region references and `host/emu_device.py` follow. Per decode step, all summation orders unchanged:

| where | eager chain (now) | before |
|---|---|---|
| softmax PE | s = bf16(Σ partial scores) (Veltkamp split, 3 ops) before the max and the exp | s in f32 |
| softmax PE | e = 2^15·exp(s − m) (f32), l_r = Σ_j e; l summed along the softmax column to the l root | the same, while PV ran |
| l root | r = 1/l (Newton), **multicast to every softmax PE on attn.rbc** (`share_r`) | r sent to the owner after p |
| softmax PE | p' = f16(2^15·bf16(e·r)): the bf16 probabilities, exact in f16; then the p packet | p' = f16(e), unnormalized |
| owner | o = acc·2^-15, ob = bf16(o) | o = acc·r, ob = bf16(o) |

The only new dataflow is the r broadcast, on the critical path between the exp and the p packet: one
color in the core registry (`attn.rbc`, the softmax column; the band never sees it) and, per softmax
PE, an input queue its other roles leave free (`gen/attn.rbc_resources`: mx.acc on ordinary rows,
mbc.in at the max root), one microthread, an output queue and a task. Memory: softmax PE +624 B
(code +696, data +12 B), cache PE −336 B (no r receive); at the grid's full-size parameters (R = 16,
NR = 8, 4 layers) softmax 11,328 B, cache 21,984 B, band 19,728 B low-section end.

Measured, all bit-exact against the new `ref.attn` (simulator unless noted):

| test | before | eager numerics |
|---|---:|---:|
| core c8r8n8 (component test, 8 steps): cycles per step, send → o ready | 5,015 | **5,856** |
| batched P = 2 (component test, 4 passes): cycles per pass | 9,335 | **10,180** |
| region band + core, 2 launches (component test of §8-§9, NL = 2, 2 steps each): band stage, sums out -> L.up words in | 8,975 | **9,805** |
| CS-3 region `gmgmgmam` 16 × 136, 3 passes (`region-attn-eager-mp-hw-001`): attention block | 13,870 | **14,661** |
| same: attention band stage (sums in → last L.up word) | 9,508 | 10,332 |
| same: GDN block / MLP block (unchanged) | 8,405 / 7,605 | 8,405 / 7,604 |

The ~840 extra cycles are the l reduce, the root's reciprocal and the r multicast, which used to
overlap with PV, plus the 6 ops of p = bf16(e·r) on the softmax PE.

## 5. Measured (simulator, build band-r8, medians of steps 1–3)

Critical path, in the band root's clock (per-PE TSC offsets solved from the go broadcast, the
column packet and the p packets; the band's raw TSCs differ by up to 333 cycles along its 112 rows),
from the equalized step start (A sums in place at every row end):

| event (slowest PE) | cycle | Δ | |
|---|---:|---:|---|
| Σx² of q, k rows ready, tree started | 380 | 380 | bf16 + square + 5-level tree (32 values) |
| norm totals at every row end | 883 | 503 | band.tree phase 1 (112 rows, segment 10, centre) + band.bc |
| normalized q, k in f16 (RoPE rows; others 373 after the totals) | 1,764 | 881 | rsqrt, ·r, ·(1+w), bf16; RoPE 9 ops ≈ 510; f16 |
| packets out of the v row ends | 2,025 | 261 | gather chain (8 × 16 words) |
| packet in at every cache PE | 2,055 | 30 | |
| *core*: QK done / global m / p in / PV done | 3,368 / 3,734 / 4,761 / 5,860 | | as [attn-core](attn-core.md) |
| ob sent by the owners | 6,797 | 4,742 | core, packet in → ob |
| ob at the gate rows | 7,287 | 490 | 192 words, up to 121 hops |
| y = bf16(ob·s), absmax ready | 7,686 | 399 | |
| group maxima at every row end | 8,174 | 488 | band.tree phase 2 + band.bc |
| FP8 operands ready, landing sent | 8,770 | 596 | scale_of + `fp8.quantize_f16` (32 values) |
| **landed at the q rows** | **8,791** | 21 | 9 words, 1 hop |

Pre-core 2,055 cycles (23 %), core 4,742 (54 %), post-core 1,994 (23 %). sigmoid(gate) (~1.4k)
runs after the norm totals, with 7.1k cycles of slack. In a first version it ran at the step start
and cost 1.4k on the critical path: 10 of the 12 band-tree leaders are gate rows, and a leader's
second tree stage is a local task, which cannot start while the PE is busy (10,215 → 8,791).

**At T = 4096** (1 KB per cache PE, 4,608 PEs, core model 6.2k sim / 6.6k CS-3, [attn-core](attn-core.md) §6)
the band adds the same ~4k: **~10.3k cycles per attention layer**, ≈ 165k cycles per token for the
16 full-attention layers (44 % of the 375k cycles per token that 2,000 tok/s would allow), if the packet and
output paths stay as short as here (§7, point 1).

**Accuracy vs the Transformers eager chain** (same inputs, 4 steps × 6 heads × 256):

| | differ / of | max \|Δ\| / max | |
|---|---:|---:|---|
| q after norm + RoPE | 0 / 6,144 | 0 | identical |
| new k, v | 0 / 1,024, 0 / 1,024 | 0 | identical |
| sigmoid(gate) | 2 / 6,144 | 3.9e-3 | 1 bf16 ulp |
| attention output (ob) | 4,515 / 6,144 | 1.3e-2 | core deviation (s, p, l not rounded to bf16) |
| o·sigmoid (bf16) | 4,330 / 6,144 | 9.8e-3 | |
| FP8 values | 1,103 / 6,144 | 7.1e-2 | 913 one E4M3 step, 170 more, 20 sign (values near 0) |
| group scales | 18 / 48 | 6.5e-3 | |

Against a float64 attention on the same bf16 q, k, v (then the eager bf16 sigmoid), the device's
o·sigmoid is within 5.8e-3 of max (the eager chain: 1.1e-2): the FP8 input differs from eager because
the device is closer to the exact attention.

## 6. Resources per role (one KV group)

| role | PEs | program | input queues | output queues | microthreads | local tasks |
|---|---:|---|---|---|---|---|
| q row end | 48 | band.csl | tree acc/fwd, bc, gather, landing (≤ 5) | tree, gather | tree, bc, gather, landing | 8 IDs per program |
| gate row end | 48 | band.csl | tree acc/fwd, bc, ob (≤ 4) | tree, landing | tree, bc, ob, landing | |
| k / v row end | 8 + 8 | band.csl | tree acc/fwd, bc, gather (≤ 4) | tree, gather (v: attn.q) | tree, bc, gather | |
| band root (row 56) | (1 q row) | | + sends bc | + bc | | |
| cache PE / softmax PE / filler | 64 / 8 / route-only (4,096 / 512 at T = 4096) | core | as [attn-core](attn-core.md) §2 (all six input queues) | | | |

The band program family allocates all six user input queues (2–7), output queues 2–5,
microthreads 2–6 and local tasks 8–15. **Colors:** band column 8 (band.tree 11/14 + 15/18,
band.bc 19, band.gather 0/1, band.land 2), the two paths attn.q 10 and attn.done 5 (global), the
core's 11 inside the grid; band and grid colors coincide but never meet on a PE (separate
registries, attn.q / attn.done reserved in the band's). **Memory:** a band PE is 10.7–12.4 KB in
this build (ELF; 4.3 KB runtime baseline, ~3 KB of multi-step test inputs and records).

## 7. Open points and proposals

1. **Production geometry** (§9 plans a folded grid; §11 replaces the grid with the paged pool). Here the
   cache grid is one strip right under the band and each slice's packet takes one L-shaped path. At T = 4096 the grid is 16 block columns wide
   ([attn-core](attn-core.md) §6): the packet of slice c has to reach 16 column heads. Options: 8 colors
   for 8 per-slice combs along the grid's head row (fits: the grid uses 11, the band column's
   colors can be reused there), or keep Gx = 1 (a 9 × 512 strip, longer column reductions, +1–2k).
   The owner of each slice should sit next to the band so the ob path stays short (here up to 121
   hops, ~240 of the 490 cycles).
2. **Row-end resources.** This kernel alone uses all six user input queues of a row end; the real
   row ends also host the A-phase reduce roots and the B-phase multicast roots (and the MLP/GDN
   row-end roles of other layers). Queues have to be rebound between layer kernels
   (`@queue_flush` + `encode_input_queue`) or the colors/queues shared across kernels; code size
   adds up per role (~5 KB here).
3. **Cheaper variants** (estimates, not built): absmax over per-half-band trees (56 rows) instead of the
   whole band (−200); ob sent as packed bf16 (96 words, −100); RoPE spread over 4 row ends per head
   (8 pairs each, −100); a deviation that folds the q norm factor into the scores (q leaves after
   ·(1+w), r_q scales the 6 scores at the softmax PE) would take the norm round trip off the q path
   (k still needs it before its append), ~−500, but changes q's bf16 rounding points.
4. **cos/sin** are host-loaded per step here (§9 computes them on the device); on the device they need a
   per-position source (table of 32 cos/sin pairs per position is 128 B × T per RoPE row end, or recurrences
   in f32).
5. **12 inputs per out-proj row** (the 512-row B phase) would need either straddling 128-groups (two
   scales per row end) or row ends with 12 / 8 values (11 rows per group, 132 per band); this design
   uses 16 per row on 96 rows.

## 8. Region-ready band (`gen/region_attn.py`, `csl/attn/region_band.csl`)

Same pattern as the GDN band in the region ([collectives](collectives.md) §12): the band column sits at
XB = XR + 1 next to the region row ends, the group's cache grid east of it.

* `csl/attn/region_band.csl` = `band.csl` with three changes: the step starts when the row end's 32 A
  sums arrive on **L.down** (a 32-word receive into this step's slot of `pkts`; no go word, no
  equalization, no ticker); **q and gate rows return [scale | 8 packed words] on L.up** (gate row:
  operands 0..15; q row: operands 16..31 of the gate row below, which still lands one hop north
  on band.land); f_run arms the first step. k, v and spare rows return nothing: the row end sends
  zeros with scale 1. The B packet of a q/gate row is [scale, 16 operands, 16 zeros].
* `gen/region_attn.AttnBand(XB, Y0, R, NR, T0, steps, c_down, c_up)` emits the band column (rows
  Y0 .. Y0+111) and the cache grid (x = XB+1 .., rows Y0+112 ..: the group's spare rows, R ≤ 24),
  the packet paths (east, then south into the grid column; grid columns decrease with the slice
  group so no two paths cross) and the output paths (north, west, down the gate rows). Both its
  registries reserve the region's link colors and `reserved=` (region routes inside the band area,
  as gen/region_band.Band); the band registry also reserves the core's attn.q /
  attn.done (their paths cross x ≥ XB). `lines()` gives the tiles, `path_routes(x, y)` the
  pass-through fillers.
* **Rows per KV group: 136** (112 band rows = 8 slice groups × [q0 g0 .. q5 g5 k v], then 24 spare);
  4 groups = 544 region rows.
* **Inputs per position:** w1 = f32(1 + w) of the q/k rows and, per step, cos and [−sin, sin] of the
  RoPE rows (slices 0, 1) are host-loaded in the band PEs' `pkts` (the device needs a per-position
  source); the cache length is the core's T0 (compile time) + step, the prefill K/V are host-loaded
  in the cache PEs.
* **Resources** (band PE program family): input queues 6/6 (tree acc/fwd, bc, gather, ob|landing,
  L.down; the gate rows' ob receive and the q rows' landing receive share one queue ID and one
  microthread, they never meet on a PE), output queues 5 (tree, bc, gather, landing, L.up),
  microthreads 6/6, tasks 9. Colors on the band column: 8 (tree 4, bc 1, gather 2, land 1) + the
  link 2 + the paths' attn.q / attn.done.

Standalone test (a component test of the development tree, not in this release: stand-in row ends at
x = 0 send the A sums on L.down and record L.up), build region-r8 (R = 8, NR = 8, T0 = 60, 4 steps, fabric
18 × 122, simulator at 4 threads): **PASSED, every band record, the 9 L.up words of every q/gate row (96 per
step) and the core's o / ob bit-exact against `ref.attn.band_engine_order`**.

| cycles (median of steps 1..3, max over the 96 up rows) | |
|---|---|
| row end: sums sent on L.down → last L.up word in (round trip, one TSC) | **9,025** |
| band test (§6) A sums → FP8 landed, for comparison | 8,791 |
| of which, band-local: bf16 sum of squares | 392 |
| norm tree + bcast + rsqrt + RoPE + f16 | 1,410 |
| gate rows waiting for ob (core) | 7,202 |
| gate multiply + absmax | 399 |
| maxima tree + bcast | 671 |
| quantize + send | 636 |

The +234 cycles over the band test are the link (32 words down, 9 words up, one hop each) and the
q rows' L.up send after their landing; the core still dominates. Step 0 (38,865) includes the
non-simultaneous memcpy launch of the band/grid programs (the stand-in rows' sums wait in the link).

`ref/region_attn.py` composes input_layernorm → attention (band + core order) → residual →
post_attention_layernorm → MLP → residual from `ref.mlp_slice` (norm), `ref.region_gdn` (A/B phases)
and `ref.attn.band_engine_order`; its host-only smoke run (W = 16, H = 136, one group) puts the
attention's B inputs on exactly the 96 q/gate rows.

## 9. Production pieces: run-time position, layer bases, device RoPE, folded grid

**Run-time position and layers** (the grid's `cache.csl` and `softmax.csl`, and `csl/attn/region_band.csl`). Every band and grid PE has a
host-written `ctl = [t0, l0]` (default `[T0, 0]`, so the older builds behave as before); step k serves attention layer
l at position t, then l += 1 and t += 1 when l wraps at NL (one token = the region's NL attention layers in order). No
compile-time position remains: T0 only sets the default and the capacity check (R·NR positions). A cache PE holds the
NL layers' blocks `kt[l]`, `vv[l]` (1 KB each at D = 32, NR = 8) and serves layer l at base offset l·D·NR (QK/PV DSD
views moved per step, append into the layer's block); the softmax PE recomputes the slot mask from t each step; the
band PE takes w1 of the layer from `pkts` (NL × 32 words, loaded once).

**cos/sin on the device** (`csl/attn/rope_math.csl`, emulated op for op in `ref/rope.py`). The RoPE rows (slices 0, 1:
6 q + 1 k rows each) hold their 16 inverse frequencies (model constants, loaded once) and compute, at the end of the
previous step (f_run for the first, off the critical path), theta = f32(inv·t) (the same single product as torch),
Cody–Waite reduction by pi/2 (P1..P3 8 bits each: exact for t < 65,536), Cephes sinf/cosf polynomials, quadrant select
by exact float floors, bf16. Against torch's path (a script of the development tree: Qwen3_5TextRotaryEmbedding of the
reference sources, f32 then `.to(bf16)`), all 65,536 positions × 32 frequencies:

| | cos | sin |
|---|---:|---:|
| theta = torch's freqs | bit-equal | bit-equal |
| device f32 vs float64 cos/sin(theta): max abs error | 1.1e-7 | 1.0e-7 |
| device f32, > 1 ulp from float64 (fraction) | 1.8 % (max 2.5 ulps; 30 ulps only at results ~4e-9) | 1.1 % |
| torch f32 vs float64 | ≤ 0.60 ulp | ≤ 0.60 ulp |
| **bf16 values differing from torch** (of 2,097,152) | **12** (t < 4096: 1) | **13** (t < 4096: 2) |
| torch's own bf16 ≠ bf16(float64) | 2 | 1 |

Effect on q/k: at those 25 (position, frequency) entries the two dims of that frequency change in about one element per
head, by ≤ 2 bf16 ulps of the input pair's magnitude (≤ 0.8 % of max |q|); elsewhere q and k after RoPE are bit-equal to
the eager chain (the region band test: `q_layer0_differs_from_eager` = 0). Cost ≈ 50 vector ops on 16 lanes per
RoPE row, off the critical path.

Standalone test of the two pieces (the region band test with two launches, build region-l2:
NL = 2 layers, 4 steps per launch, two launches on one compiled program with ctl = [58, 0] and [60, 0], the cache
carried across launches; layer 0 = the eager chain's data, layer 1 a bf16 transform): **PASSED, all 8 steps bit-exact**
against `ref.attn.band_engine_order` (every band record, the L.up words, core o/ob), the device cos/sin bit-equal to
`ref/rope.py`, equal to torch's bf16 cos/sin at these positions (7,168 values), layer-0 q after RoPE equal to the
eager chain (3,072 values). Band stage (stand-in round trip): **8,975 cycles** per step (9,025 with host cos/sin: the
RoPE inputs are now ready before the sums arrive). That run used u16 counters and the 8-bit reduction split; the u32
counters and the 7-bit split ([attn-core](attn-core.md) §11, t < 131,072), which `csl/attn/rope_math.csl` uses,
were compiled (`region-l2u`) but not simulated in this test.

**Folded production grid** (a planning model of the development tree; the cross-strip CSL stages were not built, and
the paged pool of §11 replaced this plan). One KV group
in its 136 rows, east of the band column:

* Gx = 4 strips of 9 columns (the tested strip: 8 cache columns + softmax) over Gy = 128 grid rows (Y0+4 .. Y0+131):
  T_cap = 4 · 128 · 8 = **4,096** positions, 4,096 cache + 512 softmax PEs, **36 columns**. Band rows Y0+12 .. Y0+123.
* q comb: slice groups 0..3 exit north along the band column to the top head row (Y0+3), groups 4..7 south to the
  bottom head row (Y0+132); on its head row a slice's packet runs east and drops a tooth down (up) its column in each
  strip. 4 comb colors, the two halves share them.
* owners next to the band: slice c's column reduce roots at row rho_c inside its band slice group; a chain along rho_c
  (acc.x) brings the 4 strip partials into strip 0, whose PE is the final owner; ob goes west along rho_c into the band
  column to the 6 gate rows. max and l: one reduce_op per strip's softmax column to rho_m, a chain into strip 0's
  softmax PE (final root), m and later 1/l back on one multicast tree; strip 0's softmax PEs on the rows rho_c forward
  1/l on attn.p (non-owner cache PEs on that row drop it).
* **Colors (registry with scoped reuse): 13 of 20** (srow 2, p 1, comb 4, acc.col 2, acc.x 2 = red.x, red.col 4 reusing
  the comb colors on the softmax columns, mbc 1, done 1); busiest PE: 10 (strip-0 final root), final owner 9.
* **Queues**: final owner 6/6 input queues (q, srow fwd, p + 1/l, acc.col two arms, acc.x), 2 output queues, 6/6
  microthreads; softmax final root 5 input queues; ordinary cache PE 4, softmax PE 4.
* **Model** (gen/attn.py compute fits + collective latencies): **6,897 cycles per step at T = 4096** (CS-3 projection
  7,336): comb 653, QK 1,229, exp 935, PV 1,099, acc column 782 + cross-strip 308, epilogue 660, max column 308 +
  cross 122 + bcast 245, the rest ~560. T = 512 / 1024 / 2048: 6,377 / 6,457 / 6,604. (The unconstrained best grid,
  16 × 32 blocks, models 6,241 but does not fit 136 rows.)
* SRAM (region-l2 ELFs, NL = 2, with test records): cache PE 16.0–19.5 KB, softmax PE 9.8–10.3 KB, band PE ≤ 18.9 KB;
  NL = 4 adds 2 KB per cache PE; without the test records (o/ob/ts, ~6.5 KB) a cache PE is ~12–15 KB.

## 10. In the region program (`gen/mlp.py --gdn KINDS` with `a` layers)

Attention is the region program's third layer kind: one region runs its real schedule
`gmgmgmam` × 4 (layers 4k+3 full attention). Cells are unchanged (an attention block has the mixer
tile shape: A 16 × 32 gate half, B 16 inputs per row end); only the row ends and the band areas
differ per kind.

**Placement** (`gen/region_attn.AttnArea`). East of the GDN band area (band column XB = XR + 1,
16 state columns) sits the attention area: band column XA = XB + 17, then per KV group one cache
grid of 8 cache columns + the softmax column (x = XA + 1 .. XA + 9) in the group's 24 spare rows
(R ≤ 24 grid rows × NR positions per cache PE: capacity R·NR positions per group). Every KV group is
the same `AttnBand` shifted by 136 rows (one emitted copy in a layout loop per run of consecutive
groups; centre roots split the 4 groups 2 + 2 around the head row). Full size: 320 cells + row end +
17 (GDN) + 10 (attention) = **348 × 545** per region (2 × 2 in 758 × 1171: 696 × 1090).

**Link.** The row ends reach the attention band over their own link, `LA.down` (32 A sums) and
`LA.up` ([scale, 8 packed operand words]), one color each, routed straight through the GDN area
(pass-through on the GDN band column and the 16 state columns). The region registry scopes them to
the link rows XR .. XA (they reuse the head row's HQ colors); the GDN band registry reserves them
(at full size the GDN area then uses all 20 user colors: 14 band + its link 2 + 4 region colors
passing through). Per mixer layer the row end uses the GDN link or the attention link
(`csl/mlp/rowend.csl` band_start): a_fwd = 32 sums on the 112 band rows of a group, a_up = 9 words
on its q and gate rows, zero packets on k, v and spare rows. Row-end cost: one more output queue and
input queue (6 of 6 input queues with the exact norm; the folded norm would need a 7th, so
`--fold` with attention is rejected), the up receive shares L.up's microthread and task.

**Sequencing.** GDN band step t = GDN layer t of the pass, attention step k = attention layer k; each
band only sees its own kind's sums, so interleaving needs no coordination. The attention programs
use the shared run control (framework/csl/lib/runctl.csl): f_init arms the first pass and reads ctl = [t0, l0]
once; at the end of a pass (NL steps) every band, cache and softmax PE re-arms the next pass at once
and the position advances on the PE (one f_run = one position; the cache and per-layer state stay).
Their run-control params are `.regions` / `.region` (NR already names the cache block size there);
the region layout passes its NR, R constants, so gen/wafer.py programs work unchanged.

**Host data** (`host/region_uploads.attention_uploads`, `AttnArea.band_pkts`, and for the grid its cache arrays): band
PEs get pkts = [w1 of the region's attention layers | the 16 inverse frequencies], band and grid PEs
ctl = [attn_t0, 0]; a cached prefix (tests) goes into kt / vv of the cache PEs (the softmax column is
skipped). gen/weights.region_arrays already returns attn_w1 / attn_inv.

**Test** (`tests/test_region_gdn.py`, W = 16, H = 136: 4 GDN bands, 1 KV group): random bf16 K, V for
positions < --pos, then --passes positions; the reference (`ref/region_gdn.region_order` with
`ref/region_attn.attention_block`) carries every layer's cache across passes as it carries the GDN
state; checked bit for bit: the final h of every pass, the k, v entries appended in every pass, and
in the last pass the attention band records, the cores' o / ob, the GDN operands / scales / state.

**Measured** (CS-3, `region-attn-mp-hw-001`, R = 8, NR = 8, 3 passes from position 40): **PASSED, every
check bit-exact** (final h of every pass, appended k / v of every pass, band records, o / ob, GDN q16 /
scales / S). Cycles per block (heads' TSC, medians of blocks 1..7): GDN 8,405, **attention 13,870**,
MLP 7,605; attention band stage (sums in at the band PE -> last L.up word out) 9,508.

**Full-size link** (W = 320, H = 544, centre, exact norm, P = 1, `gmgmgmam` x 4, R = 16, NR = 8:
128 positions per region; `framework/tools/sram_classes.py`, low-section end and room below 48 KiB):

| program | low end (B) | stack room (B) |
|---|---:|---:|
| cell.csl | 49,136 (2 tree-role variants do not link) | 16 |
| region_vz_ver.csl (GDN v/z) | 45,296 | 3,856 |
| region_qk_ver.csl | 35,792 | 13,360 |
| cache.csl (attention) | 22,736 | 26,416 |
| rowend.csl | 21,408 | 27,744 |
| region_band.csl (attention) | 20,144 | 29,008 |
| region_state_ver.csl | 18,000 | 31,152 |
| head.csl | 15,328 | 33,824 |
| softmax.csl (attention) | 11,120 | 38,032 |
| region_ba.csl, normroot.csl, idle.csl | ≤ 9,728 | ≥ 39,424 |

The cell (weights 37,056 + code 7,940 + data 4,010 B) is the only program short of the 512 B stack
rule in this build; it is the same program for every kinds pattern (a GDN-only `gmgm` x 8 proxy: 96 B room).
A 2-region gen/wafer.py program of the 16 x 136 region compiles.

## 11. The paged FP8 cache behind the band (kv-pages.md)

`gen/kv_pool.py` builds the cache of one KV group as pages (rows of 8 slice PEs + a softmax PE) in sub-pools
next to the band; the band column is the pool's source column x_in. What changes for the band:

* **Packet path**: slice c's packet leaves its v row (yq[c] = 14g + 13) straight east on kv.qx; every strip's
  column-c PE on that row is a relay (re-multicasts up and down its strip column). The L-shaped attn.q paths go.
* **Output path**: the final owner of slice c sits on the q0 row (yacc[c] = 14g) and returns ob straight west on
  kv.done into the band column, which carries it down to the gate rows as before.
* **FP8 K/V** (kv = 'fp8', the production default; 'f16' stays the exact option): the k and v row ends quantize
  their 32 values with an E8M0 scale (E = smallest exponent with absmax <= 448·2^E in [-15, 7]; codes =
  `csl/lib/fp8.csl quantize_f16(x, 32, 2^E)`), and the gather chain carries [v codes | k codes | scales | q5 ..
  q0] (114 words). With kv = 'f16' the band is unchanged.
* **Built** ([kv-pages](kv-pages.md) §7): the region area runs on the pool (`gen/region_attn.AttnArea` -> `KVPool` in
  pass mode, the slot's 136 pages per group: 18,496 positions at fp8 NR 136), the band quantizer for kv = 'fp8',
  the region reference and the emulator through `ref.kv_pages.engine_order`. §8–§10 above describe the earlier
  cache grid (16 rows x NR 8 in the spare rows, attn.q / attn.done L-paths); its standalone test is retired
  with it. The release program is this form: one sub-pool of 136 pages x NR 136 per KV group, FP8, with the
  position tag ([kv-pages](kv-pages.md) §8 item 6).
