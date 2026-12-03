# Attention core: one decode step of one KV group over a distributed KV cache

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the far KV pools (its context was 18,496 positions). rc3 builds them: 44,352 positions: see [architecture](architecture.md#7-the-paged-fp8-kv-cache).

This note describes the first attention core: one decode step of one KV group over a grid of cache PEs.
It established the placement (head dims across columns, positions along rows) and the per-PE kernels (QK and
PV by `@map` over `@fmachs`, a softmax PE per row, an owner epilogue) that the paged KV cache keeps. The
release program does not run the grid kernels of §1-§10: it runs their paged successors
`csl/attn/cache_kv.csl` and `softmax_kv.csl` (§12, [kv-pages](kv-pages.md)), whose numerics follow the eager
bf16 chain (§9). `gen/attn.py` is part of the release for its model constants, which the band, the pool, the
region generator and `ref/attn.py` share, and for the cost models of §6 and §10.

**Verified** in the simulator (SDK 2.10.1, `--arch=wse3`) and on the **CS-3** (c8r8n8, run
`attn-core-hw-001`): every step's output o (f32) and ob (bf16), the global max, every row's f16 weights and
l_r, and 1/l match the engine-order numpy reference bit for bit in all configurations below, and on the CS-3
(c8r8n8: 0 mismatches in all fields over 8 steps; **5,203 cycles per decode step** on hardware vs 5,015 in
the simulator, +3.7 %).

| File | Contents |
|---|---|
| `gen/attn.py` | constants (one source for CSL and numpy), geometry, colors and queues (through `gen/collectives.py`), layout emission (`layout.csl` + `spec.json`), critical-path model `step_model` / `best_grid` |
| `ref/attn.py` | `engine_order` (bit-exact), `transformers_f64`, `eager_bf16`, `make_inputs` |
| `csl/attn/idle.csl` | filler PE |

The grid kernels and their tests are in the development tree, not in this release: `cache.csl` (cache PE:
K^T/V block (f16), append, QK and PV (`@fmachs` by `@map`), owner epilogue; packet layout `pk` from
`gen/attn.py packet_layout`: `'qkv'` with feeders, `'vkq'` with the row-end band, `pk.oret` returns ob),
`softmax.csl` (softmax PE, one per cache row: row score sum, local max, max reduce / broadcast, exp, l sum,
1/l), `softmax_math.csl` (halving-tree max / sum, `exp_shift` = 2^15·exp(s − m), f16 conversion),
`reduce_max.csl` (max reduce along a line: the reduce half of `collectives.csl` with `@fmaxs`), the batched
variant `cache_mp.csl` / `softmax_mp.csl` (P query positions per pass, §10), a test feeder per cache column
(stands in for the q/k/v row ends), the component tests (several decode steps in one launch: exactness,
accuracy, cycles; the same for P positions per pass) and a one-PE probe of the building blocks.

## 1. Semantics (`Qwen3_5Attention` + `eager_attention_forward`, bf16 model, eager path)

Per decode step, KV group g (query heads 6g..6g+5), position t, head_dim 256:

```
s[h][u] = q_h · k_u · 256^-0.5        u = 0 .. t (all cached positions plus the current one)
p[h][:] = softmax(s[h][:]);  o[h] = Σ_u p[h][u] · v_u          (then o · sigmoid(gate), not here)
```

Dtypes in the eager path of the bf16 model (the reference run sets `_attn_implementation =
'eager'`): q, k, v are bf16 (q_norm/k_norm compute in f32 and `type_as` back to bf16; RoPE in
bf16); the cache stores bf16; `matmul(q, k^T)` gives bf16 (f32 accumulation, one rounding);
`* scaling` is exact (1/16); the decode mask is all zero; `softmax(dtype=float32)` upcasts, runs
in f32 and `.to(bf16)` rounds p; `matmul(p, v)` gives bf16 (f32 accumulation). So eager rounds s,
p and o to bf16. This kernel keeps s and l in f32, rounds p to f16 for the PV products (11-bit
significand, scaled into the normal range) and o to bf16 once; §3 and §4 give the errors of
both against the float64 formula.

## 2. Placement: dims across columns, positions along rows

```
 x = 0 ...   C/2 ... C          (C = 256/D cache columns + the softmax column xs = C/2)
 y = 0   F  F  F  .  F  F  F    feeders: column packet [q[0..5][slice] | k[slice] | v[slice]] (f16)
 y = 1   K  K  K  S  K  K  K    row r = y−1: positions r·NR .. r·NR+NR−1; owner row (top)
 ...     K  K  K  S  K  K  K    K = cache PE: K^T[slice][block], V[block][slice] (f16, 4·D·NR bytes)
 y = R   K  K  K  S  K  K  K    S = softmax PE of the row
```

Why not whole positions per PE (the obvious alternative): `@fmachs` multiplies a vector by an f16
*scalar*, so a dot product q_h·k_u needs the vector to run over an output index. With whole
positions on a PE, QK has only 6·NR outputs per PE (vectors of length NR = 1..4), every PE needs
all 6·256 q values (1,024 words per step) and every PE sends 6·256 partial outputs into the
reduction. Splitting the 256 dims over C columns gives QK vectors over the NR positions and PV
vectors over the D dims, a 4D-word column packet, and a 6·D-value column reduction. Modelled with
the measured costs (§7, `gen/attn.py step_model`) at T = 4096 and 1 KB per PE: whole positions
(D = 256, NR = 1) ≈ 15.5k cycles per step (q delivery 1.4k, QK 2.7k, acc reduce 4.1k, a 1,536-value
owner epilogue 4.7k); this placement (D = 32, NR = 8) ≈ 6.2k.

Per decode step (position t = T0 + step):

| # | where | what | cost driver |
|---|---|---|---|
| 1 | feeder → column | `attn.q` column multicast, 4D words (f16 pairs) | Gy hops + 1.25/word |
| 2 | owner row of t | k[slice] into K^T column j (one `@mov16`, strided) | ~80 |
| 3 | cache PE | S[h][j] = Σ_i q[h][i]·K^T[i][j]: 6·D `@fmachs` over NR positions (`@map` over q, DSRs) | 6D·(NR/2 + 1.1) + 6·43 |
| 4 | row → softmax PE | `attn.srow` row reduce of 6·NR partial scores (two-armed chain, root = softmax PE, initial value = mask bias) | 9/stage + n |
| 5 | softmax PE | transpose to s[j][h]; m_loc = max over j (halving tree) | 73 + 1.4·6NR |
| 6 | softmax column | `attn.mx` max reduce (centre root, `reduce_max.csl`) + `attn.mbc` multicast of m | ~120–250 |
| 7 | softmax PE | e = 2^15·exp((s − m)/16), l_r = Σ_j e (tree), p16 = f16(e) | 321 + 12.8·6NR |
| 8 | softmax PE → row | `attn.p` row multicast of p16 (3·NR words) | ~100 |
| 9 | cache PE | acc[h][i] = Σ_j p16[j][h]·V[j][i]: 6·NR `@fmachs` over D dims; v appended after step 3 | 6NR·(D/2 + 0.9) + 6·48 |
| 10 | column → owner | `attn.acc` column reduce of 6·D f32 to the top row (edge root: the 2-phase two-armed root streams n twice) | 9/stage + n |
| 11 | softmax column (parallel to 9–10) | `attn.lsum` reduce of l_r to the owner-row softmax PE, r = 1/l (Newton), r sent on `attn.p` after p | hidden |
| 12 | owner | o = acc·r[h] (`@map`), ob = bf16(o) (Veltkamp), done → feeder | 84 + 3·6D |

**Colors** (non-switchable first): attn.q 10, attn.srow 11/14, attn.p 15, attn.mx 18/19,
attn.mbc 0, attn.acc 1/2, attn.lsum 3/4, attn.done 5 — 12 colors (8 left).
**Queues**: cache PE uses all six user input queues (q, srow acc/fwd, p, acc acc/fwd), output
queues 2–5, microthreads 2–6, local tasks 8–14. Softmax PE: six input queues (srow ×2, mx ×2,
mbc, lsum fwd), output queues 2–6, microthreads 2–6, tasks 8–16. Two queue IDs that a role never
binds are aliased (the softmax PE never receives on attn.p; the l reduce's acc input is used only
by a two-armed root, which is then the max root and receives no m), see `plan()`.

## 3. Numerics

* **f16 cache and q** (host/upstream converts bf16 → f16): a bf16 value has 8 significant bits,
  f16 has 11 and covers 2^-14 .. 65504 as normals, so the conversion is exact for
  2^-14 ≤ |x| ≤ 65504. q and k are RMS-normalized (|q_h| = |k| = 16 times the (1 + w) gains), so
  |x| ≤ 16·max(1 + w) ≪ 65504. Smaller values become f16 subnormals; a one-PE probe shows `@fs2h` rounds
  to nearest even *with* f16 subnormals and `@fmachs` multiplies subnormal f16 inputs exactly, so
  the only loss is below 2^-24 (an error ≤ 2^-25·|q| per element). The tests set a few elements of
  q, K and V to 1e-5 .. 2e-7 on purpose.
* **QK/PV products**: f16 × f16 is exact in f32; every `@fmachs` adds it to the f32 accumulator
  with one rounding (`fmachs_differs_from_numpy_f32: []` in the probe), so s is an f32 dot product
  in a fixed order (i within the slice, then the generated row-reduce order). No bf16 rounding of
  s (eager rounds it).
* **Mask**: slots without a position get the score bias −2^100 (added once, at the softmax PE);
  exp clamps them to 2^-110, f16 flushes that to 0, and in l it is absorbed (l ≥ 2^15).
* **exp**: y = max((s − m)·log2(e)/16, −125), n = rne(y), 2^f by a degree-4 minimax polynomial on
  [−1/2, 1/2] (relative error 2.7e-6, one op pair fewer than vecmath's degree-5 Taylor at 3.3e-6),
  exponent add. The polynomial coefficients carry 2^15 (exact), so p' = 2^15·p ∈ (0, 2^15]: as an
  f16 it stays normal down to p = 2^-29. l = Σ p' in f32; the 2^15 cancels in o = acc/l.
* **p in f16** (11 bits) is the dominant error: o (f32) is within 0.9–1.8e-4 of max|o| of the
  float64 result; that is 25–100× below the bf16 output step and below the eager chain's own
  error (bf16 p and s), see §4.
* **1/l**: high half of 0x7EF311C3 minus the high half of l (two 16-bit ops), three Newton steps:
  max relative error 1.4e-7.
* **No zero-stride accumulation** (CS-3 hardware: wrong). Per-head max and sum over positions are
  halving trees of ordinary elementwise ops on the position-major array s[j][h]
  (w[0:len] = op(w[0:len], w[len:2len]), first level out of place); all accumulators are
  in-place elementwise (`dst[k] = src0[k] + …`, the pattern the MLP tile already runs on CS-3).
  The only zero-stride DSD is a *source*: m[h] broadcast over j in `exp_shift` (§8).
* ref/attn.py `engine_order` reproduces every op (including the reduction orders taken from the
  generated routes) and matches the device bit for bit.

## 4. Measured (simulator, 8 decode steps per launch, medians of steps 1–7)

Every configuration: o, ob, m, p16, l_r and 1/l **bit-exact** vs `ref.attn.engine_order` in all
8 steps (the appended position crosses into a new row in c8r8n8, and early rows of every run hold
only masked slots). Cycles = feeder send → o and ob ready at the slowest owner (the feeder's own
round trip, done word included, is 6–12 cycles more). Columns QK … owner: PE-local durations
of the slowest PE; the rest is delivery, append, reductions, max and multicasts.

| build | C × R (D) | NR | positions | cache B/PE | **cycles / step** | QK | exp+Σ+f16 | PV | owner | comm. + rest |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| c8r8n8 | 8 × 8 (32) | 8 | 64 | 1,024 | **5,015** | 1,229 | 935 | 1,099 | 660 | 1,092 |
| c8r16n8 | 8 × 16 (32) | 8 | 128 | 1,024 | **5,147** | 1,229 | 935 | 1,098 | 660 | 1,225 |
| c8r16n8-oc (owner centre) | 8 × 16 (32) | 8 | 128 | 1,024 | 5,299 | 1,229 | 933 | 1,099 | 660 | 1,378 |
| c16r4n16 | 16 × 4 (16) | 16 | 64 | 1,024 | **5,293** | 1,126 | 1,553 | 1,134 | 372 | 1,108 |
| c8r4n32 | 8 × 4 (32) | 32 | 128 | 4,096 | **12,097** | 3,528 | 2,768 | 3,536 | 660 | 1,605 |

Critical path of c8r8n8, in the feeder-0 clock (per-PE TSC offsets solved from the attn.q and
attn.p arrivals, residual 0 cycles; the feeder row's TSC runs ~8.3k cycles behind the block's):

| event (slowest PE) | cycle | Δ | |
|---|---:|---:|---|
| column packet in (128 words, 8 rows) | 202 | 202 | multicast |
| k appended (owner row of t) | 284 | 82 | |
| partial scores done | 1,512 | 1,228 | 192 `@fmachs` × 8 positions |
| row score sum at the softmax PE | 1,689 | 177 | two-armed chain, 48 values |
| local max | 1,829 | 140 | transpose + 3-level tree |
| global m at every softmax PE | 1,951 | 122 | max reduce (centre) + multicast |
| p packet sent | 2,882 | 931 | exp_shift 16 ops, 3-level sum tree, f16 on 48 values |
| p packet in at every cache PE | 2,978 | 96 | 24 words, ≤ 4 hops |
| PV done | 4,077 | 1,099 | 48 `@fmachs` × 32 dims |
| acc summed at the owners | 4,355 | 278 | chain of 8, 192 values |
| o, ob ready | 5,015 | 660 | 6 scalar `@fmuls` (`@map`) + bf16 split on 192 values |
| *(off path)* l summed / 1/l ready at the owner-row softmax PE | 3,006 / 3,169 | | before the acc sum |

Three quarters of the step is PE-local arithmetic (QK 24 %, exp 19 %, PV 22 %, epilogue 13 %);
the collectives take ~1.1k cycles at this size. Moving 1/l from the owner into the softmax column
(overlapped with PV) and the v append behind QK took the first version from 5,216 to 5,021
cycles (round trip).

Op costs behind the numbers (the one-PE probe, and the fits in `gen/attn.py OPS`):
an `@fmachs` issued from a CSL `for` loop costs ~14 cycles + 0.5/element, from `@map` over the
scalar vector ~1 cycle + 0.5/element (QK 3,376 → 1,212 cycles at D = 32, NR = 8); a strided
(stride-6) destination costs ~2 cycles more per op, hence head-major S[h][j] on the cache PE and
one 2-D transposing move (40 cycles) at the softmax PE. Per head the DSR loads + `@map` setup cost
~45 cycles.

**Accuracy** (seed 1; float64 = softmax(q·K^T/16)·V of the same
bf16 inputs; errors are max |x − o64| / max |o64| over all steps; "big" = |o64| ≥ 1 % of max |o64|;
inputs: RMS-normed q, k sharing a direction, a few elements below 2^-14):

| inputs | o (f32) | ob (bf16) | eager bf16 chain | ob = bf16(o64) | ob, max bf16 ulps (big) | eager = bf16(o64) | eager, max ulps (big) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 57–64 positions, scores −7.6 .. 8.0, top weight 0.71 (c8r8n8, c16r4n16) | 8.8e-5 | 2.6e-3 | 9.7e-3 | 95.4 % | 1 | 26.6 % | 38 |
| 121–128 positions, scores −9.0 .. 8.4, top weight 0.33 (c8r16n8, -oc, c8r4n32) | 1.8e-4 | 3.0e-3 | 2.0e-2 | 93.5 % | 1 | 22.5 % | 100 |

The bf16 output is within one bf16 ulp of the correctly rounded float64 result wherever the output
is not tiny; the remaining differences are rounding-boundary cases from the 1e-4-level f32 error
(f16 p). The Transformers eager chain itself (bf16 s and p) is 4–7× further from float64.

## 5. Softmax variants

The PE-local cost fits in `gen/attn.py` (`OPS`) come from the simulator runs of §4. This section compares the
ways to get the softmax's maximum:

| variant | extra critical path vs a free max | at R = 8 rows | at T = 4096 (512 blocks) |
|---|---|---:|---:|
| **two-pass global max (built)**: max reduce + broadcast of 6 values, then exp | one 6-value round trip | 122–254 measured | ~620 (model) |
| single online-softmax combine (reduce (m, l, acc) with exp(m1 − m) rescaling) | every combine level: exp of 12 values (~475), two 6-head rescales of acc (~970), receive (~240), non-streaming | ~5.1k (3 levels) | ~15k (9 levels) |
| hybrid (proposal): exp with the row's own max, multicast p at once, rescale acc by exp(m_r − m) after PV | rescale ~250 (6 `@fmuls` of D) instead of the round trip; the factor comes on attn.p like 1/l | ≈ 0 gain | ~ −370 |
| fixed offset (proposal): exp(s − B) with a static bound B per layer, no max | none, but needs |s| ≤ B ≈ 80 guaranteed (or an overflow check + rerun) | −122 | −620 |

The two-pass form is faster than the online combine by a wide margin: the max moves 6 values
per hop and streams, whereas an online combine must finish two exps and two vector rescales per
level before forwarding. At production size the hybrid would remove most of the remaining
round trip; it is not built.

## 6. Scaling to T = 4096 (model, `gen/attn.py step_model` / `best_grid`)

The PE-local costs do not depend on T (fixed per-PE shape); T sets the number of position blocks
R = T/NR and the size of the collectives. For large R the blocks (C + 1 PEs in a row) are folded
onto a Gx × Gy grid: the column packet goes down Gy rows; the max reduce runs as a tree along y
and a chain across the Gx block leaders (C + 1 hops apart), centre root; the acc reduce is a tree
along y to an edge row and a chain across x. Collective constants are `gen.collectives.SIM`
(CS-3: `CS3`, hop 2.33, stream 1.125/word). The model reproduces the five measured builds within
+0.5..+1 %.

| per-PE shape | cache / PE / layer | grid (PEs per KV group) | **cycles / step, sim** | CS-3 projection | QK | exp | PV | owner | max RT | acc reduce |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D = 16, NR = 8 | 512 B | 8 × 64 blocks (136 × 64: 8,192 + 512) | **4,967** | 5,293 | 742 | 935 | 715 | 372 | 662 | 762 |
| D = 32, NR = 8 | 1 KB | 16 × 32 (144 × 32: 4,096 + 512) | **6,241** | 6,583 | 1,229 | 935 | 1,099 | 660 | 623 | 944 |
| D = 16, NR = 16 | 1 KB | 8 × 32 (136 × 32: 4,096 + 256) | 6,347 | 6,633 | 1,126 | 1,550 | 1,143 | 372 | 579 | 669 |
| D = 32, NR = 16 | 2 KB | 8 × 32 (72 × 32: 2,048 + 256) | 8,357 | 8,684 | 1,997 | 1,550 | 1,911 | 660 | 451 | 844 |
| D = 64, NR = 16 | 4 KB | 16 × 16 (80 × 16: 1,024 + 256) | 12,589 | 12,940 | 3,738 | 1,550 | 3,447 | 1,236 | 448 | 1,120 |
| D = 32, NR = 32 | 4 KB | 8 × 16 (72 × 16: 1,024 + 128) | 12,909 | 13,202 | 3,533 | 2,779 | 3,535 | 660 | 404 | 700 |
| whole positions: D = 256, NR = 1 | 1 KB | 64 × 64 | 15,458 | | 2,667 | 398 | 1,060 | 4,692 | 842 | 4,072 |

Versus T (D = 32, NR = 8, sim / CS-3): T = 1024: 5,746 / 5,992 · 2048: 5,969 / 6,280 ·
4096: 6,241 / 6,583 · 8192: 6,530 / 6,915. The step is compute-bound: ~4.1k of the 6.2k are
PE-local, the collectives grow from 1.1k (64 positions) to 2.1k (4,096).

Per token: 16 full-attention layers × ~6.2k ≈ **100k cycles at T = 4096** (≈ 27 % of the 375k
cycles per token that 2,000 tok/s would allow), 92k at T = 1024; the 4 KV groups of a layer run in parallel on disjoint
PEs (4 × 4,608 PEs per layer). The PE count does not limit the cache: with 1 KB per layer per PE
the same 18.4k PEs can hold all 4 attention layers of a region (4 KB each); layers run one
after the other, so they share the PEs and their buffers.

## 7. Memory per PE (c8r8n8 build, from the ELFs; includes code and the memcpy runtime)

| PE | total | of which |
|---|---:|---|
| cache PE | 21.0 KB | cache 1 KB/layer; packet, scores, p, acc buffers 1.6 KB; owner buffers 3 KB (allocated on every cache PE in this build); test records 12.3 KB; runtime baseline ~4.3 KB |
| cache PE, owner row | 24.7 KB | + owner code paths |
| softmax PE | 10.5–11.1 KB | scores ×3, exp scratch, packets ~1.5 KB; records 1.5 KB; baseline ~4.3 KB |
| idle PE (runtime only) | 4.3 KB | |

Without the test records and with the owner buffers only on owners, a cache PE needs ~1.6 KB of
per-PE buffers plus 4·D·NR bytes of cache per layer (c8r4n32: 4 KB cache, 24.9 KB total).

## 8. Hardware validation

The c8r8n8 build passed on CS-3 (run `attn-core-hw-001`): bit-exact in every field,
5,203 cycles per step. That run exercised every item below, which were simulator-only before:

* `@map` driving `@fmachs` with explicit DSRs (QK and PV loops) and `@fmuls` with an f32 scalar
  (owner); the MLP tile on CS-3 uses a `for` loop, not `@map`.
* `@fs2h` rounding to f16 subnormals and `@fmachs` with subnormal f16 operands (probe).
* A zero-stride **source** DSD (m[h] broadcast over positions in `exp_shift`), a 2-D transposing
  `@fmovs`, and strided runtime DSDs as `@map` input. No zero-stride destination is used.
* Two receives back to back on one queue (p then 1/l on attn.p) and the `@fs2xp16` RNE/saturation
  plus exponent-field add of `exp_shift` (also used by vecmath).
* The halving trees and in-place elementwise accumulators.

## 9. Design decisions and open points

**Superseded:** the core now follows the eager dtype chain (bf16 scores, r = 1/l broadcast before PV,
p = bf16(e·r), o = bf16(acc·2^-15); [attn-band](attn-band.md) §4), and so do the paged kernels of the
release. The deviation below, its tolerance and the cycle numbers of §4 and §10 describe the earlier kernel.

**Intentional numerical deviation from the Transformers eager path** (every deviation is written down with
its tolerance). Eager rounds the scores s, the softmax weights p and the output o to bf16. This kernel:

* computes s = q·k/16 and the softmax sums l in **f32** (exact f16 × f16 products, f32 sums in the
  fixed order of §3), with no bf16 rounding of s;
* uses **p' = 2^15·exp(s − m) rounded to f16** (11-bit significand, normal down to p = 2^-29) as
  the PV weights, exp by the degree-4 minimax polynomial (relative error 2.7e-6);
* rounds **o to bf16 once** (o = acc · (1/l), Newton reciprocal, Veltkamp RNE).

Tolerance (measured, §4): o (f32) within 1.8e-4 · max|o| of the float64 formula on the same bf16
inputs; ob within 1 bf16 ulp of bf16(o_float64) for every output with |o| ≥ 1 % of max|o|. The eager
chain itself is 4–7× further from float64; the deviation is toward the exact result.

Decisions:

1. **Placement**: dims across columns (D = 32, C = 8) and 8 positions per cache PE — adopted.
   The q/k/v row ends deliver the 8 column packets (q[0..5][slice], k[slice], v[slice] as f16):
   [attn-band](attn-band.md).
2. **PE budget**: 1 KB per PE per layer (4,608 PEs per KV group at T = 4096, ~6.2k cycles per
   step). A cache PE holds the 4 attention layers of its region (4 KB); one layer is active at a
   time, so the per-PE buffers (§7) are shared by the 4 layers.
3. **Tolerance** as above — adopted for this kernel (superseded, see above).

Open points:

4. **Cheaper variants** (not built, estimates from the fits): hybrid softmax (−370 at T = 4096);
   split the owner epilogue over two owner rows (heads 0–2 to the top, 3–5 to the bottom: half the
   epilogue and half the acc stream, ~−400); degree-3 exp polynomial (error 7.5e-5, still below the
   f16 rounding of p, ~−100); two-part receive of the column packet so QK starts on the first head
   (~−100); folding 1/l and the bf16 rounding into the downstream sigmoid(gate) multiply.
5. **MTP verify** (k + 1 positions per pass): QK/PV/exp scale with the query positions (one more
   p packet and acc per position), the cache and the k/v append are shared.
6. **Library** (`framework/csl/lib/collectives.csl`, `gen/collectives.py`): an `op` parameter for the reduce
   (max) would replace `reduce_max.csl`; the band and the paged pool use `framework/csl/lib/reduce_op.csl`, a line
   reduce with a per-call op (sum or max). `reduce_resources` allocates an acc input queue even for chain
   PEs, and both PE programs here use all six user input queues, so the never-bound queue IDs are aliased
   by hand; a resource allocator that knows which inputs a role binds would make that automatic.

## 10. P query positions per pass (MTP verify, batched sweep)

`cache_mp.csl` + `softmax_mp.csl` (development tree; `gen/attn.py --P N`): a pass carries P consecutive
positions t = T0 + pass·P + p, NQ = 6·P query rows k = p·6 + h; their k, v are appended in order
before the sweep, and query p sees every cached position ≤ t_p (mask per slot and query at the
softmax PE). One sweep over the block serves all queries:

* QK: for each slot j one `@map` over the D dims of `@fmachs` whose vector runs over the NQ query
  rows (scalar = the cache element K^T[i][j]), into position-major S[j][k]; q is transposed once
  per pass (`qt[i][k]`, one 2-D 16-bit move). D·NR = 256 ops of NQ elements whatever P is.
* PV: for each slot j one `@map` over i with scalar V[j][i], vector p16[j][:], accumulator rows
  walking: acc[i][k]. Again 256 ops, vectors of NQ.
* softmax PE: `softmax_math.csl` on NQ rows (no transpose: S arrives position-major); max reduce,
  l sum and 1/l on NQ values. Owner: o = acc · r (r broadcast over i, one 2-D multiply), bf16 split.
* Every output element is the same sum in the same order as in the single-position kernel, so
  `ref.attn.engine_order_mp` equals P single-position steps of `engine_order` bit for bit (checked
  for P = 4 on the host).

**Measured** (simulator, 8 × 8 cache PEs, T0 = 32, 4 passes; all o, ob, maxima, p16, l and 1/l **bit-exact for every query position**; o within 0.9–1.8e-4 of max
|o| vs float64 as before):

| P | pass (send → o, ob ready) | per position | Δ per extra position | QK | PV | exp+Σ+f16 | owner epilogue | k append + q transpose |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (single-position kernel) | 5,015 | 5,015 | | 1,229 | 1,099 | 935 | 660 | 82 |
| 1 | 5,975 | 5,975 | | 1,624 | 1,414 | 934 | 738 | 289 |
| 2 | 9,335 | 4,668 | 3,360 | 2,135 | 2,052 | 1,518 | 1,602 | 556 |
| 3 | 12,994 | 4,331 | 3,659 | 3,094 | 2,956 | 2,112 | 2,082 | 824 |
| 4 | 16,593 | 4,148 | 3,599 | 3,671 | 3,591 | 2,697 | 3,137 | 1,094 |

Linear fits (cycles, a + b·P; `gen/attn.py OPS_MP`): QK 856 + 710·P, PV 645 + 744·P (both near the
`@fmachs` floor of 768 per position: 6·D·NR products at 2 per cycle), exp/sum/f16 345 + 588·P,
owner epilogue −30 + 768·P, k append + q transpose 20 + 268·P, total 2,346 + 3,551·P. At P = 1 the
batched form is 960 cycles slower than the single-position kernel (vectors of 6, the transpose).

**T = 4096** (`step_model_mp` / `best_grid_mp`, model within 2 % of the four runs; 1 KB per cache
PE, 16 × 32 blocks): P = 1: 7.1k (CS-3 7.5k) · P = 2: 10.9k (11.4k) · P = 3: 14.7k (15.3k) ·
P = 4: **18.5k (19.2k), 4.6k per position** — vs 6.2k for one position in the single-position kernel.

**Batched vs pipelined.** In a batched pass the per-position costs of every stage add up (packet,
transpose, QK, PV, exp, the longer reductions, the owner epilogue: 3.5k per extra position). Pipelining
positions through the single-position kernel pays latency(1) + (P − 1) ×
the busiest stage, the cache PE with QK + PV + its reduce stages ≈ 2.7k per position: ≈ 6.2k + 3 ×
2.7k ≈ 14.3k at T = 4096 and P = 4, ~4k less than the batched sweep. The batched sweep only wins
inside the cache PE (QK + PV: 1.45k per extra position instead of 2.33k). Cheaper batched variants
(not built): scale and round o at the band's gate rows instead of the owner (−~0.7k per position),
split the softmax PE's exp over two PEs (−~0.3k per position).

**Memory per cache PE per extra position** (pass buffers; the cache itself is unchanged): packet
512 B, transposed q 384 B, scores 192 B, p packet 96 B, accumulators 768 B = **1.95 KB**, plus
1.5 KB on owner PEs (o, ob) — more than 1 KB per position. Aliasing the packet and qt with the
accumulators (dead before PV starts; zero acc after QK) and rounding ob in place would bring it to
~1.2 KB (owners: no extra). The test build at P = 4 is 40.2 KB per cache PE (46.7 KB on owners),
24.6 KB of which are the test's output records.

## 11. Long contexts (up to 131,072 positions): counters, FP8 K/V, paged cache, cost model

The floorplan study ([floorplan](floorplan.md)) set a target of contexts up to 131,072 tokens. The release
holds 18,496 positions per conversation ([kv-pages](kv-pages.md) §6).

**Built** (simulator-tested in the region band test, [attn-band](attn-band.md) §9):
* run-time position and layer (`ctl = [t0, l0]`), position counters **u32** on the cache, softmax and band PEs (no
  u16 position arithmetic left: owner test by comparison, slot = t − base as u16 only after the range check);
* NL layers per cache PE at base offset l·D·NR;
* cos/sin from the position on the band's RoPE rows, exactly the reference's angle: theta = f32(inv_freq · t), the
  same single f32 product as `Qwen3_5TextRotaryEmbedding` (inv_freq f32, `inv_freq @ position_ids.float()` with
  autocast off, f32 cos/sin, × attention_scaling = 1.0, `.to(bf16)`), bit-equal to torch's freqs for all
  t < 131,072; Cody–Waite reduction with 7-bit parts (exact for k < 2^17). 28 of 4,194,304 bf16 cos/sin values differ
  from torch's (2 below t = 4096), each where torch's own f32 cos/sin sits within ~1 ulp of a bf16 rounding boundary.

**FP8 K/V (the first design).** The format below is the one built; the decode as built differs (§12,
[kv-pages](kv-pages.md) §1-§2): it runs per chunk of 16 slots during the sweep, V is scaled in f16 rather than
through p, and the packet is 114 words.
* Format: E4M3FN codes + a **power-of-two (E8M0) scale per (position, KV head, 32-dim slice)**, i.e. per cache-PE
  column entry. Reasons: the band's k and v row ends hold exactly that slice, so the scale is a local absmax (no extra
  collective; `csl/lib/fp8.csl` already quantizes 32-groups for the out-projection); a power of two makes the scaled
  values exact in f16 and lets both scales fold into existing vector ops: K scale into the scores after QK
  (S[h][j] ·= 2^ek[j]: NH·NR exact multiplies), V scale into the f16 p weights (p[j][h] ·= 2^ev[j]); 1 byte per 32
  codes (3 % overhead). A per-tensor static scale (vLLM default) would be free but loses range on outlier positions; a
  per-block scale would need re-quantizing the block when a new position raises the max.
* The band quantizes the current k, v (as vLLM, the current token is read back from the FP8 cache), so the column
  packet carries codes + 2 scale bytes instead of 2·D f16: QW = (6·32 f16 + 64 codes) / 2 = 112 words (128 in f16).
* QK/PV need f16 operands: the cache PE decodes its layer's K and V codes to an f16 shadow block (E4M3 → f16 · 2^-8 by
  the cells' bit trick, ~3 cycles per code: ~1.5k cycles at NR = 8, 25k at NR = 128) **in the idle time before the
  layer's q packet arrives** (a cache PE is busy only during its region's attention layers); one shadow block
  (2·D·NR·2 bytes) is shared by the layers. The appended position is written as codes and into the shadow.
* Memory per PE and layer: 2·D·NR (codes) + 2·NR (scales) bytes vs 4·D·NR (bf16) — about half.

**Paged cache (an earlier design, not built; the pages as built are in §12)**
* Every cache PE block (NR positions × one slice) gets a page descriptor as data: `page = [seq, pbase]` (host- or
  scheduler-written; the 8 slice PEs and the softmax PE of a block row share it). The step's `ctl` adds `seq`.
  Slot j of the block is valid iff page.seq == seq and pbase + j ≤ t; the append goes to the block with
  pbase ≤ t < pbase + NR of that sequence (exactly one). This replaces r·NR in the three places it occurs in the grid kernels
  (owner test, slot, mask), so the change is local (~15 lines in cache.csl / softmax.csl).
* One long conversation or many short ones share the pool: free blocks are handed out by the host scheduler, nothing
  is position-ordered in the fabric (the reductions are over all blocks; empty or foreign blocks contribute masked
  zeros). Cost: a step always runs over the whole pool (latency independent of the sequence's length); batching
  several sequences per step would need per-sequence max/sum/acc (B× the reduce vectors), which this design
  leaves out.
* Prefix sharing (several sequences reading one block) is not covered by a single seq field; a small bitmask of
  sequences per block would be.

**Cost model to T = 131,072** (gen/attn.py `step_model`, compute fits measured at
NR ≤ 32 and linear beyond; cycles per attention layer per decode step — the 4 KV groups of a layer run in parallel;
PEs = 4 regions × 4 groups × grid, each cache PE holding its region's 4 layers):

| T | D | NR (positions / PE) | cycles / layer, sim | CS-3 | PEs (all 16 layers) | KB / PE (4 layers) bf16 | FP8 | 16 layers, CS-3 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 32 | 8 | 6,241 | 6,612 | 73,728 | 4 | 2.1 | 106k |
| 32,768 | 32 | 32 | 13,693 | 14,126 | 147,456 | 16 | 8.3 | 226k |
| 131,072 | 32 | 32 | 14,698 | 15,345 | 589,824 | 16 | 8.3 | 246k |
| 131,072 | 32 | 64 | 23,705 | 24,295 | 294,912 | 32 | 16.5 | 389k |
| 131,072 | 32 | 128 | 42,346 | 42,968 | 147,456 | 64 | **33.0** | **687k** |
| 131,072 | 16 | 128 | 29,724 | 30,381 | 278,528 | 32 | 17.0 | 486k |
| 131,072 | 32 | 256 | 80,262 | 81,121 | 73,728 | 128 | 66.0 | 1,298k |

The step is compute-bound in NR (≈ 330 cycles per position per PE: QK, exp, PV); the collectives grow only from 2.1k
(4k positions) to ~4k (131k). With the ~150k spare PEs of the floorplan (cache grids + strips), 131,072 positions
need NR = 128 at D = 32, which fits only in FP8 (33 KB per PE for 4 layers; bf16 would need 64 KB) and costs ~43k
cycles per layer: 16 layers ≈ 690k cycles per token, ~1.8× the 375k cycles per token of 2,000 tok/s. Full-length
contexts are attention-bound; 32k contexts fit that budget (226k for 16 layers at NR = 32, FP8 8.3 KB per PE).

## 12. Paged FP8 cache (kv-pages.md)

The long-context cache of §11 is built as its own kernel pair, `csl/attn/cache_kv.csl` + `softmax_kv.csl`
(`gen/kv_pool.py`, `ref/kv_pages.py`), which the release program uses; the grid kernels above are the
development tree's earlier builds.

* **Pages**: a page is one row of 8 slice PEs + the softmax PE (the old "block"); position t lives on page
  t mod NP, slot t div NP (breadth-first). A step sweeps only the s = ceil((t+1)/NP) filled slots of each page
  (no mask), in chunks of 16 slots, so cycles at short contexts do not grow with NR.
* **Storage**: FP8 E4M3FN codes + one E8M0 scale per (position, 32-dim slice), 66 B per slot and layer, decoded
  losslessly per chunk (bit operations, the K scale folded into the scores, V scaled in f16), or f16 (lossless,
  128 B). Fixed bytes of the lean cache PE 12,704 B (one scratch arena, no owner buffers, no records):
  **NR = 136** with NL = 4 and a 544 B stack (FP8), 72 (f16).
* **Numerics**: the eager chain of §9 / [attn-band](attn-band.md) §4 unchanged (bf16 scores, r = 1/l before
  PV, bf16 p), on the stored values; the per-page max / sum is a pairwise fold over the filled slots (= the
  halving tree for a power of two), the cross-page orders come from the plan (strip column reduce, chain
  across strips, corridor), and `ref.kv_pages.engine_order` reproduces the device bit for bit (simulator and
  CS-3: [kv-pages](kv-pages.md) §5).
* **Pools** beyond one grid: sub-pools (page rectangles) joined by 9-lane corridors with 2 colors; software
  relays carry the packet into each strip column, so a pool of any width needs 2 packet colors, not 8. The
  release program uses one sub-pool per KV group (no corridors); the larger pools are a design for longer
  contexts ([kv-pages](kv-pages.md) §8, [future work](future-work.md)).
