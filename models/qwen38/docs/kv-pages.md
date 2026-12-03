# Paged FP8 KV cache: lean cache PEs, breadth-first pages, pools beside the attention band

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the far KV pools. rc3 builds them (44,352 positions): see [architecture](architecture.md#7-the-paged-fp8-kv-cache).

This note describes the KV cache of the attention core: pages of 9 PEs beside each KV group's attention
band, K and V stored as FP8 codes with a power-of-two scale and decoded without loss, and a decode step that
sweeps only the filled slots. The short version is in [architecture §7](architecture.md#7-the-paged-fp8-kv-cache)
and [numerics and quality §2](numerics-and-quality.md#2-the-fp8-kv-cache).

**What the release program uses.** One sub-pool per KV group: one page on each of the group's 136 rows beside
the band, NR = 136 positions per page, so 136 pages x NR 136 = 18,496 positions per KV group, filled
breadth-first (§7). The pool design here is more general: several sub-pools joined by corridors, far pages in
the strips between the regions and a hybrid fill order (§2, §4, §8). Those parts are a design for about 44K
positions that the release (rc2) does not use ([future work](future-work.md)); they are kept here with their
measurements.

**Verified.** The pool is bit-exact in the simulator and on the CS-3 (one and two sub-pools, near-first and
the hybrid fill, FP8 and f16; §5, §8). In the region program (§7) it ran at full size on the CS-3 with real
weights, bit-exact against the emulator (FP8, the production format: 136 pages x NR 136 = 18,496 positions per
KV group; and f16), with attention measured against context up to 18K positions; the FP8-KV model passes the
tie-aware gate on `sunny_morning` (§7.1).

| File | Contents |
|---|---|
| `gen/kv_pool.py` | page map, pool geometry (`SubPool` page rectangles, `KVPool`), colors (scoped), routes, queues, CSL parameters, the capacity formula and the cycle model |
| `csl/attn/cache_kv.csl` | cache PE: one 32-dim slice of one page, NL layers, FP8 codes + E8M0 scales (or f16), chunked decode / QK / PV, relays, owners, corridor links |
| `csl/attn/softmax_kv.csl` | softmax PE of a page: chunked score receive, fold max / sum, exp, the two-phase reduce over all pages, m / r distribution, chunked p packets |
| `csl/attn/smx_var.csl` | softmax arithmetic on a run-time number of slots (round_bf16, fold, exp_shift, normalized_f16) |
| `csl/attn/kv_fill.csl` | run-time position, layer and fill of one page in the PageFill order (slots, owner, sub-pool and child reached) |
| `ref/kv_pages.py` | the FP8 KV codec, the device data layout, `engine_order` (bit-exact model), `transformers_f64`, the device identities of the decode |
| `gen/region_attn.py` | the region's attention area on the pool: band column as source, packet layout (`band_packet`), routes, cache uploads |
| `csl/attn/region_band.csl` | the band row ends, with the E8M0 quantizer of the k / v rows for kv = 'fp8' (`kv_quant`) |

The pool's component test (a feeder PE on the source column that stands in for the band's v and q0 rows, and a
simulator / CS-3 test that runs several contexts per launch with bit-exact checks and cycles) is part of the
development tree, not of this release. The decode identities need no SDK:

```
python3 ref/kv_pages.py          # device identities of the FP8 decode (no SDK)
```

## 1. The FP8 format and the numerics

**What the reference stores.** `ref.attn.engine_order` and the CPU reference store K and V as bf16
(the engine holds them as f16: exact). The band's FP8 quantizer (`csl/lib/fp8.csl`, `ref/fp8.py`) quantizes
the o_proj *input* (per 128-group scale max/448), not K and V. So the FP8 cache is a numerics change of the
model, and both formats are kept, selected by the plan (`kv = 'fp8' | 'f16'`), each bit-exact against its
reference:

* `'f16'`: K, V as f16 (lossless), 4·32·2 B per slot and layer.
* `'fp8'`: per (position, KV head, 32-dim slice of a cache column) one E8M0 exponent
  E = the smallest integer in [-15, 7] with absmax <= 448·2^E (no saturation inside the range), codes
  E4M3FN(x·2^-E) (RNE, signed zero; the scaling is exact), stored value code·2^E — exact in f16 and bf16
  for every code and every E in the range. 2·(32 + 1) B per slot and layer (`ref/kv_pages.kv_encode`).

**The decode is lossless** (`python3 ref/kv_pages.py` checks every identity exhaustively or on random data):
* code -> f16 bits of code·2^-8 without a table: the high byte of a word w is `(w >>a 1) & 0xBF80`, the low byte
  `((w << 8) >>a 1) & 0xBF80` (5 u16 ops per pair of codes, all 65,536 words checked);
* K: QK runs on code·2^-8 and the scores are multiplied by 2^(E+8) afterwards: every product is exact and no
  partial sum is ever subnormal, so the result equals the f32 dot product with the stored values in the same
  order bit for bit (power-of-two scaling commutes with RNE);
* V: code·2^-8 × 2^(E+8) in f16 (`@fmulh`) is exact (the product is representable for E in [-15, 7], f16
  subnormals included), so PV sees the stored values.

The reference applies the codec to K and V and then runs the unchanged eager chain (`ref.attn` kernels);
the device matches it bit for bit. **FP8 K/V is part of the engine's numerics**
([numerics and quality §2](numerics-and-quality.md#2-the-fp8-kv-cache)): the CPU reference applies the same
codec (`host/ref_device.py --kv fp8`, `host/kv_codec.py`), and the tie-aware gate compares the engine with that
reference; it passes on `sunny_morning` (§7.1). 'f16' stays the exact option.

## 2. Pages, the fill and what a step sweeps

A **page** is one row of 9 PEs: 8 cache PEs (one 32-dim slice each, the band's slice map) and the softmax
PE in the middle. It holds NR position slots of its KV group for the region's NL attention layers.
In the release program a KV group has one sub-pool, so its fill is plain breadth-first: position t on page
t mod NP, slot t div NP. The general rule below, with near and far pages, belongs to the larger-context
design of §8. Positions fill the pages in the **hybrid order** of `gen/kv_pool.PageFill` (N0 near pages =
sub-pool 0, NF far pages = the others, NP = N0 + NF, a depth d0): positions 0 .. A-1 (A = d0 N0) go breadth-first over
the near pages, A .. B-1 (B = d0 NP) breadth-first over the far pages, until every page holds d0 slots,
and from B on breadth-first over all NP pages (slots d0 .. NR-1). "Breadth-first" over N pages: position
S + u on page u mod N, slot u div N, so every page gets slot j before any gets slot j+1. A context below A
never reaches a far page (its sub-pool and the corridor skip the step); past B the fullest page holds
ceil((t+1)/NP) slots, as if every page had been filled at once. d0 >= NR is near-first; one sub-pool is
breadth-first (page t mod NP, slot t div NP). Each page sees two such segments (the tier, then the spread);
its PEs keep (u div N, u mod N) of the current one (one division per launch by subtraction, then
increments; `csl/attn/kv_fill.csl`), so the filled slots s_b cost one compare. All of them are visible to
the query at t (no mask). d0 comes from the step model (`best_depth0`: the lowest mean step over 1K-8K
positions among the depths that keep contexts below 1K on the near pages).

A step **sweeps only the filled slots**, in chunks of CH = 16 (a power of two):

| PE | per chunk of n <= CH slots | per step |
|---|---|---|
| cache | (FP8) decode K: 5 u16 ops on 16n words; QK: per slot one `@map` of 32 `@fmachs` over the 6 heads (q^T row in a walking DSR); (FP8) S ·= 2^(E+8); row reduce of 6n f32 | packet in / relay, append, q^T |
| softmax | receive the chunk's row sum (6n) | bf16(s), fold max, exp, fold sum, p' = f16(2^15 bf16(e r)) on 6s values; p sent chunk by chunk |
| cache | receive p (3n words); (FP8) decode V + `@fmulh` by 2^(E+8); PV: per head one `@map` over the n p values (V row in a walking DSR) | acc reduce, owner epilogue |

Two S buffers keep QK of chunk c+1 overlapped with the row reduce of chunk c; two p buffers keep the
receive of chunk c+1 overlapped with PV of chunk c. An empty page (s = 0) sweeps nothing and contributes
acc = 0, m = MASK, l = 0, so the work per PE is ceil((u+1)/NP_i) slots **whatever NR is**: the capacity
(NR, pages) costs memory, not cycles; the collectives' latency depends only on the pool geometry.

**Reduction orders** (all from the plan, `ref/kv_pages.py` follows them): partial scores in dim order,
then the page's row reduce (the softmax PE is a root without own data: y = first arm, then + second arm);
per page the pairwise fold over its s slots (`fold`: h = n/2, r = n - h, a[0:h] = op(a[0:h], a[r:n]); for
n a power of two the halving tree of `ref.attn.block_max/block_sum`); PV in slot order; across pages the
strip's column reduce, the chain across the strips of a sub-pool, then (corridor) + the child sub-pool's
total. The emulator takes the same orders from the plan (`KVPool.ref_plan()`), as it does for the MLP.

## 3. The cache PE (bytes, NR)

Link report (`framework/tools/sram_classes.py`, full 762 x 1172 fabric, NR = 136, NL = 4, CH = 16, FP8; build
`kv-m136c`: 2 sub-pools, every role present):

| program | low-section end (B) | stack room (B) | of which |
|---|---:|---:|---|
| cache_kv.csl (fullest variant: a relay that also feeds a corridor) | 48,608 | 544 | cache 35,904 = 136 x 264; fixed **12,704** |
| softmax_kv.csl | 33,104 | 16,048 | NR-sized score / exp / p buffers (~120 B per slot) |

The cache PE's fixed bytes: memcpy runtime and `.teardown` ~4.0 KB, task table 1 KB, kernel code ~3.7 KB,
the scratch arena 2,176 B (two S chunks 768, two p chunks 384 = q^T during QK, the 1 KB f16 decode shadow
holding a chunk's K, then its V; the owner's [o | ob] epilogue lives there too), acc 768, packet 452,
scales and timestamps ~0.3 KB. No owner-only buffers, no o/ob records (the test reads the outputs at the
sinks). `framework/tools/elf_inventory.py` accepts the 4-byte `.sr` register initializer (above 48 KB) that these
programs carry.

**Bytes per slot**: 4 layers x (32 K codes + 32 V codes + an E8M0 byte each) = **264 B** (FP8) or
4 x 128 = 512 B (f16). **NR = 136** (FP8; 544 B stack) or **NR = 72** (f16: fixed 10,976 B, no decode
shadow; measured 47,840 B low end, 1,312 B stack room). Further room: single-buffered
S and p chunks (-384 B, ~+2.5 % cycles at full pages), memcpy-free cache PEs (an option for the larger
floorplans, ~-3 KB: NR 148).

## 4. Pool geometry, routes and the reach model

**Pool = sub-pools (page rectangles) joined by corridors** (`gen/kv_pool.SubPool`, `KVPool`; the floorplan
hands over a list of rectangles per KV group). The release program's pools have one sub-pool each and no
corridors; pools of several sub-pools are the larger-context design of §8.

* A **sub-pool** is Gx strips (9 columns each, any x, gaps allowed) on common rows y0 .. y0+Gy-1, Gy >= 8.
  Its special rows: `yq[c]` (relay row of slice c's packet), `yacc[c]` (acc root / output row of slice c,
  != yq[c]), `yred` (softmax reduce root row); defaults yq[c] = y0 + c, yacc[c] = yq[c+1], yred = centre.
* **Sub-pool 0** touches the source column x_in (the band column; test feeders): slice c's packet comes
  along row yq[c] (kv.qx row multicast); the final owners and the final softmax root sit in its strip 0;
  ob leaves west along row yacc[c] (kv.done).
* **Inside a sub-pool**: each strip's column-c PE on row yq[c] is a relay (receives the packet, re-sends it
  up and down its strip column on kv.q; on strip 0 of sub-pool i >= 1 it also re-sends along its row);
  kv.srow / kv.p inside each page row; kv.acc column reduce to row yacc[c] and kv.accx chain along it;
  kv.red column reduce to yred and kv.redx chain along it; kv.bc tree from the sub-pool root back.
* **A corridor** joins sub-pool i to its parent: 9 vertical lanes in the columns of their (x-aligned)
  strip 0; per slice lane the packet out (relay -> relay) and the sub-pool's acc total in (owner ->
  owner); in the softmax lane m and r out, the max / sum partials in. **2 colors per corridor** (kv.cout,
  kv.cin); every PE between the two sub-pools passes them. A sub-pool with a child must have Gx = 1 (its
  strip-0 owners use all 6 input queues: packet, srow, p, acc arms 2, corridor); a leaf may have any Gx.

**Colors** (scoped: families on disjoint PEs share): srow 2, p 1, qx 1, q 1, acc 2 (+2 lead colors when the
column reduce is a tree), accx 2, red 2 (reusing the q / acc colors on the softmax columns; +2 for a tree), redx 2
(shares when its row is free), bc 1, done 1; every corridor +2 (kv.cout, kv.cin) on the PEs it crosses.
Measured: test pools 12 (1 sub-pool) and 14 (2 sub-pools); a floorplan-v3-shaped pool (a 135-page strip +
corridor + a 20 x 19-page edge sub-pool: 515 pages, 70,040 positions at NR = 136) **15 colors (13 grid +
2 corridor), at most 11 on any PE**; with chain reduces instead of trees 13 (10 per PE). That fits the
floorplan's budget of 13 colors per grid + 2 per corridor.

**Hop / cost model per step** (`gen/kv_pool.step_model`, constants from the runs of §5): packet along the
source row and the corridors (QW = 113 words, 1.25 cycles/word + 2 cycles/hop, a software relay per
sub-pool level, ~180 cycles each), the reductions twice per step for m and l (column tree + chain across
strips + corridor hops), acc once (192 values), ob back along row yacc[c]. For floorplan v3 (tall strip of
~135 pages in the region's cache columns, ~375 pages in the edge strip, corridor of up to ~400 rows):
corridor ~2 x 400 x 2.33 = ~1.9k cycles per layer (q out, acc in; m / r and the partials add ~2 x 2 x 0.9k
of hops), as the floorplan's estimate of 2 x hops x 2.33.

## 5. Measured

Every run checks, for every step, o (f32) and ob (bf16) of all 6 heads x 256 dims at the sinks, every
page's m, l_r and r, and every page's p packet of the last two steps, bit for bit against
`ref.kv_pages.engine_order` (the pool's component test; contexts are consecutive launches of one program,
the cache re-uploaded as FP8 codes + scales for every context).

**Simulator** (SDK 2.10.1):

| build | pool | NR, NL, kv | contexts T0 (slots per page) | result | cycles per step |
|---|---|---|---|---|---|
| kv-g2y8 | 1 sub-pool, 2 strips x 8 pages (16) | 8, 2, fp8 | 5 (1, 11 of 16 pages empty), 37 (3, partial), 100 (7, partial) | **bit-exact**, all fields | 5,435 / 6,692 / 8,746 |
| kv-c2 | 2 sub-pools: 1 x 8 + corridor + 2 x 8 (24) | 8, 2, fp8 | 9 (1; 14 of 24 pages empty, the child sub-pool's root among them), 37 (2, partial), 150 (7, partial) | **bit-exact**, all fields | 6,454 / 7,023 / 9,549 |
| kv-f16 | as kv-g2y8 | 8, 2, f16 | 5, 37, 100 | **bit-exact**, all fields | 4,943 / 6,100 / 7,971 |
| kv-nf-c2 | 1 x 8 + corridor + 2 x 8 (24), near-first | 8, 2, fp8 | 9 (child not reached), 63 (the child joins at position 64, mid-launch), 100 | **bit-exact**, all fields | 5,839 / 9,322 / 9,322 |
| kv-pass-g2y8 | as kv-g2y8, pass mode (f_init, one f_run per position) | 8, 2, fp8 | 37 | **bit-exact** | 6,702 |
| kv-bp-fp8 / -f16 | 1 x 16, the band's packet order (`band_packet`), ob only | 8, 2, fp8 / f16 | 37 | **bit-exact** | 6,345 / 5,742 |

**CS-3** (run `kv-pages-hw-001`: 1 sub-pool, 4 strips x 8 pages = 32 pages, NR = 136, NL = 4, FP8,
capacity 4,352 positions; 8 steps = 2 positions x 4 layers per context): **bit-exact in every field in all 8
contexts**, up to 4,340 positions prefilled + 2 decoded (99.8 % of the capacity, every page full):

| T0 | slots per page s | cycles per step (attention core, one layer) | QK + score reduce | wait for p (softmax) | PV (+ V decode) |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 5,901 | 780 | 2,210 | 772 |
| 64 | 3 | 7,110 | 1,211 | 2,895 | 1,027 |
| 512 | 17 | 15,230 | 4,601 | 5,162 | 3,491 |
| 1,024 | 33 | 23,901 | 8,427 | 7,398 | 6,164 |
| 2,048 | 65 | 41,262 | 16,089 | 11,780 | 11,536 |
| 3,072 | 97 | 58,523 | 23,748 | 16,085 | 16,913 |
| 4,096 | 129 | 75,861 | 31,400 | 20,409 | 22,289 |
| 4,340 | 136 | 79,335 | 33,242 | 21,057 | 23,181 |

**CS-3, two sub-pools** (`kv-pages-hw-002`: a 1 x 16-page sub-pool next to the source, a corridor through
2 pass-through rows, a 3 x 8-page child sub-pool = 40 pages, capacity 5,440): **bit-exact in every field in all
5 contexts**, up to 5,430 positions prefilled + 2 decoded (99.9 %): T0 = 0 / 64 / 1,024 / 4,096 / 5,430 (s = 1 /
2 / 26 / 103 / 136): **6,064 / 7,967 / 20,844 / 62,463 / 80,557** cycles per step. The corridor protocol
(relays feeding the child, the child's acc / max / sum totals added after the parent's own, m / r passed down)
costs ~160 cycles at s = 1 over the single sub-pool of hw-001.

**CS-3, a far sub-pool** (`kv-pages-hw-003`: as hw-002 but the child sub-pool 400 rows away, y0 = 416,
~410 hops from the source; filled breadth-first over all 40 pages, the fill order before near-first): **bit-exact in all 5
contexts**; T0 = 0 / 64 / 1,024 / 4,096 / 5,430: **7,548 / 12,971 / 25,852 / 67,425 / 85,468** cycles per step,
i.e. +1.5k over hw-002 while the far pages are empty (the step still crosses the corridor: m / r out, the
partials back) and **+5.0k once they hold data** (packet out, m and r out, the max and sum partials and acc in:
6 crossings of ~410 hops, ~2 cycles per hop), as the hop model of §4 predicts (~5.5k).

**CS-3, near-first** (`kv-pages-hw-004`: hw-003's geometry with the near-first fill, so the near sub-pool
holds positions 0 .. 2,175 and the far one 2,176 .. 5,439): **bit-exact in all 6 contexts**; T0 = 0 / 64 /
2,100 / 2,175 / 4,096 / 5,430: **5,767 / 8,054 / 77,016 / 78,954 -> 79,282 / 79,295 / 85,690** cycles per step.
Until the far pool is reached a step costs what one sub-pool costs (T0 = 0: 1.8k less than hw-003, the corridor
is skipped); at T0 = 2,175 the far pool joins in the middle of the launch (position 2,176) and adds ~330 cycles
while the near pages are the fullest. **The price**: near-first stacks the first 2,176 positions on 16 pages, so a
step sweeps up to 136 slots where breadth-first over all 40 pages sweeps at most 55 (T0 = 1,024: ~40k by the fit
below, against 25,852 measured breadth-first in hw-003). Near-first only pays while the corridor (~5k cycles
here) costs more than the extra slots (~545 cycles each), i.e. for the first ~9 slots per near page (§8).

**Cycles vs context**: per step ~5.4k + 545·(s - 1) with s = ceil((t+1)/NP): the sweep covers only filled
slots, so the cost follows t/NP, not the capacity. Per slot: QK + score reduce ~244 (K decode ~16), softmax PE
~155 (exp ~88, p rounding ~37), PV ~170 (V decode + scale ~30). `gen/kv_pool.step_model` (constants fitted
to this sweep) is within 2 % at every point of hw-001 and within 4 % of hw-002 for s >= 2 (+22 % at s = 1, the corridor term). For a pool shaped like floorplan v3 (a 135-page strip + a corridor
+ a 10 x 38-page edge sub-pool: 515 pages, 70K positions) it gives ~17.6k cycles per layer at 1K, 21k at 4K,
34k at 16K, 52k at 32K, 87k at 64K with the positions spread over all pages (near-first instead keeps the
first 18,496 positions on the slot: §7.1, §8); the fixed part is the 38-strip chains (a 20 x 19 edge sub-pool
halves them).

## 6. Capacity formula

Per KV group:

    NR    = floor((49,152 - F - stack) / b),   b = NL·(2·32 + 2) (FP8) or NL·128 (f16) bytes per slot
    T_cap = NP · NR                             NP = pages of the group's pool (sum over its sub-pools)
    PEs   = 9 · NP

F = fixed bytes of the fullest cache-PE variant (link report): F = 12,704 B (FP8), 10,976 B (f16), stack
512 B, NL = 4, NR even -> NR = 136 (FP8), 72 (f16). The context of the model is min over the 16 KV groups
(4 regions x 4) of T_cap: 136 pages x 136 = 18,496 positions in the release program. Floorplan v3's
water-filling model (~500 pages per group, an upper bound): T ~ 68K positions (FP8); its explicit placement
(§8 item 1) holds 44,352. Cycles per attention layer at position t depend on s = ceil((t+1)/NP) and the pool
geometry only (§5).

## 7. In the region program (`gen/region_attn.py`, `gen/mlp.py --attn-R 136 --attn-NR N --attn-kv fp8|f16`)

`AttnArea` builds one `KVPool` per KV group in pass mode (`framework/csl/lib/runctl.csl`: f_init arms the pool once,
then one f_run per position of NL steps):

* **Sub-pool 0 = the slot**: one page on each of the group's R = 136 rows in the 9 columns beside the band
  (x = XA+1 .. XA+9). It replaces the earlier cache grid in the group's spare rows and its L-shaped attn.q /
  attn.done paths ([attn-band](attn-band.md) §10, §11).
  Capacity 136 x NR per group: **fp8 NR = 136 -> 18,496 positions (production)**, f16 NR = 72 -> 9,792.
* **The band column is the source column**: slice c's packet [v | k | q5 .. q0] leaves its v row
  (yq[c] = Y0 + 14(7-c) + 13) straight east on kv.qx; the owner of slice c sits on the q0 row
  (yacc[c] = Y0 + 14(7-c)) and returns ob straight west on kv.done into the band column, which carries it
  down to the gate rows as before; yred = Y0 + 68. The band's ob turn (rx EAST, tx SOUTH) is set on the q0 rows
  only: the pool may give kv.qx and kv.done the same color, and the v rows keep the packet's root route.
* **kv = 'fp8'** (production default: E4M3 codes + an E8M0 scale per 32 dims) or **'f16'** (exact). fp8: the
  band's k and v rows quantize their 32 values (`csl/attn/region_band.csl kv_quant`: E from the f32 bits of
  absmax, codes by `csl/lib/fp8.csl quantize_f16(x, 32, 2^E)`, packed two per word) and send 9-word segments
  ([8 code words | E8M0]); the packet is 114 words instead of 128 (`band_packet`, `gather_words`).
* **Host**: `host/region_uploads.attention_uploads` writes `kv` page by page (`AttnArea.cache_words`, i.e.
  `ref.kv_pages.cache_words` over the pool's page spans) and ctl to every band and pool PE.
  **Reference / emulator**: `ref.attn.band_engine_order` runs the core as `ref.kv_pages.engine_order` with the
  area's plan (`ref.region_attn.band_plan(ab)["pool"]`), so `ref.region_attn`, `ref.region_gdn` and
  `host/emu_device` take every order from the plan; the production plan (`ref/real_layer.PRODUCTION`) is
  136 pages x NR 136, fp8, and `EmuDevice` caps its capacity at the plan's.
* **Far pools** (the larger-context design of §8, not used by the release program; strips of the wafer
  floorplan) join as further sub-pools (`AttnBand(subs=...)`, nearest
  first) through corridors in the slot's columns (§4); `within_hops` cuts them to a hop bound (default 450).
  Positions fill in the hybrid order (§2: the near pages to d0, then the far ones, then all), and a sub-pool
  t has not reached takes no part in the step (its PEs skip the step without posting anything; its parent
  skips the corridor), so short contexts never pay a far corridor (`csl/attn/kv_fill.csl`). The
  region program has the slot only: the strips lie outside the region, so they come with the wafer program
  (gen/wafer.py, §8).

### 7.1 Verified

* **FP8-KV gate** (`sunny_morning`): the emulator with the fp8 plan, greedy (37 tokens to EOS), against the
  fp8-KV CPU reference (`host/ref_device.py --kv fp8`) forced on its ids: **tie-aware pass**, no divergence. At
  generated index 15 and 22 the emulator takes the other member of an exact tie (1814 / 64190, both 17.375;
  264 / 19053); it leaves the bf16-KV emulator's ids at index 15.
* **Emulator = region reference** (a check script of the development tree; production plan fp8 136 x 136, real
  weights, region 0's 8 blocks gmgmgmam, 3 positions): every block's h **bit-identical**.
* **Simulator** (`gen/mlp.py --W 16 --H 136 --gdn gmgmgmam --attn-R 136 --attn-NR 8 --attn-kv fp8|f16`,
  `tests/test_region_gdn.py --passes 3 --pos 300`: 300 random cached positions uploaded page by page, then
  3 positions, every pass's h, the appended K/V slots and the band intermediates checked):
  **fp8 and f16 bit-exact in every field** over the 3 passes (GDN 7,629, MLP 6,912 cycles per block in both;
  attention 16,158 (fp8) and 14,256 (f16)).
* **CS-3, full size, real weights, fp8** (run `kvr-real-l16-fp8b-hw-001`: 320 x 544 centre, gmgmgmam x 4,
  136 pages x NR 136 per group = 18,496 positions; io vectors from an emulator trace in fp8 mode):
  **32 blocks x 32 positions bit-exact vs the emulator** (h after every block).
  Memory (link report): cache_kv 48,624 B (528 B stack room), softmax_kv 32,416 B, region_band 22,608 B; the
  cell and row-end classes unchanged.

| CS-3 cycles, positions 0 .. 31 | GDN block | MLP block | attention block | region pass (32 blocks) | positions per KV group |
|---|---:|---:|---:|---:|---:|
| earlier cache grid 16 x NR 8 (`bs-prod-wide-hw-001`) | 10,726 | 9,057 | 17,387 | 343,252 | 128 |
| paged pool fp8 136 x 136 (`kvr-real-l16-fp8b-hw-001`) | **10,719** | **9,061** | **18,491** | **347,779** | **18,496** |

  +1.1k cycles per attention block at a short context (s = 1 slot per page) = the pool itself, -0.8k (in f16
  it is faster than the grid: 16,788 vs 17,543 on the same tree, below) + the fp8 path, +1.9k (the band's E8M0
  quantizer on the k / v rows and the K / V decode; the simulator shows the same +1.9k on one tree, above).

* **f16** (secondary, `kvr-real-l16-hw-002`: 136 pages x NR 72 = 9,792 positions; an earlier build, before
  the faster block kernels): **32 x 32 bit-exact** vs the emulator in f16 mode; attention block 16,788 (the
  cache grid at that point: 17,543), GDN 11,990, MLP 9,883 (the earlier cells).

**Attention vs context** (CS-3, the fp8 full-size region, `tests/test_region_gdn.py --passes 2 --pos P --no-ref`:
P random cached positions uploaded page by page, cycles of the second pass, position P + 1; s = slots per page):

| position | s | attention block | GDN | MLP | region pass (32 blocks) | run |
|---:|---:|---:|---:|---:|---:|---|
| 0 .. 31 | 1 | 18,491 | 10,719 | 9,061 | 347,779 | kvr-real-l16-fp8b-hw-001 |
| 1,025 | 8 | 22,247 | 10,719 | 9,059 | 363,064 | kvr-ctx-fp8-p1024-hw-001 |
| 4,097 | 31 | 34,514 | 10,721 | 9,056 | 411,925 | kvr-ctx-fp8-p4096-hw-001 |
| 9,217 | 68 | 55,143 | 10,724 | 9,061 | 494,940 | kvr-ctx-fp8-p9216-hw-001 |
| 18,433 | 136 | 91,581 | 10,734 | 9,069 | 640,830 | kvr-ctx-fp8-p18432-hw-001 |

Attention block ~ 17,950 + 541 s cycles (s = ceil((t+1)/136)). `gen/kv_pool.step_model` gives the core 6.4k at
s = 1, 22.7k at s = 30 and 81k at s = 136; with the rest of the block (~12.1k: the s = 1 block minus that core)
it predicts 34.8k and 93.1k against 34.5k (s = 31) and 91.6k measured. At the full slot (18K positions)
attention is 4 x 91.6k = 57 % of the region pass. More pages per group divide s: the same 18K positions over
floorplan v3's ~515 pages would be s = 36 (~37.4k per block + ~5k of corridor), which is what the fill policy of
§8 is for.


## 8. Far sub-pools, integration and open points

Items 1 and 2 are the larger-context design: far sub-pools in the strips between the regions, about 44K
positions ([future work](future-work.md)). The release program (rc2) does not use them; its pools are the slot
alone (one sub-pool, 136 pages x NR 136 = 18,496 positions per KV group). The run-time page word of item 5 and
the position tag of item 6 are part of the release program.

1. **Wafer strips (built up to gen/wafer.py; not in the release program).** The floorplan's band data for the
   `v3p-final-b16` placement (`gen/floorplan.py`; per group y0, Gy, the slot-aligned strip 0, the strips west
   and east of it, the reserved routes) drives `gen/region_attn.far_spec`, which gives `gen/mlp.py`
   (`attn_far`) one far sub-pool per group in region coordinates; `AttnArea(far=...)` then builds each group's
   own pool (NR 132 with a band):
   * **Two-sided sub-pools** (`SubPool(k0)`): strips on both sides of the root strip k0; the row chains run over
     the other strips to the east end, whose owner sends the total to the root strip's owner (the fin link,
     kv.fin / kv.fins; roles xfr / xfs on the corridor link slots, so a two-sided sub-pool has no child: queue
     budget). Simulator bit-exact.
   * **Corridors** in the slot columns from the group's rows to the region edge and on to its band; the groups
     whose bands lie nearest the region are built first, the farther ones hold their bands' and corridors'
     colors. **Colors**: the region's own colors are held only where its routes cross the area (the row
     reduces' 2 colors on every area PE, the links on the band column, the hand-off colors within 64 rows of
     the head row), the floorplan's reserved routes on their rectangles: every group of all 4 regions fits
     (15-17 pool colors). Context 44,352 (b16).
   * **Held for the embedding**: the west slices' crossing links ([embedding](embedding.md) §10.2) pass through
     the middle-strip bands of regions 0 and 3 (x 8..159, y 565..608, every PE a far PE). The band data holds
     8, 12, 13, 16 and 17 there (`reserved_routes` "embedding west-slice crossing", one entry per color); the
     embedding takes its crossing colors from that set. No cost: regions 0 / 3 keep 44,352 / 46,992
     positions, and without the holds the pools used 0-7, 9-11, 14, 15, 18, 19 there.
   * **Verified** (far pages in use, every check bit for bit, h exact on every pass), with a one-region test
     generator of the development tree (not in this release): simulator, a 16 x 136 region (one two-sided band
     per group, d0 2), 3 passes from position 300. CS-3 `rfar3-hw-003`: the full-size region 3 of b16 with its
     four bands (348 x 583, NR 132, d0 8), 2 passes from position 1500; block medians MLP 9,065, GDN 10,721,
     attention 26,979 cycles. Its first two attempts had h exact but 8 gate-row records off: subnormal
     y = bf16(ob·s), which the PE keeps and the reference flushed (3 of them quantized to -0 instead of +0); the
     reference now keeps them (`ref/attn.py`, [attn-band](attn-band.md) §4). With the embedding holds (the color
     assignment of the b16 placement): `rfar3-hw-004`, the same test, bit-exact (attention 26,980 cycles).
   * **Host / reference / emulator**: ctl and cached pages of the far strips (`host/region_uploads`), each group's
     pool in `ref.region_gdn` / `ref.real_layer` (`AttnArea.group_band`), the test reads the page where it lives.
   * **For gen/wafer.py**: `gen/region_attn.far_parts(plan)` gives the attention area's region text (its slot PEs
     carry the group's corridor roles and fill segments, so it differs per region) and the far PEs' tiles and
     routes (region coordinates).
2. **Fill policy (built: the hybrid order, §2; not used by the release program).** With far pools near-first
   would keep every context up to the near pool's capacity on the slot alone (s up to 136); the hybrid order
   fills the slot to d0 (8 for a floorplan-v3-shaped pool, `best_depth0`), then the far pages to d0, then
   spreads, so past d0 x NP the fullest page follows t / NP. Measured on CS-3: on a floorplan-v3-shaped pool (a
   136-page strip, a 400-row corridor, a 10 x 38-page far sub-pool: 516 pages; `kv-v3-nf-hw-001` near-first at
   NR 136, `kv-v3-hyb134-hw-001` hybrid d0 = 8 at NR 134; both bit-exact in all 6 contexts), cycles per step:

   | context | 64 | 1,024 | 2,048 | 4,096 | 9,216 | 18,432 |
   |---|---:|---:|---:|---:|---:|---:|
   | slots on the fullest page, near-first / hybrid | 1 / 1 | 8 / 8 | 16 / 8 | 31 / 8 | 68 / 18 | 136 / 36 |
   | near-first | 6,597 | 10,318 | 14,320 | 22,555 | 43,439 | 79,878 |
   | **hybrid** | 6,638 | 10,343 | 16,297 | **19,329** | **25,219** | **34,600** |

   Below d0 x 136 = 1,088 positions both are the same (the far pool and the corridor skip the step); once
   the far pages are in use a step pays ~6k for the corridor and the far sub-pool's 10-strip chains (the
   model says ~10k, so `best_depth0` leans to larger d0 than needed), and from ~3K positions on the hybrid
   is faster: -14 % at 4K, -42 % at 9K, -57 % at 18K. In a region with such a pool the attention block would
   be ~12.1k more (the band): ~47k instead of 91.6k at 18K.
   **Memory**: cache PEs with corridor roles are fuller than the slot's (near-first, NR 136: 224 B of stack
   room on the v3-shaped pool; the region's single sub-pool: 528 B). The hybrid's second segment costs them
   a further ~0.2-0.6 KB of code (NR 134: 176 B of room, NR 136 does not link), so pools with far sub-pools
   need NR 132 for 512 B of stack (-3 % positions) or a code diet of the corridor-role cache PEs. Pools with far
   sub-pools therefore use **NR 132** (`gen/floorplan.py NR_FAR`; 148 with memcpy-free cache PEs). A
   short diet found ~0.4 KB of hybrid code on those PEs (the fill segment selects in f_rpc, finish_step and
   got_q, u32 compares) and nothing that trims it without slowing the kernel: 512 B at NR 136 needs ~0.66 KB
   (near-first is already 288 B short there), i.e. the single-buffered score chunk (-384 B, ~+2.5 % cycles
   at full pages) or a CH 8 decode shadow (-512 B, ~+1.6 %). The region program (one sub-pool) compiles the
   second segment out and stays at NR 136 (18,496 positions per group on the slot alone).
3. **GDN-area idle rows** (west of the band, gen/floorplan `gdn r*`) are not usable: a sub-pool extends east of
   its source.
4. **Batched MTP verify** (P > 1 queries per pass) is not in the paged kernels; the streamed verify
   ([mtp](mtp.md)) uses them as they are (one position per pass).
5. **Program variants (ELFs) and load time.** cslc emits one ELF per distinct (program, parameter values,
   routes of the PE): a probe (6 PEs, one program) gave one ELF for two PEs with equal params and routes and one
   more for an extra route; the memcpy column only matters at the first and last column. Counting KV PEs that
   way reproduces rfar3-hw-003's 8,688 cache_kv ELFs exactly. Load time grows ~1 min per 1k ELFs. The four b16
   regions with their bands (52,884 KV PEs), counted with the model:

   | what is run-time data | KV ELFs |
   |---|---:|
   | nothing (each page's L1 / L2 as program parameters) | 35,091 |
   | **the page's L1 / L2 (ctl word 2, built)** | **5,463** |
   | the whole fill (every segment field) | 5,463 |
   | + the queue colors | 5,463 (the colors are in the routes too) |
   | + the pools' own routes and colors (not built) | 178 (cache 136, softmax 42) |
   | no routes at all (floor) | 154 |

   **Built**: ctl = [t0, l0, L1 | L2 << 16] on every cache / softmax PE (`KVPool.ctl_word`,
   host/region_uploads); the sub-pool's segment fields stay compile-time (one value per sub-pool). Stack
   (`framework/tools/mini_link.py`: one PE per program class, cslc + framework/tools/sram_classes.py, the same numbers as the full
   links; b16 region 3 + bands linked in full: 2,530 ELFs instead of rfar3-hw-003's 11,017, cache_kv 1,274
   instead of 8,688, as the model says): the run-time page word costs cache_kv +16..48 B; cache_kv's first
   arm is now one out-of-line `arm()` for f_init and f_run (kv_fill.set was inlined in three places), which
   gives back 96..272 B. cache_kv stack room before -> after: b16 far pools 736 -> **784 B** (the
   corridor relay), slot-only production region (NR 136) 528 -> **784 B**, the gated host hand-off wafer
   (`gen/wafer.py` without --handoff) 496 -> **752 B**, MTP region 23,312 -> 23,296 B; softmax_kv +16..48 B
   (16 KB of room).
   **Verified**: simulator (the slot-only 16 x 136 region, 3 passes from position 300) and the pool
   simulations (far pages in use: near tier, far tier, spread; launch and pass mode) bit-exact; CS-3
   `rfar3-p1-hw-001` (b16 region 3 + bands with the page word, the out-of-line arm and runctl's i32 credit)
   bit-exact, 2 passes from position 1500, compile 16 min. Its load: from the job's system assignment to the
   uploads done 496 s instead of 837-866 s in rfar3-hw-003 / -004 (2,530 ELFs instead of 11,017); the test's
   own clock to "uploaded" 715.5 s instead of 911-1,876 s.
   **Not built: the routes and queue colors as data.** The pools' routes and queue colors would be set at
   f_init from a per-PE table (`tile_config` color config and queue encode, as the embedding holders' rt_cfg),
   178 KV ELFs on b16 (~0.2 min of load instead of ~5.5; compare [future work](future-work.md), "Compile and
   load time"). Estimate: ~150-300 B of code and ~20-40 B of table per cache PE (10-15 routed colors), so the
   tightest cache PE would drop to ~400-550 B: at 512 B that needs NR 130 (-1.5 % positions) or a code diet,
   and it competes with the MTP rollback's tag code ([mtp](mtp.md) §7.4, ~120-200 B on the corridor relay).

6. **Position tag (`--pos-tag`; the release program uses it for the on-chip conversation reset,
   [architecture §8](architecture.md#8-the-position-tag-and-the-conversation-reset); the design is
   [mtp](mtp.md) §7.4, item 3).** With
   `SlicePlan.pos_tag` the band's v rows end every packet with the step's position (one u32 word after the band
   packet, bits 0..16, the rest 0; `kv_pool.with_tag`, QW 114 -> 115) and the pool follows it:
   * a cache PE whose counters are not at the packet's position (a rollback, or p = 0: a new conversation)
     re-derives its fill (kv_fill set); every PE then sends its page's header on srow before any score,
     8 x (s + 1024 active + 2048 child_active) at the softmax PE (exact), which keeps no fill of its own;
   * every PE takes part in every step: a sub-pool the position has not reached forwards the packet (its
     relays, into its corridor too) and ends the step on the header; a parent waits for a child's total only
     when the child is reached;
   * ctl stays [t0, l0, page word]; t0 is not used (the first packet sets the fill), and a new conversation
     writes nothing: stale slots are never read (s comes from p) and the new appends overwrite them.
   TAG / TAG_AT are optional program parameters (gen/kv_pool.py emits them for a pool whose packet layout has
   the tag, `with_tag`): without the tag every layout is byte-identical (checked: the slot-only production
   region, b16 region 3 + bands, the pool test). The band / route side and the switch are `SlicePlan.pos_tag`,
   `--pos-tag`, AttnBand / AttnArea `tag_c`, `csl/attn/region_band.csl` and the tag route (`gen/ptag.py`).
   **Verified** in the pool simulator (`gen/kv_pool.py --tag --band-packet` with the pool's component test
   driving a schedule of positions; a far sub-pool in use; every step against the reference on the
   cache it sees, every verified step against the plain run): rollbacks across A (14-17, 15-18; 6,599 cycles
   per step) and S2 (46-49, 47-50; 7,502), and a conversation reset (0-12, then 0-14 with other q / k / v:
   the second conversation equals a fresh run; NL 1, d0 1 so that both conversations cross A = 8; 5,345)
   bit-exact. **Stack** with TAG (one-row link layouts): b16 far pools cache_kv 976 B (720 without: the corridor relays lose the skip loop and
   the corridor guard), slot-only production region (NR 136) 544 B (768), softmax_kv >= 17,008 B.

**Cheaper variants** (estimates, not built): QK with the vector over the chunk's slots (the old kernel's form, K^T
shadow) for full chunks: ~110 instead of ~180 cycles per slot; the softmax PE's exp and p rounding over
6s values (~80 cycles per slot) split over two PEs or done on the cache PEs; single-buffered chunks for 384 B
more cache (NR 137).
