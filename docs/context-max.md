# Maximizing the on-chip context (design note)

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the larger-context floorplan. rc3 builds the v3p-final-b16-trim placement with 44,352 positions: see [architecture](architecture.md#1-the-wafer-map).

**Status.** This note is the context-maximization study: how much KV cache one CS-3 can hold with all inference on
the wafer (vocabulary head, embedding and every layer; nothing on the host, no second system), using only lossless
compression. Most of it is **not part of the rc2 release**: floorplan v3, the far KV pools in strips between the
regions, and the placement with about 44K positions are unreleased designs (§2, §5, §11; see
[future work](future-work.md#longer-context-about-44k-positions)). `gen/floorplan.py` holds those floorplans and
placements; the release imports only its rectangle helpers. Two results of the study **are used by the release**:

* the lean FP8 cache PE with **136 positions** (§4): with every KV page beside its attention band, 136 pages x 136
  positions = the release's 18,496 positions per conversation;
* the **memcpy-free cells** (§6, §6.1-§6.5): the cells carry no host-transfer runtime, which gives each 2,896 B
  more room, and load their weights through their column's head (`gen/mlp.py --mcfree`, `gen/mcfree.py`,
  `csl/lib/cellload.csl`, `csl/lib/no_memcpy.csl`, `csl/mlp/cell.csl` with `MEMCPY = false`).

## 0. Answer

| Configuration | Context (positions) | Binding constraint |
|---|---:|---|
| **the release**: every KV page beside its band, the embedding table in its own strip | **18,496** | the slot (the cache columns beside the band): 136 pages of 136 positions per KV group |
| v3, with the embedding records still needing ~27.7k whole strip PEs (`v3p-today`) | 18,496 | the top strip and the middle strip beside the MTP region hold the embedding, so 12 of 16 KV groups get no far pages |
| v3 with cell holders for the embedding, strips of 20 / 40 / 20 rows (`v3p-final`) | 43,032 | the east-column middle bands: 190 far pages |
| **v3-b16, strips of 20 / 44 / 16 rows** (`v3p-final-b16`, the study's target) | **44,352** | the 4 top-strip groups: 136 slot + 200 far pages at 132 positions |

* **The MTP region decides the ceiling.** It is a 331 x 40 rectangle and needs a 40-row strip; only the middle
  strip has one, between the two region columns' attention columns. The 8 middle-strip bands therefore keep strips
  on one side of their strip 0 only (§11.4, §11.6).
* **128K positions do not fit** in any of these placements ([memory-budget.md](memory-budget.md) §1).
* The water-filling model (§5, §8) is an upper bound (41.6K-56.8K for the same steps): it ignores the MTP rectangle's
  shape and the one-band-per-row rule. The placements of §11 are the explicit ones.

## 1. Inputs

| Quantity | Value | Source |
|---|---:|---|
| program area | 755 x 1,170 = 883,350 PEs = 43.42 GB | CS-3 762 x 1,172 minus memcpy's 7 columns and 2 rows |
| region | 348 x 545 (320 x 544 cells + head row + row end + GDN area 17 + attention area 10 columns) | region plan |
| vocabulary head | 58 x 1,167 = 67,686 PEs | as built |
| KV per position | 33,792 B (FP8 + an E8M0 scale per 32 dimensions, 16 layers) + 2,112 B for the MTP layer | plan |
| memcpy in a cell | 3,016 B | measured (the fullest cell's ELF) |
| memcpy-free stub | 180 B | measured (a benchmark PE) |
| MTP layer | 0.477 GB (FP8 372 MB + BF16 fc 105 MB) | checkpoint |
| cycles per hop | 2.33 (long rows) | measured, CS-3 |

## 2. Floorplan v3

```
 x:   0 ............................ 347 348 349 ............................ 696 697 ...... 754
 y
 0    | top strip (20 rows): KV pages of regions 0, 1                                  |   lm_head |
 20   | region 0 (layers 0-15)          |g| region 1 (layers 16-31)                     |  58 x 1167|
 565  | middle strip (40 rows): KV pages of all four regions (MTP rectangle here)         |           |
 605  | region 3 (layers 48-63)         |g| region 2 (layers 32-47)                     |           |
 1150 | bottom strip (20 rows): KV pages of regions 2, 3                                |  1167..   |
```

* The 79 spare rows (all below the regions in the earlier layout) and the gap row become three strips, so every
  region has 20 free rows along both of its long edges. v3 keeps the earlier snake by rows (region 0 top-left);
  the release's closed-loop program instead runs the snake by columns from the bottom-left region, with the
  embedding table in the rows below ([floorplan.md](floorplan.md)).
* Hand-offs 0 -> 1 and 2 -> 3 are as before; 1 -> 2 runs 585 hops vertically instead of 546 (+93 cycles per pass).
  The hand-off planner places all three with no shared links, and a full-size wafer of four regions with these
  hand-offs compiled.
* The vocabulary head stays in the east strip as built. The embedding moves into **holders**: spare words of other
  programs' PEs (§7). The MTP layer gets its own rectangle in the middle strip (§11).
* Rejected: attention areas at the region edges (+160 hops per attention link), one 80-row middle strip (group 0 of
  the top regions would be 545 rows from it), transposed or 1 x 4 regions (they do not fit 755 x 1,170).

## 3. Where every GB goes

An accounting of the 43.42 GB for an earlier variant of v3 (the MTP layer's blocks in region 3's cells) is
superseded by the explicit placements of §11. It counted the GDN areas' idle rows as KV pages, which a far
sub-pool cannot use ([kv-pages.md](kv-pages.md) §8); those rows hold embedding records instead.

## 4. KV pages and the cache PE target: NR = 136

A **page** is 9 PEs side by side in one row: 8 slice PEs (32 head dimensions each) and the row's softmax PE. It
holds NR positions of one KV group for the region's 4 attention layers. Each slice PE stores
4 x (32 K codes + 32 V codes + 2 E8M0 scales) = **264 B per position**. Pages fill breadth first, so short contexts
stay fast. The cache PE's budget, per build (stack and code included):

| Item (bytes) | Earlier cache PE | NR 128 | **NR 136 (target)** | NR 152 (memcpy-free) |
|---|---:|---:|---:|---:|
| task table | 1,024 | 1,024 | 1,024 | 1,024 |
| memcpy runtime | ~4,012 | 4,012 | 4,012 | 180 |
| code (+ FP8 decode, paging, chunk loop) | 2,224 | 3,000 | 3,700 | 3,700 |
| .data.lo + .data | 264 | 264 | 264 | 264 |
| q packet (FP8: 6 x 32 f16 + codes + scales) | 512 | 448 | 448 | 448 |
| PV accumulator | 768 | 768 | 768 | 768 |
| owner-only o / ob arrays | 3,072 | 3,072 | 0 (epilogue in scratch) | 0 |
| score and p scratch | 36 x NR | 576 (16-position chunk) | in the arena | in the arena |
| f16 decode shadow | - | 1,024 | in the arena | in the arena |
| scratch arena (chunk scores, p, decode shadow) | - | - | 1,600 | 1,600 |
| page descriptor, misc | ~400 | 400 | 400 | 400 |
| stack | 1,024 | 512 | 512 | 512 |
| **fixed total** | 12,496 + 1,024 stack | **15,360** | **13,248** | **9,024** |
| **positions: (49,152 − fixed) / 264** | 104 | 128 | **136** | **152** |

* **Built** (`csl/attn/cache_kv.csl`): it links with 12,704 fixed bytes at NR 136 and is bit-exact on the CS-3.
  This is the release's cache PE ([architecture §7](architecture.md#7-the-paged-fp8-kv-cache)). A pool with far
  sub-pools needs 512 B of stack, which brings NR to 132 there (`gen/floorplan.py`, `NR_FAR`).
* **FP8 decode.** E4M3 -> f16 is a bit trick, (c & 0x7F) << 7 | (c & 0x80) << 8, exact up to a factor of 2^-8; that
  factor and the E8M0 scales fold into the scores (K) and the probabilities (V). About 0.6-1 cycle per code.
* **Chunked scores.** 16-position chunks of the row reduce and of the p multicast, pipelined with QK and PV: about
  +0.8k cycles per attention layer when the pages are full.
* NR 152 would need memcpy-free cache PEs; it is not built.

## 5. Reach: routes, colors, hops

A page far from its band is reached through a **corridor**: routes from the band through the slot's cache columns
into a strip, crossed 6 times per attention layer (the packet out, the partial sums in, the maximum out, the max
partials in, the inverse sum out, the sum partials in; 2 colors). A route can use a color only if it is free on
every PE of the route; the free colors per PE come from the production region plan (`gen/handoff.py`,
`region_route_set`).

* The hop bound costs little capacity: on v3 without the MTP layer, a 400-hop bound keeps 98 % of the pages.
* Corridor cost: 6 x 2.33 x hops per attention layer while the far pages hold positions. At 400 hops that is
  about 6 % of a one-position pass.
* **Near pages first.** Filling the slot's pages first (breadth first inside them) and the far sub-pools only
  once those are full means that short contexts never pay for the corridors.
* In the earlier layout (all spare rows below the regions) the top regions' corridors would need about 1,300 hops
  and more than 20 colors on the bottom regions' slots, so their pools stop at the slot.

## 6. Memcpy-free PEs

The SDK's host-transfer runtime (memcpy) takes about 3 KB of every PE that imports it. A cell that does not import
it has room for more weights (the MTP region, [mtp.md](mtp.md) §6.1) or other data. The release builds its cells
this way (§6.4).

### 6.1 The experiment: what a memcpy-free PE needs

At first, a PE without the memcpy import stalled every device-to-host transfer (D2H) on its row. The cause, found
with the simulator's router trace:

* Every PE of the program rectangle takes part in memcpy. Commands (color 22) and host-to-device data (H2D, 23)
  run west to east through every router of a row, and D2H data (21) runs to the east edge.
* Every router a memcpy teardown wavelet passes stops on that color until the PE's task 29 leaves teardown.

A memcpy-free PE works when:

1. its router passes 21, 22 and 23 through: rx WEST, tx EAST, no RAMP;
2. 21 and 23 have `.teardown = true`, so they start in teardown as with memcpy, and the PE leaves teardown once
   at start;
3. task 29 is unblocked, and its handlers for 21 and 23 only call `tile_config.teardown.exit`;
4. every fabric operation is asynchronous: a synchronous receive holds the CE, task 29 never runs and the row
   stalls;
5. the host keeps the PE out of every H2D and D2H region of interest.

| Variant (3 rounds of H2D + launch + D2H on two rows) | Simulator | CS-3 |
|---|---|---|
| no routes / pass-through without teardown handling / synchronous receive | stall | - |
| pass-through + teardown handling; the bare PE at the west end, in the middle, two in a row | **passed** | **passed** (8 x 2, bare PEs at x = 0, 3, 6; run `mcfree-hw-001`) |
| the bare PE as the east-most PE of its row | stall | - |

* **The east end.** A memcpy-free PE forwards commands and H2D data east; the memcpy column east of the program
  does not take them, and after 4 wavelets the back-pressure stalls the row (sinking them instead would deliver
  memcpy's control wavelets to unbound control tasks). So **the east-most PE of every row must keep memcpy.** In
  the wafer program this holds by itself: the vocabulary head, all memcpy PEs, is east of the regions. A
  region-only program adds one idle memcpy column (`csl/mlp/idle.csl`), and `gen/wafer.py` without a head adds one
  east.

### 6.2 Loading over the fabric

A memcpy-free cell cannot receive H2D data, so its words must come over the fabric from a PE that has memcpy. A
benchmark (in the development tree) streamed words from a column head to the cells below it:

* **Path.** The column head (memcpy) forwards a stream of words onto a load color.
* **Delivery in the benchmark.** The cells took their words by their routers' counter filters (memcpy's own H2D
  round robin): cell k of an N-cell line has init_counter = (N − k) mod N, max_counter 0, limit1 N − 1, so it
  receives every N-th wavelet with one asynchronous receive.
* **Call size.** One streaming H2D call of 32-bit words must stay **below 32,768 words** per PE; at 32,768 words and
  above the call stalls, in the simulator and on the CS-3, while calls of 32,000 words work (`gen/mcfree.py`,
  `MAX_STREAM_WORDS`).
* **Rate.** Into a single head the host delivered 79-94 MB/s; 272 cells x 9,216 words (10 MB per load, the
  production size of a half column) loaded correctly on the CS-3 twice in a row (run `colload-hw-009`). Streams into
  many heads at once reach the host's copy rate (§6.5).

### 6.3 Bytes each cell gains

Net, per cell: the memcpy module (3,016 B) and the parts that need it (run control, exports, cycle-counter stamps
and stats), minus the start / load / task 29 code: **2,896 B** in every cell as built. The fullest cell goes from
48,368 B to 45,472 B (from 784 B to 3,680 B of stack room); over the 696,320 cells of four regions that is 2.02 GB.
The design uses for these bytes were embedding records, MTP blocks or, in the MTP region, larger weight tiles.

### 6.4 Memcpy-free cells in the region and the wafer (as built)

**Build switch.** `gen/mlp.py --mcfree` (plan.json `"mcfree": true`) is the production build: the layout sets
`MEMCPY_CELLS = false` and every cell gets `.MEMCPY = false`. Without the flag the cells keep memcpy: the debug
build, for statistics, the stack probe, `--profile` (refused together with `--mcfree`) and test readback of cells.
`gen/wafer.py` takes either kind of region plan.

**Cell program (`csl/mlp/cell.csl`, `MEMCPY = false`).**

* The memcpy import becomes `csl/lib/no_memcpy.csl`, a stub (`@import_module` takes a comptime path), and the
  layout passes `.memcpy_params = .{}`. No exports, no launches (`f_init`, `f_run` and run control's unblocks sit
  behind `if (MEMCPY)`), no cycle stamps.
* Task 29: `@unblock` of the teardown task, `@set_teardown_handler` on 21 and 23, each only leaving teardown.
* Every fabric operation is asynchronous (the collectives and the load).
* **The load rides the A.mcast receive** (its color, input queue and microthread), before the first x packet, so
  it takes no color, queue or microthread of its own:
  * the column's stream is NW32 rounds of H = 544 32-bit words, word i of a round for the cell of row block i
    (`host/region_uploads.py`, `cell_streams`);
  * every cell receives the whole stream. `start` (comptime-activated: `teardown.exit` on 21 and 23, then the first
    receive) and `lstep` (one per completed receive) write with stride 0: i + 1 words to weight word 0, then
    NW32 − 1 receives of H words to words 1, 2, ..., each ending on the cell's word of the next round, then the
    H − 1 − i words after the cell's last word to a junk word;
  * i is the PE's row (`get_y_coord()` in the layout) minus its region's origin row, minus 1 south of the head row.
    A per-row parameter would make every row of cells its own ELF;
  * the last receive activates the existing `arm` task, which arms the first pass; from then on the cell is purely
    arrival-driven.
* **Why not a router filter** (as in the benchmark of §6.2 and the first build): a counter filter needs a color of
  its own. On the A.mcast color it would have to switch to pass-all after the load, and that switch races with the
  other cells' last words still passing (in the simulator, x packets arrived rotated). A dedicated load color on
  every cell and head left the wafer's region 3 -> head lanes short of colors. (The header comment of
  `csl/lib/cellload.csl` still mentions the counter filter of the first build; the cells as built receive the
  whole stream.)
* Resources: two local tasks (`start`, `load_step`); the PE resource allocator no longer hands out local task 21,
  which memcpy binds on every memcpy PE.

**Layout (`gen/mlp.py`, `gen/mcfree.py`).**

* Every cell: 22 rx WEST tx EAST; 21 and 23 the same with `.teardown = true`.
* The load color LC is A.mcast's (10 at every size tried, up to 320 x 544). `check_amc` asserts that the A.mcast
  lines have the load's shape (rx toward the head, tx RAMP and away from it).
* **The head needs no load code beyond a route.** LC is also the heads' streaming H2D color
  (`MEMCPYH2D_DATA_1_ID`), given only to the heads' memcpy: the layout has a second memcpy parameter instance,
  `stream_memcpy`, for the head tiles; every other PE uses the plain one. For a streaming H2D, memcpy itself
  forwards the words from 23 into its output queue 0 on LC and sets LC's route at the head to rx RAMP, tx RAMP at
  comptime (a layout route on LC at a head would clash), so the layout routes A.mcast at no head.
  `csl/lib/cellload.csl` (imported by `csl/mlp/head.csl`) sets the A.mcast root route at start: rx RAMP, tx NORTH
  and SOUTH with centre roots, SOUTH with edge roots. The stream, and later every A packet, leaves the head into
  its column, and the head's CE does nothing for the load.
* A region-only program has an idle memcpy column (`csl/mlp/idle.csl`) at its east edge (§6.1).
* `cslc` needs `--params=MEMCPYH2D_DATA_1_ID:10` (plan.json `cell_load`; `gen/mlp.py --compile` and
  `gen/wafer.py --compile` pass it): the runtime finds the streaming color by that layout parameter, and a
  parameter's default is not recorded in the compile output
  ([developer guide §5](developer-guide.md#5-compiling-on-the-cluster)).

**Wafer program (`gen/wafer.py`, `gen/mcfree.py` `wafer_region_text`).** The memcpy-free region layout is turned
into the form the wafer generator places:

* the plain memcpy instance at the region's width (widened to the program), the heads' `stream_memcpy` directly at
  the program size;
* the region's idle column dropped: east of the regions is the vocabulary head;
* the cells' load origin row per region (regions at different origin rows have different cell ELFs);
* the hand-off planner (`gen/handoff.py`) sees the cells' memcpy pass-through colors (21-23) in the region's route
  set and nothing else new: the load uses no color of its own.

**Host (`host/region_uploads.py`, `host/wafer_device.py`).**

* A column's stream is its H cells' words (the u16 weight words, then the BF16 scales, paired into 32-bit words,
  low half first), interleaved word by word: stream word w · H + i = word w of cell i.
* One streaming H2D per run of heads (the two runs of 160 heads west and east of the region's middle columns) and
  slice of 58 words per cell: 31,552 words per head per call (below 32,768, §6.2), 20.2 MB per call, 320 calls per
  region. The chunks are built when sent, so the load needs no second copy of the weights.
* No cell is in any memcpy region of interest; everything else uploads as before.

### 6.5 Results

**Bytes freed** (full-size link of a region, 320 x 544 cells, its 32 blocks, centre roots):

| | memcpy build | memcpy-free build | freed |
|---|---:|---:|---:|
| fullest cell | 48,368 B (784 B stack room) | 45,472 B (3,680 B room) | 2,896 B |
| mean cell | 47,672 B | 44,776 B | 2,896 B |
| smallest cell | 47,584 B | 44,688 B | 2,896 B |

Every cell size class frees the same 2,896 B. The heads grow by 48 B (`cellload.csl` and memcpy's streaming code);
every other program is unchanged.

**Simulator** (SDK 2.10.1): MLP regions (16 x 8), GDN regions (16 x 34), a 2 x 1 wafer of GDN regions with the
hand-off, and the same with a reduced vocabulary head ran bit-exact (head logits and tokens included), with blocks
about 80 cycles shorter than the memcpy build's.

**CS-3**, a full-size region (32 blocks, the checkpoint's weights, 4 positions of `sunny_morning`, against the
emulator): bit-exact at every position; the cells' 6.451 GB loaded in 33.6 s (192 MB/s) over 320 calls of 20.2 MB,
twice the rate into a single head; the program load (runtime start to the first upload) took about 2.3 minutes with
744 cell ELF variants, against about 14 minutes for a first build whose filter setting made 13,056 variants. Blocks
are about 80 cycles faster: the cells' cycle stamps are gone.

**CS-3**, four regions and the vocabulary head with memcpy-free cells (`sunny_morning`): 39 of 39 tokens equal to
the emulator's, the head check agreeing at all 39; the cells loaded through the heads in 27.8-30.2 s per region
(213-232 MB/s); a wafer pass of 1,391,232 cycles against 1,397,838 with memcpy cells (the region passes 0.3-0.8 %
shorter). The release loads its cells the same way, 27-30 s per region ([results §2](results.md#2-start-up)).

## 7. Embedding and MTP placement

* **Embedding.** The release keeps the whole table in its own strip below the regions (523 x 79 PEs, 1.77 GB at
  11.0 bits per value; [architecture §5](architecture.md#5-the-embedding-table)). For a larger context the study
  moves the records into **holders**: spare words of PEs that run other programs (non-cell region PEs, the head's
  cells, the KV pools' softmax PEs), the GDN areas' idle PEs and, with memcpy-free cells, the cells. The whole strip
  PEs the records still need then shrink to about 7,000 (§11), and the strips become KV pages
  ([embedding.md](embedding.md)).
* **MTP layer.** Either its own rectangle in the middle strip (13,240 PEs) or its blocks in region 3's memcpy-free
  cells (about 2.7 KB per cell). The placements of §11 use the rectangle, because the cells' freed bytes are needed
  for embedding records.

## 8. Levers (model)

The water-filling model's ladder, cumulative, on the earlier assumptions (positions at the model's NR):

| # | Lever | Positions |
|---|---|---:|
| 0 | the earlier layout: spare rows below the regions, NR 104, the embedding in a strip table, no MTP | 18,304 |
| 1 | floorplan v3 + the MTP rectangle + embedding holders | 29,640 |
| 2 | lean FP8 cache PE (NR 132; 136 on the slot alone) | 36,300 |
| 3 | memcpy-free cells (the embedding entirely in cells) | 51,480 |
| 4 | the MTP blocks in region 3's cells (no rectangle) | 59,268 |
| 5 | memcpy-free cache PEs (NR 148) | 64,528 |
| 6 | a 12-bit lossless lm_head (frees 291 rows of the east strip for KV; +~37k cycles per head evaluation) | 71,632 |

The release has the lean cache PE of step 2 and the memcpy-free cells of step 3, but not the strips and holders
they were counted for. The explicit placements of §11
replace this model's figures.

## 9. Generator

`gen/floorplan.py` (no SDK, no numpy) holds the floorplans as data: region origins, reserved rectangles, KV strips,
per-region zones and the program extent. Floorplans: `v2` (the earlier layout), `v3`, `v3-b16`, `v3-mtp-rect`,
`v3-mtp-region3`, `v3-max`. `pages()` and `assign_pools()` (water-filling, nearest page first) give per-group pages,
hops and corridor cycles. The production placements of §11 (`--placement`: `v3p-today`, `v3p-today-b`,
`v3p-final`, `v3p-final-b16`) are explicit rectangles; `--bands-json` writes each group's band.
`gen/wafer.py --floorplan NAME` places the four regions at a floorplan's origins and records the floorplan and its
placement in plan.json. None of this is used by the release program.

## 10. State of the pieces

* The lean cache PE (§4) and the memcpy-free cells (§6) are in the release.
* A full-size region with its far KV pages ran bit-exact on the CS-3 at position 1,500, with the far pages in use
  ([future work](future-work.md#longer-context-about-44k-positions)).
* The embedding holders were built and run bit-exact on their own.
* The MTP region program was built and run bit-exact on its own ([mtp.md](mtp.md) §6).
* The whole v3 program is not part of the release; the open problem there is the program's load time
  ([future work](future-work.md#compile-and-load-time)).

## 11. Production allocation of v3

The pieces compete for the strips. The study's placements give every component explicit rectangles with the
measured sizes (`gen/floorplan.py --placement`).

### 11.1 The conflict

| Who | Wants | PEs |
|---|---|---:|
| strips (supply) | top 20 rows, middle 40, bottom 20, x 0..696 | 55,760 |
| KV bands | one 10-row band per group in the strip next to its region: strip 0 x-aligned with the slot, strips west and east of it | 16 x 3,330 = 53,280 |
| MTP region | 331 x 40: only the middle strip has 40 rows, and only x 188..526 leaves the strip 0s free | 13,240 |
| embedding remainder | whole PEs in a strip next to region 0 | 27,699 without cell holders, ~7,000 with them |

Three rules fix the outcome:

* **One band per 10-row band row and region column**: every sub-pool of a group has its strip 0 at the slot's x,
  so two groups cannot share a band row in one region column.
* **Every group holds every position**, so the context is the smallest group's pages x NR.
* **The embedding's home columns sit next to region 0** (lanes into region 0's heads).

### 11.2 The placements

* **`v3p-final`** (cell holders built; strips 20 / 40 / 20): the MTP region at (188, 565); the embedding in the top
  strip beside the top bands and in strip-end columns (7,340 PEs). At NR 132: 4 groups at 190 far pages
  (43,032 positions, **binding**: the east-column middle bands), 8 at 200 (44,352), 4 at 370 (66,792). Hops from a
  band's centre to its farthest page are at most 395; while the far pages hold positions the corridors cost about
  5.9 % of a one-position pass, and the fill keeps contexts below about 1.1K off them.
* **`v3p-today`** (holders without cell holders): the embedding takes the whole top strip and the middle strip beside
  the MTP region, only the 4 bottom-strip bands exist, and 12 groups run on their slot alone: 18,496 positions.
* **`v3p-today-b`**: the same pieces with balanced bands; it needs embedding lanes from the bottom strip through
  region 3, which are not built.

### 11.3 Reserved routes

Routes that cross the strips; every component placed there must leave their colors free.

| Route | Where | Color | Built |
|---|---|---|---|
| hand-off 1 -> 2 (320 vertical lanes) | x 349..508 and 537..696, all middle-strip rows | 17 | yes |
| region 3 -> head lane | the middle strip's last row from x 298 east; column x 537 | 9; 16 | yes |
| MTP y -> head | from the MTP heads (row 565) east to the head's column heads: rows 565..584, x 519..696 | one color | no ([mtp.md](mtp.md) §6.7 item 3) |
| MTP inputs e, n | to the MTP's row-end column x 509 | one color | no ([mtp.md](mtp.md) §6.7 item 2) |
| embedding token route and lanes | from the head's corner west into the strips; lanes into region 0's heads | 9, 13 and trunk colors | for the middle strip |
| KV corridors | slot columns between the region edge and the band; 2 colors each | per pool | yes |

### 11.4 Why this arrangement

* **The MTP region stays where it was built**, (188, 565): no other v3 rectangle has 40 rows. Its east end leaves
  exactly one strip for the east-column bands west of their strip 0.
* **The embedding takes the top strip, not the middle**: the middle bands are already capped at 19-20 strips by the
  MTP region, while the top bands can give their east strips and still keep 20, so the top groups end level with
  the middle ones.
* **The bottom bands keep 37 strips**: no other group can use that area, and the extra pages only make their steps
  faster.
* Rejected: strips of 18 / 44 / 18 rows (about +5.8 %, an estimate, but it needs the regions and the MTP region
  moved and bottom-strip lanes); any placement that moves the MTP region out of the middle strip; the MTP blocks in
  region 3's cells (the freed bytes then cannot hold region 3's embedding records); a full-context MTP KV cache (no
  pages next to its pool).

### 11.5 What each component needs

* **KV pools**: far sub-pools per group from the placement's bands; the corridors in the slot columns; the reserved
  colors of §11.3 left free on band PEs; NR 132 for every group.
* **Embedding holders**: the whole PEs in the placement's embedding rectangles, the cell holders in regions 1-3,
  home columns above region 0's east half with lanes south into it, and the token route re-planned around the bands
  and the MTP region.
* **MTP region**: placed at (188, 565); its inputs to x 509 and its output to the head on the reserved color; its
  memcpy-free cells have memcpy PEs (band PEs) as east neighbours; its KV in its own 8 pages per group.
* **The wafer generator**: lays out the placement, places each component's output at its rectangle, and gives every
  component's routes to the hand-off planner as occupied.

### 11.6 Reshaping the MTP region: no reshape helps

The MTP region binds the ceiling (§11.4). The two 20-row shapes would fit the top or bottom strip:

| Option | Context (v3p-final otherwise) | Draft cycles | Verdict |
|---|---:|---|---|
| as built: 331 x 40 in the middle strip | **43,032** | 160,165 measured (f16 KV), 161,794 (FP8) | keep |
| one 662 x 20 in the top or bottom strip (640 heads x 8 hidden values, 19 cell rows) | 18,496 | ~210-250k (estimate) | worse |
| two halves of 331 x 20 (top and bottom strip) | 43,032 at best | ~165k (estimate) | no gain, and does not fit |

* **662 x 20** takes both band rows of its strip in both region columns, strip 0s included. Those 4 groups lose their
  band rows and the middle strip cannot take them in, so they run on their slot alone: 18,496. Each row would also
  carry twice the work: the draft (~210-250k cycles) would be slower than a region's pass at the 1,800 tok/s block
  target (~210k) and would pace the streamed verify.
* **Two halves** cut the top and bottom bands as the full rectangle cuts the middle ones, so the minimum stays 190
  pages. They do not fit either: 38 cell rows for 477 MB is 39.2 KB per cell on average, against the memcpy-free
  cell's 39,296 B weight cap.
* **Why no shape helps.** The MTP region takes about 4 bands' worth of area. Wherever it sits it costs that strip's
  groups, and since only one band fits per band row and region column, no other group can take up the slack.
* **A strip split helps a little instead**: with strips of 20 / 44 / 16 rows the MTP region stays put, the middle
  bands get 11 rows (209 pages east, 220 west), the bottom bands 8 rows (296 pages), and the 4 rows under the MTP
  region take embedding records. That gives 44,352 positions (+3.1 %), bound by the top bands at 200, for moving
  the bottom regions down 4 rows (§11.7). 20 / 48 / 12 fails: the bottom strip needs 2 x 8 rows.

### 11.7 The target: v3p-final-b16

**Floorplan v3-b16**: regions at (0, 20), (349, 20), (349, 609), (0, 609); strips: top y 0..19, middle y 565..608
(44 rows), bottom y 1154..1169 (16 rows); the vocabulary head at (697, 0) and the MTP region at (188, 565, 331, 40),
both as built. Every generator takes the origins from the floorplan, so the move is a regeneration
(`gen/wafer.py --floorplan v3p-final-b16`).

| Component | Rectangles (x, y, w, h) | PEs |
|---|---|---:|
| vocabulary head | (697, 0, 58, 1167) | 67,686 |
| MTP region | (188, 565, 331, 40) | 13,240 |
| embedding, whole PEs | top (188, 0, 161, 20), (537, 0, 160, 20), (0, 0, 8, 20), (349, 0, 8, 20); middle (0, 565, 8, 44), (690, 565, 7, 44), below the MTP region (188, 605, 331, 4) | 8,724 (needs ~7,000) |
| bands, top strip (10 rows) | r0g0 y 0..9, r0g1 10..19 at x 8..187; r1g0, r1g1 at x 357..536: 20 strips | 4 x 1,800 |
| bands, middle strip (11 rows) | west column x 8..187 (20 strips): r0g2, r0g3, r3g0, r3g1; east column x 519..689 (19 strips): r1g2, r1g3, r2g0, r2g1 | 4 x 1,980 + 4 x 1,881 |
| bands, bottom strip (8 rows) | r3g2 y 1154..1161, r3g3 1162..1169 at x 8..340; r2g2, r2g3 at x 357..689: 37 strips | 4 x 2,664 |

Groups at NR 132: top 200 pages -> **44,352 (binding)**; east middle 209 -> 45,540; west middle 220 -> 46,992;
bottom 296 -> 57,024. Hops are at most 396 (the corridors cost about 5.9 % of a one-position pass while the far
pages hold positions). The reserved routes are those of §11.3 on the new rows: the hand-off 1 -> 2 on 17 through all
44 middle rows, the region 3 -> head lane on 9 along row 608 and on 16 up column x 537, and the planned MTP output
and inputs.
