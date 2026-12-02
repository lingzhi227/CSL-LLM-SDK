# Final RMSNorm + vocabulary head + greedy argmax

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the head's second source (the MTP region's drafts). rc3 builds it, with the corner's draft chain: see [architecture](architecture.md#11-the-mtp-region-and-its-lanes).

The vocabulary head is one rectangle of 58 × 1,167 PEs in the east strip beside the 4-region program. The input
is the final h (5,120 bf16). The output is the token id (u32) at one PE, the corner, which also runs the closed
token loop (§7 item 5). The overview is in [architecture §4 and §6](architecture.md#4-the-vocabulary-head).

Verified (details in §5-§7):

* Simulator (SDK 2.10.1): bit-exact against `ref.lmhead.engine_order`, at the production cell shape with real
  lm_head rows and real final h, at a small synthetic shape with planted ties, and in a reduced wafer program
  (2 × 1 regions + a reduced head, every pass's token and logits).
* CS-3, the head on its own: **bit-exact** on real weights (0 of 1,986,560 logits differ, all 8 tokens right),
  **20,729 cycles per position** (27.7 µs at 749 MHz).
* The host head in the engine order, `host/vocab.Head(order="engine")`, passes the tie-aware gate on the
  sunny_morning emulator trace (§6).
* CS-3, the wafer program with the head (§7): all 39 generated ids equal the emulator's, and a wafer pass takes
  1.40M cycles (1.87 ms). With the closed token loop (§7 item 5) the host only launches and reads a log; the
  release, rc2, runs at 1,414,886 cycles per token (530 tok/s) and passes both gates on sunny_morning.

| File | Contents |
|---|---|
| `gen/lmhead.py` | `Geometry` (C × K inputs, R × M rows, padding), `plan` (collectives, colors, queues), layout emission (loops and route classes), `spec.json`, critical-path `model` |
| `csl/lmhead/head.csl` | column head: its K values of h (from the host, or kept from the hand-off: `csl/lib/handoff.csl` receive role), the final RMSNorm (`csl/lib/headnorm.csl`), f16(n) multicast up and down the column |
| `csl/lmhead/cell.csl` | f16 weight tile (K × M, column-major, × 2^16), `@fmachs` loop under `@map` with DSRs, row reduce |
| `csl/lmhead/rowend.csl` | row-reduce root, bf16 logits, local max and first index, its part of the two argmax phases |
| `csl/lmhead/corner.csl` | norm root (no values) and argmax root; holds the pass's token in rec[0] (the host's 1-word read); the token loop (§7 item 5) |
| `csl/lib/headnorm.csl` | the region heads' RMSNorm, with any K per head (ceil halves; the same ops for powers of 2) |
| `gen/weights.py` `lmhead_tiles` | the one packing of lm_head into cell tiles: device upload, reference and host head |
| `ref/lmhead.py` | `engine_order` (bit-exact, any geometry, vectorized), `reference` (the CPU reference's semantics), `make_inputs` |
| `host/vocab.py` | `Head(order="engine")`: the device's order on the host (`host/generate.py --head-order engine`) |
| `host/lmhead_uploads.py` | host transfers (cell tiles in row chunks, the heads' h and norm gain, the row ends' first index) and reads |
| `gen/handoff.py` `HeadTarget`, `gen/wafer.py --head` | the head in the wafer program: last region → head lanes, placement east of the regions (§7, [region-handoff.md](region-handoff.md)) |
| `host/wafer_device.py` | `upload_head`, `step()` (h2d region 0, one launch, 1-word token read), `last_h`, `head_logits`; `host/loop.py` skips the host head for it |

The head's own simulator / CS-3 test and its gate test on an emulator trace are component tests of the
development tree; they are not in this repository.

All programs run one pass (position) per f_run through `csl/lib/runctl.csl`; every PE unblocks the
command stream once per launch, when its part of the pass is done.

```
python3 gen/lmhead.py --prod --out debug/lmhead/prod                     # 58 x 1167, links in 46 s
# the wafer program with the head (full size: --region debug/real/h16 --cols 2 --rows 2 --lanes 3):
python3 gen/lmhead.py --C 7 --K 40 --D 256 --R 6 --M 32 --V 180 --out debug/wh/head        # reduced head
python3 gen/wafer.py --region debug/wh/region --cols 2 --rows 1 --handoff --lanes 1 --head debug/wh/head --out debug/wh/wafer
cs_python tests/test_region_gdn.py --plan debug/wh/wafer/plan.json --passes 2
python -m host.generate --device wafer --plan debug/real/hwafer4h/plan.json --head-order engine --check-head ...
# the closed token loop (§7 item 5; full size: --region debug/real/h16, or the paged-KV region
# gen/mlp.py --W 320 --H 544 --gdn gmgmgmam*4 --centre --attn-NR 136 -> debug/real/kv136):
python3 gen/embed.py --prod --body --out debug/emb/prod
python3 gen/wafer.py --region R --cols 2 --rows 2 --handoff --lanes 3 --head debug/lmhead/prod --embed debug/emb/prod --out debug/real/hwafer4l
python -m host.generate --device wafer --plan debug/real/hwafer4l/plan.json ...    # WaferDevice.generate_closed: launches only
# simulator: 1 region of 16 x 34 gm (or 16 x 136 gmgmgmam with --attn-NR 8 and --embed-y 138), reduced head, 38 x 9 table
python3 gen/wafer.py --region debug/cl/region --cols 1 --rows 1 --handoff --lanes 1 --head debug/cl/head --embed debug/cl/embed --out debug/cl/wafer2
cs_python tests/test_region_gdn.py --plan debug/cl/wafer2/plan.json --passes 5
```

The release's exact build commands are in [developer guide §3 and §7](developer-guide.md#3-generating-the-program).

## 1. Semantics

These are the semantics of the pinned CPU reference (`run.py` of [`models/qwen38-singlewse/reference`](https://github.com/lingzhi227/csl-llm-sdk/tree/main/models/qwen38-singlewse/reference) in csl-llm-sdk):
* `n = Qwen3_5RMSNorm(h)` with `model.language_model.norm`: f32 math, scale 1 + w, one bf16 rounding.
* `logits = F.linear(n, lm_head)` in bf16: 248,320 values, f32 accumulation, one rounding.
* `token = torch.argmax(logits)`: the **first** index of the maximum. Exact bf16 ties do occur.

The engine computes the same with its own operation order (§4), so it is bit-exact with
`ref.lmhead.engine_order`, not with torch. A logit within one bf16 step of the runner-up can round
the other way. The gate is therefore tie-aware ([host.md](host.md#the-engine-gate), §6).

## 2. Geometry: the east strip, K = 90 × M = 213

The 4-region program (`tools/data/wafer4-plan.json`) uses 697 × 1,091 of the 755 × 1,170 program
area. The lm_head is BF16 [248,320 × 5,120] = 2.54 GB. A cell has about 42.5 KB left after its program
and the memcpy runtime ([memory-budget.md](memory-budget.md)), so the head needs at least ~60k whole PEs.

| Option | Cells | Rectangle | Bytes / cell (weights) | Fits | Model, CS-3 |
|---|---|---|---:|---|---:|
| K = 40 × M = 320 (the earlier plan) | 128 × 776 | 129 × 777 = 100,233 | 25,600 | neither strip: 129 columns > the east strip's 58, 777 rows > the south strip's 79. It needs ≥ 2 sub-heads split by vocabulary, an argmax combine, and 100k of the 123k strip PEs (nothing left for MTP) | 17.2k |
| dense K = 64 × M = 320 | 80 × 776 | 81 × 777 = 62,937 | 40,960 | 81 columns > 58 | 20.7k |
| south strip alone | — | 697 × 79 = 55,063 | — | no: 2.39 GB < 2.54 GB | — |
| **K = 90 × M = 213** | **57 × 1,166** | **58 × 1,167 = 67,686** | **38,340** | **east strip (58 × 1,170 = 67,860), one rectangle, 174 PEs spare** | 21.1k (measured 20.7k) |

The chosen shape:
* C = 57 columns. That is the most the strip allows: 58 minus the row-end column.
* K = ⌈5,120 / 57⌉ rounded up to even = 90, so 5,130 inputs. The last column has 80 real values and 10
  zero pads (h = 0, weights 0).
* M = ⌈248,320 / 1,169⌉ = 213, and R = ⌈248,320 / 213⌉ = 1,166 row ends: 248,358 rows. The last row end
  has 175 real rows and 38 zero rows, and ranks only the real ones (`MV`).
* The cell links at 44,304 B (low end) with 4,848 B of stack room. The other programs have 29–42 KB free
  (`tools/sram_classes.py`):

| Program | Variants | PEs | Low end (B) | Stack room (B) |
|---|---:|---:|---:|---:|
| cell.csl | 40 | 66,462 | 44,304 | 4,848 |
| rowend.csl | 24 | 1,166 | 19,792 | 29,360 |
| head.csl | 24 | 57 | 12,640 | 36,512 |
| corner.csl | 1 | 1 | 6,672 | 42,480 |

* The head leaves the whole south strip (55,063 PEs) free, for the MTP layer (14,080 PEs) and for KV. The
  release puts the embedding table there (§7 item 5).
* The dense cells have no spare bytes for the embedding. The embedding needs another home: the regions'
  non-cell spare words, the 12-bit packing, or memcpy-free cells ([memory-budget.md §4](memory-budget.md)).

**Layout** (head coordinates; in the wafer program the origin is (697, y0), y0 ∈ 0..3):

```
x = 0 .. 57, y = 0 .. 1166;   XR = 28 (row-end column),   YH = 583 (head row)
heads     (x != 28, 583)       column c (x = c, or c + 1 east of XR): h[90c .. 90c + 90), 1 + w of model.norm
cells     (x != 28, y != 583)  tile W[213r .. 213r + 213) x [90c .. 90c + 90)  (r = y, or y − 1 south of YH)
row ends  (28, y != 583)       vocabulary rows [213r, 213r + 213)
corner    (28, 583)            norm root, argmax root, token
```

Centre roots, as in a region (gen/mlp.py --centre), halve every line:
* the x multicast reaches 583 rows each way;
* the row reduce has arms of 28 / 29 cells;
* the norm reduce runs over the head row, and the argmax over arms of 583 row ends.

**Input.** The final h (bf16) enters at the 57 heads, 90 values each. In the wafer program it comes
from region 3's heads over the hand-off (§7). The standalone program writes it into the heads' `x`
before each f_run.

**Output.** The token, as a u32 vocabulary id, is rec[0] of the corner (28, 583); in the wafer program
that is (725, 583). The host reads it with a 1-word d2h after the launch. The read waits for the
corner's unblock, which comes once the token is known. The route to the on-wafer token loop is in §7.

## 3. Numerics

**Weights: f16(w · 2^16)** (was 2^8). Over all 1.27G weights of the checkpoint's lm_head:
* the bf16 exponents run from 2^-40 to just under 2^-1 (18 weights lie in [0.25, 0.5)), and none is
  zero;
* f16 is exact for a bf16 value of exponent ≥ −17 after scaling (normal from −14 down, and 3 subnormal
  binades still have room for 8 bits).

| scale | f16 subnormals | weights changed by f16 | largest scaled weight |
|---|---:|---:|---:|
| 2^8 | 18,345 | 2,336 | 128 |
| **2^16** | **85** | **15 (all \|w\| < 2^-33)** | **32,640** |
| 2^17 | 47 | 10 | 65,280 (no headroom) |
| 2^18 | 21 | — | 18 overflow |

The scale is undone exactly at the row end: logits = bf16(acc · 2^-16). Products of f16 operands are
exact in f32, so the scale changes nothing else.

**Input: x = f16(n)**, unscaled. On the 66 positions of the sunny_morning trace, max |n| = 42, and no
nonzero |n| lies below 2^-14. f16 is therefore exact for every value (245 of them are zero).

**Norm.** The region heads' exact RMSNorm (`csl/lib/headnorm.csl`):
1. Per head: squares, then a halving tree of adds with ceil halves for K = 90
   (90 → 45 → 23 → 12 → 6 → 3 → 2 → 1; the zero pads add exactly).
2. The generated norm.reduce tree to the corner. The corner holds no partial.
3. `r = rsqrt(Σ / 5120 + 1e-6)`: f32 division, Newton from 0x5F3759DF, 3 steps.
4. Multicast r back along the head row.
5. `n = bf16((h · r) · w1)` (Veltkamp RNE).

**GEMV and argmax.**
* One `@fmachs` per input column, in order: exact product, f32 sum, denormals flushed.
* The row reduce in the generated order (a chain on both arms: 213 values make the tree slower).
* Row end: · 2^-16, then bf16 RNE.
* Local max and first index by keys (−idx at the maxima). No compare op, no zero-stride destination.
* Two max phases on the row-end column:
  1. the global max M*, multicast back to the row ends;
  2. −(first index) among the row ends whose max is M*.

## 4. Dataflow per position

| step | where | what |
|---|---|---|
| 1 | heads | sum of squares of 90 values → norm.reduce (segment 8) → corner |
| 2 | corner → heads | r (norm.bcast); n = bf16((h·r)·w1); x = f16(n) |
| 3 | heads → cells | lm.x: 45 words up and down the column (583 rows each way) |
| 4 | cells | acc[213] = Σ_j W[:, j]·x[j]: 90 `@fmachs` of 213 rows |
| 5 | cells → row ends | lm.row: 213 f32, chain on both arms (28 / 29 cells) |
| 6 | row ends | logits = bf16(acc·2^-16); local max (8 levels) and first index (keys, 8 levels) |
| 7 | row-end column | lm.col phase 1 (max, two-level tree, segment 31) → M* at the corner → lm.bc → phase 2 (max of −index) |
| 8 | corner | token (u32) in rec[0]; pass end (runctl) |

Colors (13 of 20): lm.x 10, lm.row 11/14, norm.reduce 15/18 + 0/19, norm.bcast 1, lm.col 2/3 + 4/5, lm.bc 6.
The CS-3 run of §5 still had lm.tok (2): it multicast the token to the heads as the test's closed loop.

Queues: head 4 in (norm 2, factor, hand-off) / 3 out, cell 3 / 1, row end 5 / 1, corner 4 / 2.

## 5. Results

### Simulator

| Run | Shape | Inputs | Exact | Tokens | Round trip (head 0) |
|---|---|---|---|---|---:|
| t8 (synthetic) | C 8 × K 16 (D 120, 8 pads), R 6 × M 32 (V 180, MV 20) | synthetic, planted ties (2, 2, 2, 3 tied maxima) | 0 / 720 logits differ; tokens = engine = exact-accumulation reference | 1, 152, 17, 6 | 2,240 |
| r4 (production cell) | **C 57 × K 90, R 4 × M 213 (V 800, MV 161)**: the production cell, head row and row reduce | real final h (sunny steps 15, 18, 32, 35), real model.norm, 800 real lm_head rows (each step's top 32 + random) | 0 / 3,200 logits differ vs the engine order, **and vs the production-geometry host engine head on those rows** | 1814 (3 tied), 733 (2 tied), 59505, 24832 | 14,641 |

The r4 shape runs the production programs:
* the same K, M, cell columns, row-reduce tree and head-row norm;
* only the row-end column is short (4 instead of 1,166).

Its logits are the production logits bit for bit. The local-clock parts (simulator) are:
* norm at a head: 1,545;
* FMA: 9,795 (90 × 108.8);
* local argmax: 2,123;
* row reduce: 717.

### CS-3 (production, standalone)

Run lmhead-prod-hw-001. This ran an earlier closed-loop build of the head: all 8 positions in one launch, and
the token multicast back to the heads started the next position. The per-pass programs of §7 do the same work
per position; only the start (f_run or hand-off) and the end (the token stays at the corner) differ.
* **Program:** the 58 × 1,167 rectangle, compiled on ALCF in 2 min.
* **Weights:** the checkpoint's lm_head as f16 × 2^16 tiles, 2.548 GB as 32-bit pairs. They upload in
  chunks of 32 row ends in 28.9 s (88 MB/s).
* **Inputs:** 8 positions of the sunny_morning emulator trace: decode steps 0, 11, 15, 18, 32, 35, 37
  and 38 (positions 27, 38, 42, 45, 59, 62, 64, 65). These include both engine-order ties and the EOS.
  The 8 positions run in one launch; with the readback the device part takes under 1 s.
* **Reference:** after the system is released, `ref.lmhead.engine_order` runs on the user node (28 s).
  The test also compares against the logits of `host/vocab.Head(order="engine")` that the test inputs
  carry (computed on a CPU host).

**Exact:**
* 0 of 1,986,560 logits differ from the engine order, and 0 from the host engine head.
* Tokens: 760, 11, 1814 (3 tied maxima: 1814 = 18698 = 64190), 733 (2 tied), 59505, 24832, 13, 248046
  (EOS). They equal the engine order's, the host head's and the emulator run's, and all 57 heads
  received the same token.

**Cycles per position:** 20,729 at head 0, from its norm start to the token back. That is the median
of positions 1–7; position 0 took 21,061.
* The timeline below puts heads, cells and row ends on the corner's clock. Each PE is aligned by one
  multicast arrival (the norm factor, x, M*) with the gen.collectives CS3 cost model.
* So the parts marked "aligned" carry that model's error, ~±50 cycles.
* The other parts are differences on one PE's clock.

| part | cycles | measured as | model (CS-3 constants) |
|---|---:|---|---:|
| norm: squares, norm.reduce, r, n, f16 | 1,702 | aligned (1,639 on a head's own clock) | 1,595 |
| x multicast, 45 words over 583 rows | 1,459 | aligned | 1,487 |
| FMA, 90 × 213 per cell | **9,786** | cell clock, slowest cell (108.7 per input) | 9,717 |
| row reduce, 213 f32 over 28 / 29 cells | 847 | aligned | 878 |
| local argmax: logits, max, first index | 2,231 | row-end clock, slowest row end | 2,224 |
| column max reduce (phase 1), 583 row ends per arm | 1,612 | aligned | 1,847 |
| M* multicast + index reduce (phase 2) | 3,021 | corner clock | 3,285 |
| token to the heads | 137 | aligned | 106 |
| **total** | **20,794** (timeline); 20,729 (round trip) | | **21,138** |

* The FMA is 47 % of the position.
* The argmax is 33 %: the local part plus the two column phases, 6.9k cycles.
* The norm and the multicast are 15 %.
* The model is `gen/lmhead.py model`. Its PE terms are fitted in the simulator: the norm from the t8
  and r4 runs, the rest from an earlier simulator fit (c8r16m32). It is within 2 % of the measurement.
* The column phases on CS-3 are ~10 % faster than the model's hop and stage constants predict.

## 6. The engine order on the host and the gate

`host/vocab.Head(order="engine")` computes `ref.lmhead.engine_order` at the production geometry:
* the norm in the head-row order;
* f16 tiles from `gen.weights.lmhead_tiles`, the same packing the device gets;
* the K loop, the generated row-reduce tree and the first-index argmax.

It builds the tiles once (2.55 GB, ~1 min) and then takes ~6 s per position (numpy).
`host/generate.py --head-order engine` uses it, so the emulator and the host pick the device's
token at every near-tie.

Gate on sunny_morning (a component test of the development tree):
* The input is the emulator's final h at the 39 decode steps, forced on the ids of the emulator's
  sunny_morning run.
* The oracle is the CPU reference evaluated on the same ids.

Result: **tie-aware pass**, and the 39 tokens equal the run's. Steps with small margins:
* exact bf16 ties in the engine order at step 15 (1814 = 18698 = 64190; first index 1814) and at step 18
  (733 = 42166). The oracle has single maxima there (1814, 733);
* the oracle's own ties are at steps 11 (11 = 13), 32 (43405 = 59505) and 35 (24832 = 91491). There the
  engine has a single maximum, and it is a member of the oracle's set;
* gaps of 1/8 at steps 16, 23 and 32, and 1/4 at steps 12 and 35.

## 7. In the 4-region program

`gen/wafer.py --region R --cols 2 --rows 2 --handoff --lanes 3 --head debug/lmhead/prod` builds the
program. Full size: `debug/real/hwafer4h`.

1. **Placement.** The head layout's body (`gen/lmhead.emit_parts`: LM_-prefixed declarations, and loops
   over `x, y`) is offset to (697, 0) by `gen/wafer.offset_coordinates`. No region route enters the
   strip. It works with both placements:
   * the snake (as built): the program rectangle grows from 697 × 1,091 to 755 × 1,167, and idle PEs
     fill the free rows below the regions (y = 1,091–1,166);
   * `--floorplan v3` (gen/floorplan.py; regions at y = 20 and 605): 755 × 1,170. The floorplan's
     `free_rects` fills everything outside the regions and the head's rectangle.
2. **h from region 3.** It comes over hand-off lanes built by gen/handoff.py
   ([region-handoff.md](region-handoff.md), "Last region -> vocabulary head"):
   * 8 lanes, each 45 source heads → 8 head columns (the last one 5 → 1);
   * ascending streams, so a column keeps one contiguous run of 45 words (40 in the last column);
   * run-time forward counts in the head's `wt`;
   * travel on rows 5–7 above and 25–28 below region 3's head row, through region 2. The 5-head
     lane uses the nearest free row below the regions:
     * as built: rows 811–813 and 843–846, and row 1,091; 746–1,192 hops;
     * v3: rows 870–872 and 902–905, and row 1,150; 805–1,251 hops.

     gen/wafer.py passes every row no region occupies as a candidate, nearest first.

   The region side is the region heads' normal send role. Region 3's heads send at the end of their
   pass, as regions 0–2 do.
3. **Run control.** Every head PE runs `csl/lib/runctl.csl`: NR = 1, R = 0 (every launch is
   theirs). One f_run per position drives region 0 → 1 → 2 → 3 → head, and the head has no start
   delay and no gap.
   * The head's heads start when their words are in.
   * Cells, row ends and the corner start on their data.
   * Every PE unblocks once per launch, when its part of the pass is done.
4. **Host** (`host/wafer_device.py`). Per position:
   * `step(row, position)` writes the embedding row into region 0's heads (h2d);
   * one f_run launch;
   * a 1-word d2h of the corner's `rec`, which returns once the head's pass is done.

   `upload_head` loads 2.55 GB of tiles, the norm gain and the counts. `host.generate --device wafer`
   uses `step` and skips the host head. `--check-head` also runs `Head(order=...)` on the wafer's last
   h (a 5,120-value d2h per step) and records both tokens.
5. **The closed token loop** (`--embed debug/emb/prod`; full size: `debug/real/hwafer4l`). The host
   writes the prompt once and then only launches; the wafer feeds every token back to its own
   embedding table.
   * **Placement.** The table ([embedding.md §6](embedding.md), 523 × 79) sits at (0, 1,091), below the
     regions. With `--embed` the snake runs by columns (gen/wafer.py `snake(by_cols)`):
     * region 0 at (0, 546), bottom-left, just north of the table;
     * region 1 at (0, 0), region 2 at (349, 0), region 3 at (349, 546), next to the head;
     * hand-offs 0 → 1 north, 1 → 2 east, 2 → 3 south, 3 → head east.

     With the row snake (region 0 top-left), the lanes run north through region 3 and cross its
     2 → 3 travel rows and the head lanes' rows. At column 208 no color was free: V carried a head
     lane's vertical leg, L two travel rows, 9 / 12 / 13 the 2 → 3 rows, and the rest region routes.
     With the column snake, the lanes cross only region 0's south half, where no hand-off runs, and
     the head lanes cross no other region.
   * **Token route** (gen/handoff.py `EmbedSource`, on TOK = color 0): the corner (725, 583) north in
     the head to the gap row y = 545, west along it, south down the gap column x = 348, and into the
     entry (348, 1,091) from the north. That is 961 hops. The head is planned with color 0 reserved
     (`gen/lmhead.plan(reserve=(0,))`), so its own collectives take other colors.
   * **Lanes**: one straight lane per head column, from the lane top (x_j, 1,091) to region 0's head
     (x_j, 818), 273 hops each. Each takes the first of V, L and the rest that is free on its column,
     and `gen/embed.plan(lane_of=...)` sends each slice on its lane's color. At full size all 320
     lanes are on L = 16. The lanes and the token route are planned last, so the region hand-offs and
     the head lanes are the same as without them.
   * **Region 0's heads**: a receive role (`recv`, `start`, no forward). Region 0's pass starts when
     its 8 words are in, so the host writes no h.
   * **Corner** (csl/lmhead/corner.csl, `LOOP`): its `wt` holds [n_prompt, n_pass, turn, 4 EOS ids, a
     ring of 2,048 prompt ids].
     * At the first f_run it sends prompt[0] on TOK (one more output queue, `tkm`).
     * After each argmax it logs [token, TSC] in `lrec` (a ring of 2,048 passes).
     * It then sends the next input: prompt[k + 1] while k + 1 < n_prompt, the token after that. It
       stops once n_pass have gone out, or after a generated token that is one of the EOS ids. The
       wafer therefore stops exactly at EOS: no pass runs past it, and the KV state ends at the EOS
       position.
   * **Host** (`WaferDevice.run_closed` / `generate_closed`, from `host/closed_loop.py`; host.generate uses
     them when the plan has `wafer.embed`):
     * uploads the table (`host/embed_pack.table_blocks`: 79 row rectangles, packed on the host in
       ~100 s);
     * writes the prompt, the EOS ids and the budget n_pass = len(prompt) + max_new − 1 into the
       corner's `wt`;
     * launches f_run **once**. That is every PE's first pass; the later passes start on their data
       (csl/lib/runctl.csl: passes may run ahead of launches, and each launch unblocks the command
       stream once);
     * reads the corner's log every 2 ms until the wafer stops. The tokens and the corner's TSC per
       pass are same-PE times, so their differences are the wafer's cycles per token.

   * **Limits.** A turn is limited only by the KV cache (`run_closed` checks it: 136 × 136 = 18,496
     positions in the paged FP8 region).
     * **Prompt:** the corner reads each prompt id when it sends it, from a ring of PROMPT_MAX = 2,048.
       The host streams a longer prompt: once a quarter of the ring is free, it rewrites the ring with the
       next ids (memcpy writes from a symbol's start; the slots the corner has yet to read keep their
       values) and raises the budget to cover only what it has written. An f_run resumes a send held at
       the budget.
     * **Log:** lrec = [passes of the turn, a ring of 2,048 [token, TSC]]. `run_closed` takes the new
       passes on every read (every ~2 ms; the ring lasts ~4 s of passes) and asserts it never overran.
     * **EOS:** at most 4 ids. `host.generate --ignore-eos` runs the whole budget, for length tests.
   * **Turns** (multi-turn chat on one program load): an f_run that finds a new turn id in `wt` starts
     that turn. made, started and the log restart at 0, and the new prompt's first id goes out. The
     regions' state (GDN, KV positions) carries on, so a turn continues the same conversation; its prompt
     starts with the last turn's last token (the EOS the wafer stopped at was never fed back). A new,
     unrelated conversation needs every region's state reset as well (GDN state, conv windows, KV
     positions): rc2 does it on the chip with the position tag ([session.md §4](session.md#4-a-new-conversation-on-the-loaded-program-rc2));
     rc1 needs a reload.

     The first CS-3 runs (wafer4l, wafer4lkv below) predate the EOS stop. They queued one f_run per pass
     and ran all 91 passes, 25 of them past EOS. The simulator checks the single launch and the stop
     (`tests/test_region_gdn.py --loop-once --loop-eos 98`: 4 of 5 passes, stopped at the EOS, all
     checks 0).

   With `--floorplan v3` the table moves into the strips ([embedding.md §6, §9](embedding.md)). That needs
   the embedding holders and is not part of the release ([future work](future-work.md)).
6. **Memory.** Cells have 4.8 KB of stack room and no spare words, so the embedding cannot share them.
   The strip's 3 spare rows stay free.
7. **MTP verify (P positions per pass; a design, not part of the release, [mtp.md](mtp.md)).** The cells can
   keep P accumulators (213 · 4 B each). FMA, row reduce and argmax are per position; the weights stay.
   Pipelining positions overlaps the argmax phases of one with the FMA of the next.

### Results in the wafer program

The run is `host.generate --device wafer --head-order engine --check-head`, sunny_morning: 27 prefill
positions, then 39 decode steps to EOS. The token comes from the wafer: h2d of the embedding row,
one f_run, a 1-word read. `--check-head` also reads the last region's h (a 5,120-value d2h) and runs
the host engine-order head on it.

Every run's ids equal the emulator's with `--head-order engine`, which are also the workload's expected ids.

| | as built (wafer4h-sunny-hw-002) | `--floorplan v3` (wafer4h-v3-sunny-hw-002) | as built, earlier region programs (wafer4h-sunny-hw-001) |
|---|---|---|---|
| program | 755 × 1,167 (4 × 348 × 545 + head) | 755 × 1,170 (regions at y = 20 / 605) | 755 × 1,167 |
| generated ids = emulator | **39 / 39** | **39 / 39** | 39 / 39 |
| `--check-head` agrees | 39 / 39 | 39 / 39 | 39 / 39 |
| host per position, prefill median (min .. max) | 13.1 ms (5.0 .. 44.0; user node loaded) | **5.3 ms** | 4.8 ms |
| host per position, decode median | 15.7 ms | 7.6 ms | 6.8 ms |
| wafer pass (region 0 f_run → token, cross-PE) | **1,397,838** (1.87 ms) | 1,401,347 | 1,511,013 (2.02 ms) |
| region passes (same PE: start → send) | 343,650 / 341,281 / 341,603 / 343,542 | 343,517 / 342,097 / 343,313 / 344,440 | 372,427 / 370,315 / 370,404 / 370,067 |
| hand-off sync tails 0→1 / 1→2 / 2→3 / 3→head (cross-PE, biased) | 697 / 2,459 / 2,338 / 893 | 698 / 2,647 / 2,364 / 930 | 696 / 2,454 / 2,365 / 932 |
| head lane entry streams (same PE) | 814–853 (45-head lanes), 190 (5-head lane) | 851–866, 190 | 851–876, 190 |
| head pass (first head start → token) | 21,735 | 21,818 | 21,794 |
| weights loaded (4 regions + head) | 949–1,068 s per run; the head's 2.55 GB in 23–32 s | | |

Notes:
* The first two runs have the region's faster block programs (~343k per region pass instead of
  ~370k), which is why the wafer pass drops from 1.51M to 1.40M.
* The head's part is the same in all three: ~21.8k cycles of pass, plus a hand-off whose same-PE
  entry stream is ~850 cycles.
* The 3 → head sync tail (~900) is below the model's ~3.1k ([region-handoff.md](region-handoff.md)). Region 3
  and the head are 350–750 columns apart, so the TSC offsets from the launch skew are large here. The
  same-PE figures and the whole pass are the reliable ones.
* At 1.87 ms per pass the wafer alone gives ~535 tok/s at P = 1. The host round trip (5 ms or more
  per position here) is what the closed token loop removes.

The simulator check of the wafer program (2 x 1 of 16 x 34 gmgm + a reduced head: the token and logits of
every pass against ref.lmhead.engine_order on the chained reference, tests/test_region_gdn.py) passed:
* 2 passes, 0 of the head's logits differ, tokens 155 and 10 on both sides (each pass with one tie);
* a0, in-proj row sums, GDN q16 / scale / S, column sums and the final h: 0 differ;
* simulator cycles: hand-off sync tail 1,183, entry streams 215 / 215 / 215 / 111, head pass 2,737.


### Results of the closed token loop

**Simulator** (on the ALCF user node). The setup:
* 1 region of 16 × 34 gmgm, the reduced head and a 38 × 9 table of synthetic rows;
* `debug/cl/wafer2`, built with `gen/wafer.py --region debug/cl/region --cols 1 --rows 1 --handoff
  --lanes 1 --head debug/cl/head --embed debug/cl/embed`;
* the 16 lanes on 4 colors (1, 4, 9, 17), so the per-slice lane colors are exercised;
* tests/test_region_gdn.py raises the corner's budget by one pass per launch and checks every pass
  against the chained reference, which is fed the embedding rows of the prompt, then its own
  engine-order tokens.

The result:
* 5 passes: the prompt (113, 126, 138), then the fed-back tokens 54 and 98;
* the tokens (88, 112, 54, 98, 143) equal the engine order's, and the corner's log equals them;
* 0 logits differ, and every region check is 0.

**CS-3** (wafer4l-sunny-hw-001, `debug/real/hwafer4l`). The setup:
* full size, real weights, sunny_morning;
* the as-built region of `debug/real/h16`, the column snake, the head, and the table at
  (0, 1,091), with all 320 lanes on L;
* the host does `host.generate --device wafer --plan debug/real/hwafer4l/plan.json`: it uploads, writes
  the prompt and the budget, queues 91 f_run launches, and reads the corner's log.

| | closed loop (wafer4l-sunny-hw-001) | host-mediated, for comparison (wafer4h-sunny-hw-002 / v3) |
|---|---|---|
| generated ids | **39 / 39 = the emulator with the engine-order head** (= the workload's expected ids), EOS reached | 39 / 39 |
| gates vs the CPU reference forced on those ids | **strict tie-aware: pass; gate (near-tie 0.5): pass, no near-ties** | pass |
| passes | 91: 28 prompt positions, then the wafer's own tokens (the budget is len(prompt) + max_new − 1 = 28 + 64 − 1; EOS came at the 39th, so the last 25 passes ran past it) | one per position, host-driven |
| host time | **0.172 s for all 91 passes = 1.89 ms per pass** (launches queued in 0.083 s; the one log read returns after the last pass) | 5.3 ms (v3) – 13.1 ms per position |
| wafer cycles per token (the corner's TSC, pass to pass, same PE) | **median 1,402,594** (1,401,552 .. 1,404,161; prefill 1,402,934, decode 1,402,441) = **1.873 ms, 534 tok/s** at 749 MHz | wafer pass 1,397,838 cross-PE, plus the host round trip |
| region passes 1–3 (same PE) | 343,652 / 340,842 / 341,448 | 343,650 / 341,281 / 341,603 |
| head pass | 21,972 | 21,735 |
| load | 4 regions in ~16 min, the table packed (100 s) and uploaded | 949–1,068 s |

* Per token, the loop costs ~4.8k cycles over the host-mediated wafer pass (1,402.6k against 1,397.8k;
  the latter is cross-PE, so this is approximate): the token route, the lookup and the lanes. The cost
  model gave ~7.3k.
* The host time per pass equals the wafer's time per pass: the host only queues launches and reads one
  log at the end. Per pass that is 1.89 ms on the host against 1.87 ms on the wafer.
* `region_pass[0]` and `wafer_pass` of `pass_cycles` start from region 0's f_run stamp. In the loop
  the queued launches arrive ahead of the passes, so those two figures are not pass times here.

**The full system on CS-3** (wafer4lkv-sunny-hw-001, `debug/real/hwafer4lkv`). This is the first
run of the whole model on the chip with nothing but launches from the host. The setup is the same as
above, but on the production region with the paged FP8 KV cache (`gen/mlp.py --W 320 --H 544 --gdn
gmgmgmam*4 --centre --attn-NR 136`: 136 pages × NR 136 per KV group, E4M3 + E8M0).
* **37 / 37 generated ids equal the FP8-KV emulator's**, and EOS is reached.
* Gates against the FP8-KV CPU reference forced on those ids (`--kv fp8`): **strict tie-aware pass, gate
  (near-tie 0.5) pass, no near-ties**.
* Against the bf16 ids the run differs at generated index 15. That step is the exact bf16 tie
  1814 / 64190 (17.375), where the FP8-KV emulator also leaves the bf16 ids ([kv-pages.md §7.1](kv-pages.md)).
* Host: 0.174 s for the 91 passes = **1.91 ms per pass**.
* Wafer: **median 1,420,882 cycles per token** (1,420,288 .. 1,422,145; prefill 1,421,092, decode
  1,420,845) = 1.897 ms, **527 tok/s**. That is +18.3k cycles over the bf16-cache region above, i.e. 16
  attention layers × ~1.14k, which matches the +1.1k per attention block of [kv-pages.md §7.1](kv-pages.md).
* Region passes 1–3 (same PE): 348,411 / 345,780 / 346,094. The head pass is 21,991.
* Load: 4 regions, the head and the table in 1,184 s.

**Memcpy-free cells + EOS stop** (wafer4lkvmcf-sunny-hw-001, `debug/real/hwafer4lkvmcf`). The same full
system with `gen/mlp.py --mcfree` regions: the cells load through the heads on color 10, compiled with
`--params=MEMCPYH2D_DATA_1_ID:10`. It ran the EOS stop and the one-launch protocol (item 5).
* **37 / 37 ids equal the FP8-KV emulator's**, and both gates pass against the FP8-KV reference with no
  near-ties ([`evidence/gates/result-oracle-chunk-wafer4lkvmcf-sunny.json`](../evidence/gates/result-oracle-chunk-wafer4lkvmcf-sunny.json)).
* **64 passes = 28 + 37 − 1**: the wafer stopped at the EOS by itself. The host made 1 launch (0.5 ms)
  and 37 log reads, 0.123 s in all, so **1.93 ms per pass**.
* Wafer: **median 1,414,156 cycles per token** (1,413,478 .. 1,415,434) = 1.888 ms, **530 tok/s**. That is
  6.7k below the memcpy cells. Region passes 1–3: 345,525 / 345,211 / 345,110.
* Load: 1,306 s. Each region's cells take 6.45 GB through its heads in ~27 s (~235 MB/s), and each
  region's uploads 33 s in all. The table takes 80 s.

**rc1, the first stable version** (hwafer4l-rc1-sunny-hw-001 and
[hwafer4l-rc1-long-hw-001](../evidence/hwafer4l-rc1-long-hw-001); `debug/real/hwafer4l-rc1`). It is the
memcpy-free FP8-KV system above with counter fixes (headnorm's pending count, runctl's i32 credit, the table's
u32 pass) and the run-time rings (wt [3], [4]), at the build's maxima: a 2,048-id prompt ring (longer prompts
are streamed), a 2,048-pass log ring, 4 EOS ids, 18,496 KV positions. Link check
(`tools/mini_link.py --min-stack 512`): 3,822 classes, least room 528 B (cache_kv, table). One compile
(2 h 28 min); every other run reuses its artifact.
* **sunny_morning**: all 64 passes and the 37 generated ids equal wafer4lkvmcf-sunny-hw-001's, so both gates
  against the FP8-KV reference pass as there (the teacher-forced gate depends only on the run's sequence).
  **Median 1,415,042 cycles per token** (prefill 1,415,235, decode 1,414,978) = **530 tok/s**: +886 cycles
  (+0.06 %) for the table's calls and the corner's ring words. Load 2,210 s.
* **Long context** (`host/workloads/long_mlp_py.json`, `--ignore-eos`): **18,400 positions in one program load
  and one f_run**: 15,982 prompt ids streamed through the 2,048-id ring (28 refills), then 2,418 fed-back
  tokens (2,419 generated). The model's EOS came at generated token 1,980; the wafer ran on to the budget.
  Earlier builds stopped at pass 2,047 (headnorm's u16 counters).
  * Wafer time 49.1 s (host 49.0 s): the prompt at **390 positions/s** (41.0 s), decode at **299 tok/s** (8.09 s).
  * Cycles per token against position follow the region model to within −0.2 .. +0.6 % in every
    1,024-position band. The model is the s = 1 pass (1,415,003) + 4 regions × 4 attention blocks × 541 × (s − 1),
    s = ⌈(t + 1) / 136⌉ ([kv-pages.md §7](kv-pages.md)):

| positions | median cycles | model | measured / model | tok/s at 749 MHz |
|---|---:|---:|---:|---:|
| 1 .. 1,024 | 1,441,884 | 1,440,971 | 1.001 | 519 |
| 4,097 .. 5,120 | 1,711,199 | 1,700,651 | 1.006 | 438 |
| 9,217 .. 10,240 | 2,033,882 | 2,029,579 | 1.002 | 368 |
| 15,361 .. 16,384 | 2,424,949 | 2,419,099 | 1.002 | 309 |
| 17,409 .. 18,399 | 2,555,906 | 2,548,939 | 1.003 | 293 |

  The full table, every 1,024 positions, is in [results §1](results.md#1-speed-against-context).
  * The last pass's regions 1–3: 638,752 / 637,967 / 638,334 cycles, against 640,830 for one region at
    t = 18,433 measured on its own.
  * Gate (`tests/long_oracle.py --kv fp8 --chunk 512 --threads 24`, teacher-forced on the run's 18,400 ids;
    [`evidence/gates/result-oracle-rc1-long.json`](../evidence/gates/result-oracle-rc1-long.json)): of the
    2,419 generated positions the wafer's token is the reference's top at 2,396. **Strict tie-aware: 19
    positions off the ties** (first at generated index 98). **Gate (near-tie 0.5): 4 fail** (first at index
    228).
    * Before the model's EOS (index 0 .. 1,979): 17 off the ties, all within 0.5 logits of the reference's top.
      15 are the runner-up (gate pass). 2 fail only the runner-up clause: index 228 (the top two tie at 19.375,
      the wafer's is the 3rd at 19.25) and index 1,407 (the 3rd, 0.5 below the top).
    * After the model's EOS (positions 17,961 .. 18,399, a loop of chat-control tokens): 2 whole-logit gaps,
      both right after an `<|im_start|>` input: position 17,964 (the wafer's `<|im_end|>` is the runner-up, 3.375
      below) and 17,976 (the runner-up, 1.0 below).
  * **Reference self-consistency**
    ([`evidence/gates/result-oracle-rc1-long-c256.json`](../evidence/gates/result-oracle-rc1-long-c256.json):
    the same reference with chunk 256 and 24 threads, and positions 17,955 .. 17,980 one at a time on a fork
    of the chunked prefix's cache, `--seq-window`). The reference's absolute logits depend on its blocking,
    its margins hardly: chunk 512 vs 256 over the 2,419 generated positions, top-1 logit |delta| median 0.125,
    p99 3.125, max 6.75 (post-EOS); the margin (the reference's top minus the wafer token's logit) |delta|
    median 0, p99 0.125, max 0.625; the reference's own top-1 changes at 26 positions. With chunk 256: 2,389
    the reference's top, strict 23 off the ties, gate 4 (17,168, 17,249, 17,964, 17,976). The recorded verdict
    stays the chunk-512 one above.
    * The pre-EOS gate failures move with the blocking: near-ties of the reference. Top-3 under chunk 256 and
      the wafer's token:

| position (generated index) | chunk 512 (top-2; the wafer's) | chunk 256 top-3 | the wafer's |
|---|---|---|---|
| 16,209 (228) | 6673 19.375, 34780 19.375; 91613 at 19.25 (3rd): **fail** | 91613 19.375, 6673 19.25, 34780 19.125 | 91613 (the top) |
| 17,388 (1,407) | 1793 23.625, 21494 23.25; 9107 at 23.125 (3rd): **fail** | 21494 23.5, 9107 23.375, 1793 23.25 | 9107 (runner-up, -0.125) |
| 17,168 (1,187) | 56231 21.75, 8242 21.25; 3749 at 21.25: pass | 56231 21.875, 3749 21.25, 8242 21.25 | 3749 (-0.625): **fail** |
| 17,249 (1,268) | pass | 55917 23.375, 72122 23.375, 9402 23.125 | 9402 (3rd, -0.25): **fail** |

  * **Position 17,964** (generated index 1,983, post-EOS, the input `<|im_start|>` after `<|endoftext|>`):
    the wafer's `<|im_end|>` is the reference's runner-up, 3.375 below the top with chunk 512, 2.75 with
    chunk 256, 3.25 one position at a time. Robust across the three, so not the reference's rounding; its
    cause is not determined. It is the open item of
    [numerics and quality §5](numerics-and-quality.md#5-the-open-item-position-17964).
  * 17,976 is the reference's: one position at a time its top is the wafer's token (`<|im_start|>` by 0.5).
    In the sequential window only 17,964 (3.25) and 17,966 (0.25, runner-up) are off the ties.
  * These differences, 17,964 included, are accepted as normal numeric variation for this release; the
    recorded verdict (strict 19, gate 4) stays as measured.
  * The reference's h depends on its chunk and its thread count (repeats at one setting are bit-identical), so
    a gate is reproducible at its own setting only; the rc1 gates above are 512 / 24 and 256 / 24, every rc2
    gate 256 / 14 (the release setting).
* **Session API on CS-3** (session-rc1-hw-001, `tests/session_hw.py`, `host/session.WaferSession` on the rc1
  artifact): 5 chat turns of one conversation on one load (`host/workloads/chat_turns.json`, 259 positions), a
  960 s idle hold after turn 2 (heartbeats), stop_turn in turn 4 (asked at 32 tokens, stopped at 35), then
  new_conversation (on rc1 a reload, 859 s) and turns 1-3 again: **bit-equal**; turn 1 equals the fresh-load
  sunny run. 526-530 tok/s per turn, prefill 38-51 ms for 21-28 ids, 0.08-0.17 s of host time per turn.
  Gate ([`evidence/gates/result-oracle-session-rc1.json`](../evidence/gates/result-oracle-session-rc1.json),
  512 / 24, the conversation's 143 generated tokens): 141 / 143 the reference's top; strict 1 off the ties
  (position 89, the runner-up 0.25 below), **gate pass**.
* **Gate speed and setting** (on a 14-core x86 host). The release gate's setting is the tool's default,
  **chunk 256, 14 threads**: 79-94 s per 512 positions at position 0, against 123-147 s with chunks of 512 (14
  to 24 threads); more threads than cores do not help. Chunk and threads both change the reference's rounding,
  so a gate is reproducible only at its pair, which each result records. On the rc1 long run at 256 / 14:
  strict 22 off the ties (first at index 109), gate 5 failing (positions 17,265, 17,388, 17,548, 17,964,
  17,976), agree 2,393 / 2,419: slightly different from the 512 / 24 numbers above, the same picture.
  **Prefix cache** (`--prefix-cache`): the prompt's whole chunks (here positions 0 .. 15,871) are built before
  the run (`--prompt`, from the workload alone: 45 min) and the gate after the run takes only the 10 chunks
  with generated positions: **947 s** (16 min, 64 s of it the model load) against ~3,600 s for the full gate at
  256 / 14 (the same chunks: build + gate - one load) and 5,534 s for the rc1 gate at 512 / 24: **3.8x** from
  the prefix, **5.8x** with the setting. Bit for bit the full run's (sunny_morning with a 16-position prefix, a
  2K slice with a 1,536-position one: every step, h, logit and verdict; `--prefix-check` asserts the loaded
  cache equals a recomputed one). The cache file: ~156 MB of GDN states + ~66 KB per position (1.2 GB here).

**The release, rc2** (`debug/real/hwafer4l-rc2`, compile key `449cf37f82b5187dc957e102bbd439e2`, built by
[hwafer4l-rc2-sunny-hw-001](../evidence/hwafer4l-rc2-sunny-hw-001) in 2 h 20 min). rc1's program with the
position tag without drafts (`gen/mlp.py --pos-tag`: attention and the KV pool take each pass's position from
the tag) and the GDN band's layer-0 state taken from its stores at a pass's first step, so a new conversation
needs no reload ([session.md §4](session.md#4-a-new-conversation-on-the-loaded-program-rc2)). Link check:
3,078 classes, least room 528 B.
* **sunny_morning** ([hwafer4l-rc2-sunny-hw-001](../evidence/hwafer4l-rc2-sunny-hw-001)): all 64 passes and
  37 ids equal rc1's bit for bit (both FP8-KV gates carry over); median **1,414,886 cycles per token** (rc1:
  1,415,042), 530 tok/s; load 918 s.
* **Session** ([session-rc2-hw-001](../evidence/session-rc2-hw-001), [-002](../evidence/session-rc2-hw-002),
  `tests/session_hw.py` on the rc2 artifact): 5 chat turns on one load, a 960 s idle hold, stop_turn;
  **new_conversation() on chip in 1.23-1.32 s** (rc1: a reload, 859 s) and turns 1-3 again bit-equal; then a
  16K conversation (long_mlp_py, 15,982 ids at 389 positions/s): up to the model's EOS its 1,980 tokens equal
  rc1's fresh-load long run bit for bit (after two on-chip resets); run past EOS (`--long-ignore-eos`) it
  fills the cache to **18,496 positions** (2,515 tokens, 298 tok/s mean, 290 at the end, finish "context"),
  the next turn raises ContextFull, and a new conversation runs turn 1 again (bit-equal).
* **Cost of the tag** (decode cycles per token at the same positions as rc1's long run): +6.0k .. +7.5k at
  16K-18K (+0.27 %); none at short context.
* **Gates** (256 / 14): the 5-turn conversation
  ([`evidence/gates/result-oracle-session-rc2.json`](../evidence/gates/result-oracle-session-rc2.json),
  142 generated tokens): 138 the reference's top, strict 3 near-ties, **gate pass**. The long conversation
  ([`evidence/gates/result-oracle-long-rc2.json`](../evidence/gates/result-oracle-long-rc2.json), with the long
  prompt's prefix cache, 729 s): 1,956 / 1,980, strict 20, gate 3 (17,265, 17,388, 17,548: the wafer's token
  the 3rd of a near-tie, 0.125 / 1.0 / 0.25 below the top), the same tokens and positions as rc1's long run at
  this setting. These are accepted as normal numeric variation
  ([numerics and quality §4](numerics-and-quality.md#4-results)).

Speed levers, ranked. The head is 20.7k cycles, ~1.6 % of a 1.3M-cycle pass at P = 1:
* the FMA (90 × 213 per cell) is set by the strip's 66k cells;
* local argmax: split the 213 rows over the row-end helper column, or combine the two key trees;
* argmax phases: one phase with packed keys saves the M* multicast and the second reduce (−~3k). Each key
  is a positive f32 whose bits are [order-preserving bf16 logit | 2047 − row end | 3 bits of the local
  index]; three such words carry the whole index, and an elementwise max picks the same row end in
  each word.
