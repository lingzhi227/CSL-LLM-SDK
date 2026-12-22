# The pool of a sparse-attention layer: index, selection, attention, storage

Part of [design.md](design.md). Every number is marked: **measured** on the real model, **simulated** (bit for bit against the twin `ref/qsa_engine.py`), **CS-3**, **linked**, or **model** (`gen/qsa_cost.py`: collectives as fitted on the CS-3, kernels
from one-PE simulations). N = 128 is the region's width; the generators are written in N and the tests use N = 32.

Built: the pool of section 4, FP8 storage, 129 pages x 36 rows with its band rows, also mirrored north-south, with links given from outside and written for all pools of the wafer at once
(`pools_body`). On the CS-3 the pool is exact at five lengths up to 107,300 (qsa-hw-003); the wrong words of qsa-hw-001 came from the test (section 5). The production build has **212 slots = 109,392 positions** and ran exact in the
simulator at N = 32. The twin with FP8 against the exact model on four real layers: section 2. What ran exact, and on what: [results](results.md) section 5.

## 1. What the layer does

At position t: scores of all complete blocks of 4 positions (index: 4 query heads x 128 dims against one key per block; score = sum over the heads of relu), the best 512 blocks and the incomplete last one (up to 3 positions) are attended
by 16 heads (8 per KV head) over 256 dims, everything else is not seen. Up to 2,051 positions everything is.

| | multiply-adds per token | grows with the context |
|---|---:|---|
| index scores | 128 per position (16.8 M at 128 K) | yes |
| attention | at most 16.8 M | no |

## 2. Measured on the real model (layers 3, 7, 11, 15; 16 K tokens of documentation and code; inputs from the exact reference)

Errors are relative errors of the attention output (16 heads x 256, before its gate) at positions from 2,100 to 16,382.

### Storage formats

| K, V, index keys | layer 3 | layer 7 | layer 11 | layer 15 |
|---|---:|---:|---:|---:|
| **yardstick**: q, k, v and index vectors in BF16, as the official arithmetic | 1.5e-3 | 1.2e-3 | 9.0e-4 | 9.2e-4 |
| f16, the whole twin (f16 sums, polynomial, one interpolated histogram), 4 positions only | 8.7e-4 | | | |
| E4M3: K alone | 1.2e-2 | 9.9e-3 | 7.8e-3 | 9.0e-3 |
| E4M3: V alone | 1.2e-2 | 1.3e-2 | 9.6e-3 | 8.5e-3 |
| E4M3: index keys alone (about 10 of 512 blocks chosen differently) | 3.2e-3 | 2.0e-3 | 7.8e-4 | 9.3e-4 |
| **E4M3: all three** (median; 95 % of the positions below 2.5e-2, 2.3e-2, 1.6e-2, 1.9e-2) | **1.8e-2** | **1.7e-2** | **1.3e-2** | **1.3e-2** |
| **the whole twin with FP8** (`tests/check_qsa.py`: band, pool, one histogram; 60 positions 2,052 .. 16,383): median / 95 % / worst | 1.6e-2 / 2.3e-2 / **1.2e-1** | 1.4e-2 / 2.0e-2 / 2.2e-2 | 1.0e-2 / 1.5e-2 / 1.8e-2 | 1.2e-2 / 1.9e-2 / 2.3e-2 |

FP8 storage costs about 12 times the official arithmetic's own rounding. The way the power of two is shared makes no difference: per 32 consecutive dims of a position (the codec in `ref/formats.py`) and per 8 dims x 4 positions (what a
slice can do) agree to two digits. This is the effect on one layer's output from exact inputs; the effect on the model's answers is the study with `k=e4m3`.

The twin's one large error (layer 3, position 14,682) is a choice of blocks, not its arithmetic: the exact model with the twin's 515 blocks has the same error, 1.2e-1; with its own best 515 blocks, 1.8e-3. The twin took block 2,005, which
holds 6.5 % of the attention there and is 528th by the exact index score; with the index keys in E4M3 and exact arithmetic otherwise it is 519th, on the twin's threshold. K and V in E4M3 alone give 1.3e-2 at this position. So the
E4M3 index keys move blocks across the boundary (11 of 512 at this position), which is harmless while those blocks carry little attention; in 1 of the 240 positions of the four layers one of them carries 6.5 %. `check_qsa.py --detail
POSITIONS` prints this analysis.

**The index keys stay in E4M3.** The outlier is a choice at the threshold, the same kind of event a BF16 engine has against f32, not a fault of the arithmetic; FP8 is the floor for the caches of this engine,
and index keys in f16 would take 742 of the production build's 944 free bytes. The measurement above (median 1.0e-2 .. 1.6e-2, 95 % below 2.3e-2, one position of 240 at 1.2e-1 for this reason) is the yardstick for reading the gate's
long-text runs.

### Selection

| Question | Answer |
|---|---|
| Is the cut at 512 clear-cut? | No: about 60 blocks within 1 % of the threshold, 53 to 60 % of all blocks of a 16 K context above 0.8 times the threshold |
| Does the threshold carry over from the last token? | No: factor 0.83 .. 1.20 in 80 % of the steps, 0.67 .. 1.41 in 98 % |
| Fewer than 512 blocks with a positive score? | Never seen; the tie rule "older wins at 0" does not matter here. (If it happens, all blocks with a positive score are attended) |
| Every page keeps its own best 4 blocks (no global step) | error 1.2e-2 |
| **One histogram of 64 bins over 0 .. 1.3 x the largest threshold seen, interpolated inside the boundary bin** | error 9.0e-4, 5.9e-4, 2.5e-4, 2.4e-4 in the median of layers 3, 7, 11, 15 (95 %: 3.9e-3, 2.7e-3, 1.5e-3, 1.0e-3); 2 blocks off in the median, at most 13 |
| ... with a second histogram inside the boundary bin | 0 in the median, at most 3 blocks off |

So one global round trip is the default; a second one is a run-time choice (a limit on the blocks in the boundary bin).

**Production values** (`host/pool.production_constants(layer)`). Width and limit decide which blocks near the threshold are chosen, not the arithmetic: with one histogram 2 .. 3 blocks differ from
the exact top 512 in the median (an output error of 2e-4 .. 1e-3, a tenth of FP8's), with a second one 0 .. 1. Scores above the range all count in the top bin, and if the threshold itself lies there far more than
512 blocks are chosen (and the lists cut them): the range must cover the largest threshold at the longest context. Thresholds grow with the context, fast from 2 K to 6 K positions, slowly after (layers 3, 7, 11,
15, median of positions 12,500 .. 16,383: 61, 71, 74, 95), so the range is **2 x the largest threshold seen on the 16 K calibration text**, i.e. width = that / 32; limit 1e9 (one histogram, as in every CS-3
run). Largest thresholds seen (exact model, the 16 K calibration text):

| layer | 3 | 7 | 11 | 15 | 19 | 23 | 27 | 31 | 35 | 39 | M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| largest threshold | 78.9 | 97.4 | 102.5 | 128.0 | 111.5 | 103.3 | 93.5 | 105.5 | 102.2 | 126.6 | 118.5 |
| median, positions 12,500 .. 16,383 (calib.py) | 60 | 64 | 74 | 91 | 83 | 88 | 80 | 75 | 82 | 96 | 92 |
| width of a bin | 2.47 | 3.04 | 3.20 | 4.00 | 3.48 | 3.23 | 2.92 | 3.30 | 3.19 | 3.96 | 3.70 |

Beyond 16 K the thresholds were not measured; the margin of 2 is for their growth (the medians grew by 2 to 33 % from positions 4,500 .. 6,500 to 12,500 .. 16,383).

**A reference that chooses like the pool** (`ref/model.Model(select=...)`, `ref/qsa_engine.pool_choice`: the pool's threshold on the reference's own scores, at most 40 blocks per page; `tests/gate_long.py` uses it).
`tests/check_qsa.py` (layers 3, 7, 11, 15, 60 positions each): `pool_threshold` on the twin's scores gives the twin's threshold bit for bit in all 240 positions; but the reference's scores (f32, index keys in E4M3
per 32 consecutive values) choose the same blocks as the twin in 1 position of 60 per layer: 22 .. 32 blocks differ in the median, 43 .. 63 at most, as many as between the exact top 512 and the twin. The difference is
the scores' arithmetic (the pool: keys per 16 dims, the mean of a block's 4 positions in f16, sums in f16 per slice), about 0.3 .. 0.5 near the threshold, where the boundary bin holds about 110 blocks. A reference that
chooses the pool's blocks exactly would have to run the pool's index path bit for bit (about 1.7 M f16 multiply-adds per position and layer): not practical for long prompts. So a long-context step of the gate can fail
because of a block near the threshold with real attention (as layer 3, position 14,682 above).

### Load of the pages (block b on page b mod W)

| pages W | mean | fullest page: median / 95 % / worst (4 layers) |
|---:|---:|---|
| 48 | 10.7 | 15-16 / 18-19 / 22 |
| 64 | 8 | 12-13 / 14-15 / 18 |
| 79 | 6.5 | 11-12 / 12-15 / 15 |
| **129** | 4 | **8 / 9-11 / 12** |

Attention scores: at most 22.3 nats, a head's largest at least 5.7: no common maximum over the pages is needed. Largest raw sums: |q| 18.5, |k| 17.8, |v| 86.6, |iq| 15, |ik| 25; V is stored divided by 32 (a power of two, taken out at the
end), so that f16 sums of 16 weights times values stay below 65,504 up to |v| = 360.

## 3. Shape and capacity with FP8 storage

A page is a column of the pool; pages hold the blocks in turn, block b on page b mod W in slot b div W, so a run of recent positions is spread evenly. A KV head's 256 dims are cut into slices of D dims, one slice = one PE per page.
Bytes of a slot (4 positions) in a slice: K 4 D + V 4 D, a power of two per 32 values, index keys 16 dims of every 4th (D = 16) or 8th (D = 8) block. Per position and layer 1,090 bytes over all slices.

| shape | PEs per layer | slots per page | positions | cycles of a step at 16 K / 107 K |
|---|---:|---:|---:|---:|
| f16, D = 8, 66 rows x 129 pages + 2 band rows (built first, replaced) | 8,772 | 216 (linked at N = 32) | 111,000 | 12,100 / 13,800 (model) |
| **FP8, D = 16, 34 rows x 129 pages + 2 band rows = 129 x 36 (built)** | **4,644** | **212 (CS-3, test build; production build linked)** | **109,392** | **19,500 / 21,600 (CS-3, 208 slots)** |
| FP8, D = 8, 66 rows x 64 pages + 2 band rows of 129 (not built) | 4,482 | 459 (model, probably 7 % too high) | 117,500 | 15,400 / 17,300 (model, probably too low) |

**What fills the 48 KB of the fullest slice** (linked, N = 128, 208 slots, test build with times): slots 28.4 KB, program 13.1 KB (3.2 of it SDK), buffers 5.3 KB, task table and constants 1.8 KB; it ends at 48,512 of 49,152 bytes. The
production build (`gen/qsa.py --production`: no times, no fill, no host access but `ctl` and `lim`) with **212 slots = 109,392 positions** ends at 48,208 (**linked**, N = 128): **944 bytes are left** for the stack, whose deepest use
in a slice is at most 96 bytes (**CS-3**, below). So 212 is the production number; the test build with 212 slots ran exact on the CS-3 up to position 109,367 (qsa-hw-004). (At N = 32 the slices need 400 bytes more, because the ranking is split among fewer slices.)
With the host access of the tests (`--loop`) 212 slots leave 512 bytes; 216 did not link for every slice then. One KB = 7.5 slots = 3,900 positions. The second, shorter index scan (up to 16 slots per group, 33 K positions) costs 550 bytes and saves 1,200 cycles there; it stays.

**Stack**: 44 bytes at the deepest in a slice, 30 in a softmax PE, 60 in a band PE (**simulated**, N = 32, all 396 PEs, after storing, scan, selection with two histograms, up to 4 chunks, encoding, going back: the simulator fills the memory
with a pattern, the stack grows down from the top of the 48 KB). `tests/test_qsa.py --stack` paints 160 bytes below the top 96 bytes of the slices through the host and reads them back after each length: in the simulator and on
the **CS-3** at production size (qsa-hw-003 with 208 slots, qsa-hw-004 with 212, after each length) all of it was intact, so the stack went at most 96 bytes deep.

PEs that store nothing: the two softmax rows (6 %) and the two band rows (6 %).

**Rectangle**: 129 wide x 36 high per layer, directly under or over its region, with the link straight down the region's columns. So a strip of five is 645 x 36. It bends in one direction only: fewer pages (columns) with the capacity
falling in proportion; also more, if a region's neighbour leaves columns free. The height is fixed by 256 / D slices per KV head: 36 rows (D = 16), or 68 rows with half as many pages (D = 8; 64 columns under a region of 129 need a
transition zone for the trunks and share the strip with another layer's pool). Six rows of 645 columns do not work: a page's scores are sums over all 32 slices, and the queues of a PE allow one such line. Turned by 90 degrees the
pool is the same (36 wide x 129 high beside the region), the link then runs along rows.

**Not built, judged**: chunks of 5 or 8 blocks: no gain on average, because the fullest page has 8 blocks in the median = 2 chunks of 4. One power of two per 64 values (16 dims x 4 positions) instead of 32: the same errors in all four
layers (**measured**: 1.7e-2, 1.7e-2, 1.3e-2, 1.3e-2 for K and V), 2 bytes per slot and about 170 cycles per chunk less (estimated); it changes the codec of the caches (`ref/formats.py`), so the engine and its reference would change together.

## 4. The shape in detail

```
 row 0        band A ("down"): weights (1 + w), rotation, gathering, trunks, sums of squares; in the middle column the norm PE
 row 1        band B ("up"): returns from the pool divided by the weights' sum
 rows 2..17   KV head 0: 16 slices of 16 dims, h = 0 (outside) .. 15                    \
 row 18       softmax PE 0 (S0)                                                          > one column = one page
 row 19       softmax PE 1 (S1)                                                          /
 rows 20..35  KV head 1: h = 15 (next to S1) .. 0 (outside)
```

* **Slice**: 16 dims of K and V of one KV head for all slots of the page, 16 dims of the index keys of a quarter of them. An *index group* is 8 neighbouring slices: together the 128 dims of the keys of the slots u with u mod 4 = the group's
  number (2 groups per KV head's half).
* **All slices are alike.** In the first version the innermost slice of a group (its *root*) added up the sums, ranked, counted and chose for all slots of the group; that cost the root 3.6 KB more than its neighbours, and the fullest PE sets
  the number of slots of all. Now every slice ranks 7 of the group's 52 slots: partial sums run through the group in both directions, and what arrives first is the PE's own part (8 stages + 196
  words). Ranking then takes about 350 cycles at any context instead of 1,600 at 128 K.
* **Histogram** along the half's slices to the softmax PE, over the two halves, over the pages to the middle column; threshold back by multicast along the rows and down the columns. **Chosen slots** travel as a bitmap (8 words) that every
  slice adds its 8 bits to; S0 and S1 exchange and unpack it, so both halves attend the blocks in the same order, oldest first.
* **FP8**: E4M3 bytes, two per word, dims d and d + 8 of a position in one word; decoded per chunk into f16 by shifts and one mask (an E4M3 number is an f16 with its exponent field 8 too small), then times the block's power of two.
  32 values (8 dims x 4 positions) share a power of two, K and V have two each. The block of position t is attended in f16 (`raw`), in the step of its 4th position too; it is written to its slot in FP8 (4 parts) **at the beginning of
  the next step**, before the first scores, and after a wrong draft (at most 12 positions back) it is written again. So what a step gives depends on t and the tokens alone, not on what was drafted before.
* Slice (KV head g, h): group within the half h div 8, index dims 16 (h mod 8) .. + 15, KV slice s = 2 (h mod 8) + h div 8, the dims of columns 8 s .. 8 s + 7: the rows that need the same index dims get their trunks from one block of 16 columns.

## 5. Interface to the region

**From every mid PE (link down), 52 words**: [tag t | iq 4 x 2 | ik 2 | q 16 x 2 | k 2 x 2 | v 2 x 2 | spare 1], f32 sums of the A phase, in this order (the index first: it is needed first). The 32 gate sums stay at the mid PE. So a column makes
**82 sums + a spare one = 84** instead of the 78 sketched: iq and ik are two dims per column on the even columns and zero on the odd ones, because a rotated pair must sit in one column.

| Dims of column j (0 .. 127), two per head | | |
|---|---|---|
| q, k, v (256 dims of a head) | j < 32: the rotated pair (j, j + 32) | j >= 32: 64 + 2 (j - 32) and the next one |
| iq, ik (128 dims) | j = 16 i + 2 m, i < 4 (m = 0 .. 7): the rotated pair (8 i + m, 8 i + m + 32) | i >= 4: 64 + 16 (i - 4) + 2 m and the next one; odd j: none |

q: [head 16][dim 2], heads 0 .. 7 belong to KV head 0. k, v: [KV head 2][dim 2]. iq: [index head 4][dim 2]; ik: [dim 2].

**Back (link up), 16 words**: 32 f16 = [head 16][dim 2], **2^-5 times the attention output** before the output gate (`gen/qsa.py` UP_SCALE). The region multiplies them with 2^11 sigmoid(gate) in f16 and must not overflow. Room: the largest
attention output of all ten sparse layers on six texts with control tokens (texts2.json, up to 128 tokens each, exact model) is 86, in layer 11 (layer 3: 3.7, layer 15: 40, layer 39: 10), so at most 2.7 on the link. On the same texts |v| is at
most 86, which bounds the f16 sums of weights times V by 15,500.

**The tag** is the position t (u32). Every PE derives its part from it; no PE keeps a running count, so going back after a wrong draft is nothing but a smaller t in the next step: slots, the parts of the current block, the raw index sums and the
angles are written again. (The raw sums are a ring of 16 positions: at most 12 positions may be taken back.)

**Start and new conversation**: `f_init(0)` at the start, `f_init(1)` for a new conversation; `f_run()` only lets the PEs go (a step starts with the link's words). Nothing in the pool needs clearing for a conversation that starts
at position 0: slots, rings and lists count only as far as t says (**simulated**: the production build, fresh from the loader, exact from position 0 against a twin whose slots are full of other numbers). In the last chunk
the slices do compute scores for positions that do not exist, from whatever lies in the slots; the softmax PE *sets* those to -1e9. Until 22 December the outermost slice *added* -1e9, which is the same for finite
numbers only: after a conversation that had run into NaN, leftovers gave infinite scores, and later conversations got wrong tokens now and then (soak-hw-002; `tests/test_qsa.py --spoil`). The one thing that
outlives a step is the pending write of a complete block. Over a plain new conversation it is harmless; if the *contents* of the pages are replaced (another conversation's cache from the host), the write would put a stale block
into them, so every `f_init` drops it. Shown both ways: the provoked case (**simulated**, N = 32: 1 + 7 steps from 132, a new conversation of 8 steps, other contents, 1 + 7 steps from 1,048, a new conversation) is exact with the
drop and wrong in all 512 words from 1,048 on without it; on the **CS-3** qsa-hw-001 (before the drop) was wrong at 2,044 and inside the burst at 16,380, each after a burst that ended with a complete block, and qsa-hw-003 (with it)
is exact there. Tests only (`HOST`): `f_init(2)` the top of the memory for the host, `3` contents from the seed, `4` and `5` are 3 and 1 without the drop (negative tests). The tests set the number of steps of the next `f_run()` in
the testers' host symbol `vin[6]`.

**Colours**: 16 in the pool's rows, all reused in the band rows. On the wafer the pool's own link pair is given (`links`, two of the 4 `passing` colours); then the exchange between the two softmax rows runs on the two outward colours
(nothing goes outward in those rows), so the pool takes 14 colours of its own. Without `links` (tests of one pool) the exchange colours serve as the links. The `passing` colours other than the own pair are free in every PE
(asserted in `_verify`) and carry the links of farther pools, routers only. Every queue is bound once. `flip`: the pool mirrored north-south, its region below it.

**All pools in one text**: `pools_body([(plan, (x0, y0), flip, through), ..])` writes each program statement once for all pools that have it on a PE: a loop over arrays of the pools' corners, rows counted upwards in a mirrored
pool (`(if (PF) PY - y else PY + y)` where both orientations share a statement). Plans of one shape may differ in their link pair; the band rows then have one statement per pair. Routes are written once per link pair,
orientation and set of passing links. Checked by expanding the text: one or two pools give exactly the statements of `body()` for each; the test layouts are written this way, so every pool test runs it.

**The host side** (`host/pool.py`, for the wafer's loader): `Pools(dev, places, consts)` with places [(plan, (x0, y0), flip)] as for `pools_body` and one `constants(...)` per pool (`from_model(plan, weights, prefix, width)`: the
layer's norm weights, rope frequencies, `lim`). `load()` writes what the production build takes from the host, and nothing else: `ctl` of the slices [column, index group] and of the softmax PEs [column], `c32` of the
band rows (norm weights, rope frequencies, the scale of V, the histogram's lo and 1 / width, eps; the back PEs: the link up's factor), `lim` of the middle softmax PE [limit of the boundary bin, width of a bin]. `barrier()`
reads every word of it back and compares (rule 8). The production build has no step times. The tests load the production build through it (`--production`), so it runs with every such test. Width and limit per
layer: `production_constants(layer)` (section 2, "Production values"). The drafting layer's
weights are under `mtp.layers.0.self_attn.` (its indexer included).

## 6. A step

| | Where | What |
|---|---|---|
| 1 | band A | iq, ik, q, k times (1 + w); rotation: iq, q, k at t, ik at the first position of its block; v / 32; f16. Sums of squares of the *raw* sums: [q 16 | k 2 | iq 4 | b 1] (b: the block's mean raw index key, when t mod 4 = 3) to the norm PE. Angles and place of t + 1 are made at the end of step t |
| 2 | band A | index packet: 16 dims from the 8 even columns of a block of 16, gathered westward, then to the block's taps: [iq 16 x 4, ik 16 f16 | t | page, slot] = 42 words. KV packet per KV head: the columns of a KV slice, gathered westward |
| 3 | trunks | tap column: index packet, KV packet of head 0, of head 1, down to the two rows of the slice; the PE at the tap sends its two packets along its row |
| 4 | norm PE | r = 1 / sqrt(mean + eps), 23 values, with the constants of the scores folded in; norm packet [t | page, slot | r_b | histogram lo, 1 / width | r_iq 4 | r_q 16 | r_k 2] along the S0 row (the routers pass it to S1's row too), then down every column |
| 5 | owner page | stores K times r_k and V; the index part in a buffer of 4; at the 4th position of the block the mean becomes the index key, its factor r_b is kept with the ranking |
| 6 | slices | t + 1 > 2,051: index sums, f16 over the PE's 16 dims of [head 4][slot of the group], f32 from there on over the group |
| 7 | ranking | s = r_b sum over the heads of r_iq max(sum, 0); histogram: 64 bins from lo with width 1 / inv, what is below is left out, what is above counts in the last bin |
| 8 | S0, middle | the bin where the 512th falls; if it holds more than `limit` blocks, a second histogram inside it; threshold = upper edge - (missing / in the bin) width |
| 9 | slices | chunks of 4 blocks = 16 positions: K of the chosen slots side by side, scores f16 over the PE's dims, times r_q (f16) into f32; chain to S (128 f32). Chunks overlap |
| 10 | S | positions of the chunk that do not exist (yet): their scores are set to -1e9; k = rne(largest of the chunk), z = max(y - k, -21) as f16, p = 2^(z + 8) (cubic polynomial, error 7e-4 of the largest weight); l += 2^k' sum p; weights [k' 8 | p 8 x 16 f16] to the slices |
| 11 | slices | a += 2^k' sum over the positions of V p, f16 within a chunk, f32 from there on |
| 12 | rows | sum of a over the pages to the row's return column, up its trunk, to the columns of the KV slice; l likewise from the S0 row to all columns |
| 13 | band B | o = a / l, f16, link up |

**Softmax without a common maximum** (as DeepSeek, Muse): every chunk's sums carry 2^k', k' = k + bias between 0 and 100.

**What is approximate**: the number of selected blocks, f16 sums as in the other engines, weights below 2^-21 of their chunk's largest count as 2^-21 of it.

## 7. Strides (design.md rule 7)

No stride depends on the number of slots or pages. K and V of a slot lie together (f16: 64 values), scans take whole slots by base address; the index keys are [dim 16][slot] with the slots contiguous, because the scan walks over them.
The one write across the slots, a new index key (16 values, one row of slots apart), goes through a mem4d descriptor. Other strides are constants: 2, 4, 5, 8, 16.
`tests/micro/run_qsa_att.py` runs every kernel of a slice on one PE with 212 slots (223 before), all filled with different numbers, slots on both sides of 127 and 128 and the last one used, whole storage checked after
every write by a hash: **exact**. Ranking with 8 slots, some missing (`run_qsa_rank.py`), and the softmax kernel (`run_qsa_wts.py`) as well. The whole pool runs with 24 and 212 slots per page in the simulator and with 208 on the CS-3.

## 8. Cycles

Kernels, **simulated** on one PE: index sums 2,690 (53 slots per group), 1,420 (16); scores of a chunk of 16 positions 1,536; values 1,569 (first chunk), 1,652 (1,810, 1,661, 1,744 before 12 December); weights of a chunk 826, one with positions that do not exist 935 to 959; scores of 8 slots 126, histogram 205, choice about 170;
writing a block in FP8 2,060 (4 parts, in the step after); an index key 600.

**CS-3, run qsa-hw-001** (the programs of 4 December, N = 128, 208 slots): cycles after a column's first link word, in the second single step of each length; the pages' clocks are aligned to the launch within about a hundred cycles. Exact at all the
positions of this table (the run was not exact at 2 K and inside the burst at 16 K: a stale block of the test, section 5).

| | 1,001 | 16,381 (9 blocks on the fullest page) | 107,301 (11) |
|---|---:|---:|---:|
| index packet at the slices | 760 | 810 | 760 |
| norm packet at the softmax rows | 2,090 | 2,090 | 2,090 |
| index sums of the slice | | 2,440 | 3,700 |
| sums over the group | | 2,820 | 5,010 |
| slots ranked, histogram | | 3,200 | 5,400 |
| histogram of the half | | 3,870 | 5,670 |
| ... of the page, of all pages | | 4,000, 4,710 | 5,800, 6,400 |
| threshold, at the slices | | 5,170, 5,370 | 6,760, 6,960 |
| slots chosen, bitmap of the half | | 5,510, 5,830 | 7,090, 7,390 |
| list of blocks at the slices | | 6,520 | 8,150 |
| first chunk's scores: slices, softmax PE | 4,550, 5,040 | 8,730, 9,210 | 10,160, 10,790 |
| first weights | 6,050 | 10,240 | 11,860 |
| all pages' sums in the band | 8,930 | 19,180 | 21,350 |
| last word out | 9,030 | 19,280 | 21,450 |
| cycles of a column, smallest and largest | 8,930 .. 9,370 | 19,130 .. 19,780 | 21,330 .. 21,860 |
| burst of 12 steps, per step, with about 1,700 cycles in which the tester makes its words | 11,700 | 20,900 | 23,700 |

qsa-hw-004 (212 slots, `--loop`: no times), a burst's step: 11,300 at 1 K, 12,200 at 2 K, 20,200 at 16 K, 22,500 at 64 K, 23,000 at 107 K, 23,300 at 109 K.

The three largest items at 16 K: (1) attention on the fullest page, 3 chunks, about 11,200 (58 %); (2) the round trips of the selection from the ranked slots to the list, 3,300 (17 %); (3) the index scan, 1,600 (2,900 at 107 K). The way back
is about 1,450, estimated from the end of the slices' work.

**Item 1, what was cut** (bit-exact, so the twin did not change). Of a chunk's 3,470 cycles in the two kernels, the 256 products of 16 values (one f16 multiply-add each, the multiplier a scalar, about 7 cycles) take
about 1,790: the floor of this arithmetic. The rest was decoding and set-up; what came out (**simulated**, one PE):

| | scores | values |
|---|---:|---:|
| before | 1,810 | 1,661 |
| products head by head (8 runs over the 16 dims, instead of 16 runs over the 8 heads; q of a head made contiguous by two 2-D moves) | -124 | |
| the blocks' powers of two written out (the loop over 4 blocks took 165 cycles) | -84 | -88 |
| K times its powers row by row (a 3-dimensional multiplier ran at about one value per cycle) | -66 | |
| **after** | **1,536** | **1,569** |

In the pool (**simulated**, N = 32, the same steps before and after): **-1,000 cycles per step with 3 chunks on the fullest page, -1,230 with 4, -660 with 2**. The code grew by 112 bytes: at N = 128 with 212 slots the production
build ends at 48,320 (832 bytes left; since 22 December, without the outermost slice's -1e9, 854), the test build without times (`--loop`, host access) at 48,752 (400 left); the stack needs at most 96.

**A step at 107 K, stage by stage** (**CS-3**, qsa-hw-005: the test build with stamps on the page with the most blocks, 208 slots, exact, 70 steps; position 107,301, 11 blocks = 3 chunks on that page;
cycles since the launch, the PEs' clocks aligned within about a hundred; the testers' first link word at 1,667, the step's 21,061 .. 21,694 cycles are counted from there):

| stage | from .. to | cycles | |
|---|---|---:|---|
| band rows: link words to the index packet at the slices | 1,667 .. 2,856 | 1,190 | 6 % |
| index scan of the slice (53 slots per group) | .. 5,784 | 2,930 | 14 % |
| selection: index sums over the group (reduce-scatter) | .. 6,697 | 910 | |
| ranking of the own slots, histogram | .. 7,083 | 390 | |
| histogram down the column, S0/S1 exchange | .. 7,376 | 290 | |
| histogram over the pages to the middle PE (row reduce of 64 bins over 129 pages) | .. 8,238 | 860 | |
| decision (middle PE) | .. 8,600 | 360 | |
| threshold along the row and up the columns | .. 9,028 | 430 | |
| choice, bitmap down the column | .. 9,477 | 450 | |
| S0/S1: bitmaps exchanged, decoded into lists | .. 10,346 | 870 | |
| list at the slices | .. 10,405 | 60 | **selection 4,620, 22 %** |
| attention on the fullest page: 3 x scores 1,820 .. 1,870 (1,536 alone), 3 x values 1,610 .. 1,910 (1,569 alone, the last 12 positions), gaps 615 | .. 21,888 | 11,480 | 55 % |
| sum over the pages, the back row, the link up | .. 22,902 | 1,010 | 5 % |

Inside the attention, 2,170 cycles are not kernels: each kernel is 210 .. 340 cycles longer than alone (the chunk sums of the column, the weights' packets and the stamps run beside it on the same arithmetic unit), and 615 are
gaps: the first values wait 240 for the weights' task, 150 between two values for the task that takes the next packet, and the last values 230 for their weights, because the scores of the last chunk leave a slice only
when the task of the chunk before it runs, which in the outer slices is after the first values (the outer slices ran the weights' task first).

**Measured and not built** (a simple build over the last few percent; the starting point if speed at long context becomes the topic). All bit-exact in the
simulator, none kept in the code.

| change | measured | |
|---|---|---|
| the last chunk's rows only as long as its blocks (run-time lengths of the descriptors, 4 copies of the two 2-D ones) | scores of a chunk (one PE): 4 blocks 1,536 -> 1,640, 3 blocks 1,559 -> 1,591, 1 block 1,467 -> 1,120 | a gain only with a separate path for chunks of 1 or 2 blocks (+ about 250 bytes): about -100 .. -170 cycles per step |
| the slices' task of the line inward at high priority (`tile_config.task_priority`), so that the next chunk's scores leave at once | simulator, N = 32: the last chunk's scores leave 1,700 cycles earlier; the step: 18,318 -> 18,332 | on the CS-3 at most the 230 cycles the last values waited for their weights in qsa-hw-005 |
| index scan: the map over 4 heads per dim written out | 2,685 -> 2,594 cycles (53 slots), 1,417 -> 1,351 (16) | -91 |
| the list of a page at S0/S1: an exponent trick instead of the de Bruijn multiply | about 500 cycles for 12 set bits before, 540 after | the loop's overhead, not the multiply |

Of the 2,170 cycles outside the kernels most is the kernels running beside the column's traffic (the chunks' sums, the weights' packets), which has to flow.

**The large lever, not built: balance the pages.** The attention takes as long as the fullest page: on real text (`place.py`, 16 K, layers 3 .. 15) it holds 8.2 blocks on average, 2.77 chunks with the incomplete block,
against a mean of 4 blocks (1 chunk). (A) After the lists, a page with more than 8 blocks hands its extra blocks' K and V (64 words per block and slice, one hop, all slice rows at once) to a row neighbour with room:
2 chunks instead of 3, about -2,500 cycles per step at long context (-3,100, +300 for the transfer, +200 for the neighbours' counts). (B) To 4 blocks per page (1 chunk): up to -6,000, but a prefix sum over 129
pages (about 1,000 of latency) and long transfers along the rows (20 .. 30 blocks over some page boundaries): -3,000 .. -4,000 net, and much code. Both cost a buffer for borrowed blocks (about 512 bytes per slice, 4 slots),
routes or the rows' colours, and a twin that knows which page attends which block (the order of the sum over the pages changes: other roundings, the same accuracy).

**Left, estimated, not built**: the last chunk's rows only as long as its blocks (products and decoding scale with the blocks): about -265 cycles per step on average, -530 with one block in the last chunk (measured since: see above); it needs K rows with a
pitch of 4 x blocks and run-time 2-D descriptors for the copy and the newest block. k' added per head with a scalar instead of a 2-D source: about -40 per chunk. V's powers row by row: no gain (a row mixes two powers). Scores of two
chunks in one pass (vectors of 32): -380 per pair of chunks for 768 bytes (6 slots): not proposed. Outside the kernels, the attention phase on the fullest page (list known to the band's sums) took 12,660 cycles at 16 K on the CS-3
for 3 chunks worth 10,400 of kernels: the other 2,200 are analysed above (qsa-hw-005).

Items (2) and (3) have about 700 to 1,000 cycles in the control code of the softmax PEs (decision 350 to 470, bitmap to list 680 to 760).

`gen/qsa_cost.py` predicts 17,000 at 16 K for 3 chunks: it is 12 % too low, and its slots 7 % too high, because the programs are longer than it assumes.

## 9. What is built, and how to run it

Programs `csl/qsa/`: `att` (storage in FP8 and the kernels of a slice), `rank`, `slice`, `wts`, `soft` (softmax PEs, the middle one decides), `band`, `norm`, `back`; tests only: `fill` (contents from a seed), `link` (stands in for the region's mid PEs),
`feed`, `sink` (stand in for the band). `gen/qsa.py`: geometry, colours, routes (traced), test layouts; `ref/qsa_engine.py`: the twin, bit for bit. What ran exact, and on what: [results](results.md) section 5.

From the repository root:

* the kernels on one PE: `python3 framework/tools/sim.py micro qsa_att --node NODE --model models/qwen4 --seconds 600` (`qsa_rank`, `qsa_wts`);
* a pool in the simulator, with the SDK on PATH: `python3 models/qwen4/gen/qsa.py --N 32 --SF 24 --bud 264 --front band --out build/p [--flip]` (`--links 4,5 --passing 4,5,6,7 --two 6,7`:
  two pools; `--production`), `cslc build/p/layout.csl --arch=wse3 --fabric-dims=40,15 --fabric-offsets=4,1 --memcpy --channels=1 -o build/p/out` (two pools: `--fabric-dims=40,28`),
  `cs_python models/qwen4/tests/test_qsa.py --dir build/p --t0 1056,3000 --steps 1 --burst 6 --every 4 --back 2 --limit 0` (`--then 8`: a new conversation after each length; `--no-drop`:
  the negative test; production build: `--t0 0`);
* the twin against the exact model: `python -m models.qwen4.tests.check_qsa --model MODEL --x x3.npy --layer 3 --T 16384 --n 60 --threads 6 [--detail 14682]` (x3.npy: the inputs of
  layer 3's attention block over a text of 16 K tokens, captured from the exact model);
* on the CS-3 (qsa-hw-003): the layout `python3 models/qwen4/gen/qsa.py --N 128 --SF 208 --bud 512 --front band --model CS3 --no-fill --out hw/qsa208`, the twin's results
  `python models/qwen4/tests/test_qsa.py --dir build/x208 --twin --t0 1000,2044,16380,65532,107300 --steps 2 --burst 12 --every 5 --back 3 --save hw208b.npz`, then
  `python3 framework/tools/alcf_job.py submit qsa-hw-003 --layout hw/qsa208/layout.csl --channels 16 --test "models/qwen4/tests/test_qsa.py --dir hw/qsa208 --steps 2 --burst 12 --every 5 --back 3 --stack --expect DIR/hw208b.npz"`
  (DIR: where the twin's results lie on the cluster; the job tool's settings are in its docstring).

## 10. Open

* Attention on the fullest page (item 1 of section 8): the estimated cuts and the balance of the pages are not built.
* One power of two per 64 values instead of 32 (section 3): not built.
* A pool with a region at N = 128 and words through the passing colours have run only inside the whole model ([results](results.md) section 5).
