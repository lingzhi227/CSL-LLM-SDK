# Muse Glimmer 30B on one WSE-3: design of record

Interfaces, budgets and numerics. This file changes before the code does. Numbers are marked **measured** (with the run), **model** (`plan/cost_model.py`) or **estimate**. Paths without a directory are in
`models/muse/`. "GPT-OSS", "DeepSeek", "Gemma" mean the engines of GPT-OSS-20B, DeepSeek-V2-Lite and Gemma 4 in this repository, whose proven parts this one takes over.
Shared code comes from `framework/`; the tree reduces with FIFOs that this model added are in `csl/lib/`, the service's additions in `serve/`.

## 0. What runs

* Meta's own quantised release `Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf` (19.65 GB; 4, 5 and 6 bits per weight, the format changes from tensor to tensor), not a conversion of our own.
* Meta's DFlash drafter (`dflash-Q4_K_M.gguf`, 1.6 GB) for speed: blocks of up to 16 tokens, verified by the big model. The output does not depend on it.
* 131,072 positions, KV cache in f16, greedy decoding, text only, everything on the wafer.
* Yardstick of the token gate: the GGUF's exact weights with the published formulas in f32 ("golden", `ref/`). Not the BF16 checkpoint.

## 1. Rules (each answers a problem that really happened; sources: `models/deepseek_v2_lite/docs/lessons.md`, `docs/adding-a-model.md`)

1. Every queue is bound once, at load. No run-time rebinding, no run-time route changes.
2. Layer, row, page, format of a tensor: run-time data. A compile parameter may depend only on a PE's role (ELF count = load time, about a minute per thousand).
3. One program per role, one version of it. One position in a block at a time; speculation comes from positions behind each other in the five regions, not from batches inside a block.
4. No vector operation whose destination overlaps its own source except elementwise in place; no zero-stride destination. Maxima and sums over a vector are halving folds.
5. One task per asynchronous operation (a pending activation is a flag, not a count), an explicit `ut_id` for each. A self-chaining task finds nothing to do if the state was reset under it.
6. Counters that live across positions are reset per position or compared by wrap-safe difference. Positions are u32.
7. 16-bit values travel as 32-bit words; every f32 operand is 32-bit aligned (`align(4)` or more).
8. A fixed numeric window is checked at the longest context; an exponent that leaves it saturates, never overflows; the machine counts it and the run prints the count.
9. An unexplained simulator FATAL blocks the hardware run. Bytes come from a link, cycles from a run, context from the floorplan.
10. Constants are computed and have one source.

## 2. The model in wafer terms

52 layers, [window, window, window, global] x 13. Hidden 6,656. Per layer: attention (32 query heads x 128, 2 KV heads x 128, window 2,048 with rope or the whole context without rope), output times sigmoid of a gate made from
the same input, then a SwiGLU of 19,968. Both sub-blocks have a norm before and after; q and k are RMS-normalised without weights, so every score is bounded:
`|score| <= 3.87 sqrt(128) = 43.8` nats, 63.2 in log2. The softmax needs no common maximum: a page's sums carry 2^y directly; y within +-63.2, 17 bits of positions and the values stay far inside f32.

## 3. Placement

755 x 1170 application PEs. Five regions above each other at the west edge, 625 columns wide; a strip of 130 columns to the east of every region; the KV pools lie between the regions over the full width.

```
 x = 0 .. 624  region: 208 x 624 cells, stream column XC = 312, mid row YC = 104, norm PE (XC, YC)      x = 625 .. 754 strips (embedding, drafter)
 region rows 0 .. 208 (mid row included), band row 209, KV pool 210 .. 209 + 9 n   (n page rows of 9 PEs, 755 columns)
```

| Region | Layers | Global layers | Page rows n | Rows | Strip beside it |
|---|---|---|---:|---:|---|
| 0 | 0 - 10 | 3, 7 | 2 | 228 | embedding |
| 1 | 11 - 21 | 11, 15, 19 | 3 | 237 | drafter |
| 2 | 22 - 32 | 23, 27, 31 | 3 | 237 | drafter |
| 3 | 33 - 43 | 35, 39, 43 | 3 | 237 | drafter |
| 4 | 44 - 51 + vocabulary head | 47, 51 | 2 | 228 | free |

1,167 of 1,170 rows. Regions 0, 2, 4 are mirrored north-south (their pool is on top), so that the paths of a hand-off nest at every seam (GPT-OSS).

Why: the hidden vector in 32 values per row and 32 channels per column keeps whole K-quant blocks of 32 inputs in one cell for both matrix directions; otherwise a step would be stored twice or four times
(+1 to +2 GB). More regions mean shorter wires, but then a cell's share of a layer doubles and no longer fits the decode buffer; fewer and larger ones mean fewer layers in flight (model: the token time is flat from 2.5
to 10 regions, the buffer decides). The drafter's target layers 1, 13, 25, 37, 49 fall into regions 0 to 4, one each, so every region makes its part of the drafter's context feature beside itself.

## 4. Numerics

| Value | Where | Format |
|---|---|---|
| weight codes | cell | signed b-bit codes left-aligned in 16 bits: c 2^(16-b) after the decode, exact in f16 |
| steps and mins of a block | cell | f16, with one power of two per layer and tensor (below) |
| norm weights, constants | stream, mid, band PEs | f32 |
| hidden vector h | stream PE | f32 |
| input of a matrix product | fabric | x' = f16(h (1 + w_pre) 2^-XS), not multiplied by the norm factor |
| norm factors r_pre, r_post | norm PE -> mid row, band; stream column | f32; r_pre multiplies the sums ("folded norm") |
| partial sums | cell, fabric | f32 |
| q, k, v, KV cache, attention output, activations | pool, fabric | f16 |
| scores, sums in a cache PE | pool | f16 over a PE's 16 dims and a chunk of slots, f32 from there on (DeepSeek: as good as f32 sums) |

**Built, measured and left out: an MLP's input in two parts** (an option of the development, not in this repository). An MLP reads h' = h + r_post a. Its products are linear in h', so those with the old h can be made while the KV pool works, and only those with a are
left on the critical path; r_post then multiplies sums in the mid row. Bit-exact against its twin in the simulator and with real weights on the CS-3 (region1-hw-015), the closed loop with guesses and with pools exact in the simulator.
Speed: a pass of 11 layers takes 172.8 / 174.1 / 194.1 k cycles with pools of 4,000 / 5,000 / 7,000 cycles per layer, against 169.2 / 180.2 / 202.2 k (the first two of these calculated from the last): it pays from some 4,350 cycles
of pool on, and the real ones take 4,500 to 5,000 at short contexts, 6,000 at 8 K, 15,000 at 130 K. So 1 to 3 % per token at short contexts, 4 % at 2 K to 8 K, 2.7 % at 130 K (calculated). Accuracy: the
error of the last hidden state against f32, as a ratio to that of the whole input (geometric mean over positions, nine runs per text with the embeddings disturbed by 2^-12): chat 1.04, tool call 1.03 over all positions; 1.16 (0.95 to 1.43
from the scatter between runs) and 1.24 (0.99 to 1.55) over the most sensitive 5 %. A few per cent of speed do not pay for a loss of accuracy. Attention's input in two parts brought
nothing at all (region1-hw-011). What the version won by repairing the order of its own work does not carry over: with whole inputs the mean arrives long before it is needed, r_post waits for one sum, no tile is decoded while activations
arrive, and with a pool no product waits for a tile.

**K-quant in a cell.** ggml: Q4_K / Q5_K value = S u - M per block of 32 inputs and output (S = d ls, M = dmin lm), Q6_K value = S (u - 32) per block of 16. With c = u - 2^(b-1):  value = S c - M',  M' = M - S 2^(b-1)  (0 for Q6_K). A cell
computes for every block  y += s (sum over the inputs of t x') - m mean  with t = c 2^(16-b), s = f16(S 2^(b-16+E)), m = f16(M' 2^(E+4)), mean = f16(sum of the packet's x' / 16), E = 13. The sums carry 2^E, which is
taken out where the norm factor is applied. One E serves every tensor of the 52 layers (**measured** over the whole file, `experiments/ranges_steps.py`: the largest step per tensor lies between 2^-9.8 and 2^-4.5, 99.99 % of
the steps above 2^-14, of the k tensors 2^-18; |M'| below 2^-2.4). This is exact except for the rounding of s, m, the mean, x' and the f32 sums. The head and the embedding have larger steps (2^-3.8, 2^-2.2) and an E of their own.

**Facts of the file** (checked against BF16, every tensor): blocks run along the inputs; the target's q_proj and k_proj rows are interleaved per head (GGUF row 2 i = official row i, 2 i + 1 = official row i + 64), also in
global layers: `ref/gguf.py rope_pairs()` undoes it and the packer works in the official order; v, gate and o are in the official order, and so is everything of the drafter. The four layer norms are stored as 1 + w; the
output norm is a plain w. Relative RMS error against BF16: 7.2 - 7.8 % (Q4_K), 3.7 - 3.9 % (Q5_K), 2.1 - 2.3 % (Q6_K).
Every tile is decoded by one routine (`csl/qtile.csl`): words hold whole codes (4, 3 or 2 of them), code k of word w belongs to run k of the tile, and the last codes of a 5- or 6-bit tile lie in the words' spare bits. Exactly 4, 5, 6
bits per weight; 787, 1,037, 912 cycles for 1,024 weights, of which 534, 551, 503 for the first three quarters (the head) if the last quarter (the tail) is expanded at another time.

**Ranges on real text (measured, `experiments/E1-numerics`, 2,071 positions of three texts, all layers, golden model):** x = h (1 + w) at most 3,240 (layer 50, position 0), so XS = 0; h has an RMS of 0.35 to 20.8; q, k, v at most 92, 27, 18;
attention output 15.3; activations 114; gate inputs 15.5 and 13.6 (the sigma table ends at 16); scores at most 60.0 in log2 (bound 63.2). All the largest values stand at position 0. Activations and gated outputs are f16 subnormals in 0.4 %
(one layer 2.9 %) with CA = CV = 0: the wafer uses CA = CV = 4.
**E1**: the emulation of the wafer's rounding points changed no first choice in the first three texts (2,071 positions) and one in a fourth (`experiments/E1-numerics`); the gate on the CS-3 (section 11) is the final word. As a yardstick: over the six
short texts the wafer's arithmetic is 7e-6 to 7e-5 (KL, nats) away from f32, the BF16 arithmetic of the official code 4e-4 to 1.5e-2, the 4-bit weights 6e-3 to 3.6e-2 from the official ones. Sums of f16
inside a tile were tried (region1-hw-005): exact as designed and not faster. The programs no longer have them; the twin keeps them (`gen/qtile.SUM16`) for the drafter's studies.

## 5. Index maps and cell memory

* stream PE i: hidden 32 i .. 32 i + 31. Cell row i, y = i for i < 104, i + 1 else. Cell column j, x = j for j < 312, j + 1 else.
* MLP: column j holds channels 32 j .. 32 j + 31 of gate, up (A tiles, 32 inputs x 32 outputs each) and of down (B tile, 32 channel inputs x 32 hidden outputs).
* Attention: 544 of the 624 columns take part, 272 in each half. KV group g = half g; its 8 slices c are blocks of 34 columns: 32 query columns (head h = 0 .. 15 of the group, e = 0, 1), then one k and one v column.
  * query column (g, c, h, e): A tile q: the 8 dims `{8 c + 4 e .. +3} u {64 + 8 c + 4 e .. +3}` (rope pairs (d, d + 64) stay together); A tile gate: the gate of dims `16 c + 8 e .. +7`; B tile: the 8 inputs of o_proj for the same dims.
  * k column: K dims `{8 c .. 8 c + 7} u {64 + 8 c .. 64 + 8 c + 7}`, v column: V dims `16 c .. 16 c + 15`, of group g.
  * the other 80 columns send zero activations in attention blocks.
* Cell memory, layer after layer: MLP tiles gate, up, down, then the attention tiles; each tile: codes, steps, mins. Formats and offsets come from a table the host writes (`fmt`).
* Memory of the fullest cell (region 3, query column; link check): 34.2 KB of weights, 4.6 KB of decode buffers and packets, 272 bytes of stack free (up to 52 are used, `models/muse/tools/stack_used.py`).

**Decode ahead.** A tile is decoded while the fabric works on something else: the MLP's gate tile while the KV pool works, its up tile after the attention block's B products, the next attention block's tiles after the MLP's B products. The
MLP's down tile is the only one on the critical path: its place is taken until the A products are made, and the packet comes back before a whole tile is done. So its last quarter, which costs half of the decode, is expanded while the pool works, into
256 words of its own. The decode looks for an
arrived packet between two steps (`csl/cell.csl` arrived()); reduces hand over through hardware FIFOs (`csl/lib/reduce_stream.csl`), so no line waits for a PE that computes.

**Reduces of a region** (`gen/taper.py`): two-level trees whose segments grow toward the root (row, per arm of 312: 2, 4, 6, 8, 10, 14, 18, 22, 30, 36, 46, 58, 58 cells), because the leaders near the root wait for the chain anyway.
15 adders on the way instead of 36, 9 + 2 instead of 21 in a column. The pools keep equal segments: only the pages near a root have something to wait for, and there short segments cost more than they save.

## 6. Blocks

### Sub-block end and start (stream column, norm PE)
```
stream PE   start: x' = f16(h (1 + w_pre) 2^-XS) along its row;  then the sum of h^2 -> column reduce;      norm PE  r_pre = rsqrt(sum h^2 / D + 1e-5) (with the tag) to the mid row, long before it is needed there
stream PE   the block's totals o (32 f32) arrive:  the sum of o^2 -> column reduce;  a = o w_post;          norm PE  r_post = rsqrt(sum o^2 K0 / D + 1e-8) to the stream column
stream PE   h += r_post a;  the next block starts
```
One sum of 32 squares lies on the critical path per block; r_pre multiplies the sums in the mid row ("folded norm"), not x'.

### MLP block
```
cell        A: gate and up sums of 32 + 32 outputs -> column reduce (64 f32)
mid PE      g = sums_gate r_pre 2^(XS - e_g), u likewise;  activation f16(g sigma(g) u);  32 f16 down and up the column
cell        B: 32 outputs of the down tile -> row reduce (32 f32)
```
sigma(g) from a table with interpolation (DeepSeek's mid PE).

### Attention block
```
cell        A: 16 sums -> column reduce.  query column [q 8 | gate 8], k column [k 16], v column [v 16]
mid PE      keeps the gate sums; link down the column to its band PE: [r_pre, tag, its q 8 | k 16 | v 16 sums]
band PE     q, k, v = f16(sums r_pre 2^(XS - e));  window layers: rotate q and k pairs (t from the tag);  partial sums of squares (f32) of its q 8 and k 16
            gather chain of the 34 columns of a slice: one packet [q of 16 heads x 16 dims | k 16 | v 16 | sums of squares | tag]
pool        section 7
band PE     o = acc / l, f16, 8 values up the link
mid PE      o times sigma(gate r_pre 2^(XS - e)), f16, 4 words along the column
cell        B: 8 inputs of the o tile -> row reduce
```
q and k are normalised over 128 dims, which no single PE has. The sums of squares ride on the page reduce of the scores (DeepSeek does the same for the latent's norm), and the softmax PEs apply r_q = rsqrt(mean q^2 + 1e-5)
per head and, for the newest position only, r_k. After the step the newest key is stored normalised, like all others.

## 7. The KV pool

**Page** = 9 PEs in a column, rows 0 .. 3 cache slices 0 .. 3, row 4 the softmax PE, rows 5 .. 8 slices 4 .. 7. 377 pages side by side per KV group (group g in columns 377 g .. 377 g + 376) are a *page row*; 2 page rows in regions 0 and 4,
3 in regions 1 to 3. A slot of a global layer is one position: 16 K dims and 16 V dims, 64 bytes per cache PE. Pages per group: 754 (2 page rows), 1,131 (3 page rows); slots for 131,072 positions: 174, 116: 22.3 KB per cache PE in
every region, which balances memory and time.

**Window layers**: a ring on the nearest pages only, `gen/shape.py Pool.ring`: 2 page rows x 264 pages x 4 slots (regions 0 and 4) or 3 x 235 x 3 (regions 1 to 3). Entry t mod (pages x slots) is on page (entry mod pages), slot
(entry div pages). 2,112 and 2,115 entries: 64 more than the 2,048 newest positions, so the 63 positions that a tag can take back overwrite nothing that is needed again. The visible slots are those with age < 2,048; at most one slot of a
page is hidden. Not the full width with one slot less: a step waits for the farthest page. Measured on the CS-3 (wafer-hw-003) against 2 x 352 x 3 and 3 x 352 x 2: 13 K cycles per token less at 300 to 560 positions, 4 K at 740 to 1,000, 2 K
more above 2,200, where a slot less (390) is worth more than the way (164 and 194 columns at 1.83). Region 0's fourth slot costs 1,152 bytes per cache PE (the layers' arrays and the copy for a remembered position).
The ring is run-time data (`Fill.conf`), but a cache PE's arrays are not: region 0 needs 2 x 174 x 32 + 9 x 4 x 32 = 12,288 words. `host/pool.py check` refuses a fill order that asks for more than the programs were compiled for;
the PEs compute addresses from `conf` and do not look (99c7c22 was built for 12,000 words and must not get the 4-slot ring).

**A step** (one attention layer at one position), after GPT-OSS and DeepSeek:

| Step | Where | What |
|---|---|---|
| 1 | band row | the packet of slice (g, c), 180 words: two chains over the 34 columns, the odd query columns (second halves e = 1) first; order in `csl/band.csl` |
| 2 | trunk, color V | from the slice's root column straight through the pool, tapped at row c of every page row |
| 3 | color H | the tapped PE sends the packet on along its row in both directions, and to itself |
| 4 | owner page | stores k (raw) and v in its newest slot |
| 5 | cache PE | S[j][h] = sum over its 16 dims of K[j][i] q[i][h], f16; page reduce to the softmax PE, chunk by chunk. Before the scores, as soon as the packet is in, a header on the same reduce: sums of squares of q [16] and of the newest k, position |
| 6 | softmax PE | r_q[h], r_k;  y = S r_q r_k(newest) 3.87 / sqrt(128) log2 e;  k[h] = rne(max over the chunk's slots), p' = f16(2^(y - k)), l[h] += 2^k sum p';  weights [k, p' (| r_k)] to the page's cache PEs |
| 7 | cache PE | acc[i][h] += 2^k[h] sum over the chunk of V[j][i] p'[j][h]; the newest K slot is replaced by f16(K r_k) |
| 8 | page row | row reduce of acc (256 f32) and of l to the slice's root column |
| 9 | root columns | chain over the active page rows to the band, router multicast to the slice's 32 query columns |
| 10 | band PE | o = acc / l |

No common maximum is exchanged (section 2).

**No task between the pieces.** Header and scores (5) and the sums (8, 9) of a step leave a cache PE by one operation per stream, started when the packet is in (`csl/lib/reduce_push.csl`). Its own part comes from a FIFO into which the kernel
pushes what it has ready; leaders and root columns have further FIFOs between their streams. Before, every piece and every second stream of a leader was started by a task, and a task waits for the kernel under way (leaders are active pages
themselves). All 16 dims are summed at once and leave in two parts; half by half was 60 to 130 cycles slower.

**What limits the way back now** is the line: the segments' and the leaders' streams of a row reduce use the same links in the same direction, two words per value, 512 cycles for the 256 sums of a slice. Known next step, not done: segments that
run away from the root (the leader at the outer end) would use the links' other direction. Estimate 200 to 250 cycles per step, 10 to 13 K per token (1 %); it needs lines of our own instead of `row_reduce`, and the order of the sums changes,
so the last bits do (golden comparisons again).

**Time of a step** (simulator, NH 16, 2 slices, pages at most 43 columns away, time stamps on: some 150 cycles of it; one page's time stamps). From two chunks on (7 slots) the stages overlap. "Before": the programs of 8beeba3, in
wafer-hw-003 to -006.

| Slots of the fullest page | Whole step before | Whole step | Band, packet to the page, sums back, o | Until the last scores are computed | Until the last weights are in | Weighted sums of the last chunk |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,458 | 3,011 | 1,292 | 395 | 653 | 671 |
| 2 | 3,831 | 3,244 | 1,302 | 515 | 661 | 766 |
| 4 | 4,570 | 3,953 | 1,343 | 737 | 896 | 977 |
| 11 (6 + 5) | 6,577 | 5,967 | 1,270 | 1,813 | 1,644 | 1,240 |
| 43 (3 chunks) | 14,996 | 14,319 | 1,272 | 6,232 | 4,933 | 1,882 |
| 174 (11 chunks) | 53,651 | 51,945 | 1,266 | 43,349 | 5,129 | 2,201 |
With 8 slices, NH 16, 280 columns, no time stamps: 4 slots on the 8 nearest pages 4,737 (before 5,298); on every page 1 slot 4,020, 4 slots 5,005.

Law (`plan/fill_plan.py page`, `--times`): up to 6 slots 2,480 + 330 per slot; then 1,311 + 216 per slot + 1,165 per chunk. To that 1.83 cycles per column of distance (there and back, from the CS-3), 110 per page row and 295 for 8 slices
instead of 2 (fitted to the full pages above; the 8 nearest pages alone take 260 more than that). For the programs before, with their own constants (390; 216 and 1,222), the same law gave the attention of all 52 layers as wafer-hw-003 measured it:

| Positions | Window layer, 2 and 3 page rows | Global layer, 2 and 3 page rows | 52 layers (model) | More than at 240 positions: model | CS-3 |
|---:|---:|---:|---:|---:|---:|
| 240 | 4.2 K, 4.3 K | 4.0 K, 4.1 K | 218 K | | |
| 2,500 | 5.4 K, 5.1 K | 5.8 K, 5.5 K | 275 K | 57 K | 59 K |
| 8,000 | 5.4 K, 5.1 K | 7.9 K, 7.3 K | 300 K | 82 K | 86 K |
| 32,000 | 5.4 K, 5.1 K | 15.9 K, 11.7 K | 372 K | 154 K | 176 K (two chunks of 15 slots in the 3-row regions: 600 above the law in the simulator, a third of the difference) |
| 64,000 | 5.4 K, 5.1 K | 28.8 K, 20.4 K | 502 K | 283 K | 283 K |
| 130,500 | 5.4 K, 5.1 K | 53.9 K, 38.0 K | 761 K | 542 K | 544 K |

**Scores of a block of slots at once** (2026-12-22; in no wafer before wafer-hw-010). A global layer's keys are stored in blocks of 32, 48, 48, .. slots, a block dim after dim, and a page with more than 32 slots makes the
scores with vectors over the slots (`csl/scan.csl` scores_long, `csl/chunks.csl` width): same order of additions, same bits. Measured (simulator, no time stamps): 80 cycles per slot instead of 105 in the kernel; the whole step
**48,358 instead of 51,237 cycles with 173 slots (5.6 %)**, 30,576 instead of 30,972 with 101, nothing up to 32. About 30 K of the 1.40 M cycles of a token at 130 K (2 %). The kernel's gain is half eaten: the thread that empties the score FIFO
used to run behind the products, now it runs beside scalar instructions, which then take two cycles each. For the same reason a chunk must leave in one operation: 16 short ones took 480 cycles, one with a 4D descriptor takes 125.
Memory left in the fullest cache PE: some 350 B (before 2,288), and none for time stamps at the production size.

**Tests**: `tests/test_pool.py` (bit-exact against `ref/pool_engine.py`; production depth 174 and 116 slots with all 12,288 words, positions to 131,070, a page with 8 slices, going back, eleven layers), `tests/micro/run_fill.py` (the fill orders to
position 131,023), `tests/check_range.py`, `tests/check_pool_official.py`. The number of query heads per group must be even (the weights' packet ends with an f32). Stack: 2.3 KB left in the tightest cache PE, used some 30 bytes (`models/muse/tools/stack_used.py`).

**Who takes part** depends on t only (`csl/fill.csl`, as in GPT-OSS). Positions behind the newest are never read; a wrong draft is undone by going back (the tag's `back`), its KV is overwritten.

## 8. Positions in flight, drafts, going back

Every position carries one tag word through the regions: bits 17..0 position t, 23..18 positions to go back before this one, 24 leave out the head. Prompts go in as fast as region 0 takes them.
Verification is the five-region pipeline itself: guesses (drafts, then lookup in the conversation) are fed behind the last certain token, and the round ends at the first result that differs (the positions behind it are gone back over).
**A round costs T + a d** (T: one position through all regions, 1.11 M cycles at short context; d: one region, 0.24 M; a: right guesses), plus what waits before region 0. That last part was first taken for nothing: guesses fed at will
queued up there (the wires alone hold several embeddings) and halved the speed. Since then region 0 reports every token two layers in, and the driver feeds a guess just before the region is free (`csl/driver.csl`, "Pace").
How long before (`lead`) is a word of the driver that the host sets: 40,000 cycles since 2026-12-22 (`host/engine.py` LEAD), 52,000 in the program itself. Measured with wafer-hw-009, drafts with lookup, mean of the six short texts:
52,000: 1,851 tokens per second; 46,000: 1,854; **40,000: 1,901**; 37,000: 1,911; 34,000: 1,748; 31,000: 1,140 (the report of region 0 comes too late, every guess waits). Texts of 2,475 to 64 K positions: no difference above 0.5 %
from 52,000 to 37,000; at 130 K 1,398 with 52,000, 1,484 with 46,000, 1,491 with 40,000, 1,489 with 37,000. Same tokens and bits in all of them.

**What the drafter gives (measured on the CPU, `experiments/A1-acceptance`, 6 of 8 texts, block of 16, f32):** accepted drafts per round with 3 / 4 / 5 / 15 drafts used: 1.75 / 2.06 / 2.26 / 2.86 (without the part where the model
repeats the request 1.61 / 1.88 / 2.04 / 2.54); with 5 drafts JSON 4.2, tool call 3.0, code 2.7, mathematics 2.7, chat 1.7, Chinese 1.1. That is below the 3 to 5 first assumed here. Seven variations of the input conventions all gave
fewer matches than the official reading, and the official card's 3.1 x fits the 3.9 tokens per round with 15 drafts. Few drafts (4 or 5) carry most of the gain.
Short blocks keep nearly all of it: a block of 4 (3 drafts) 1.65 against 1.75 from the block of 16, a block of 6 (5 drafts) 2.06 against 2.26. The drafter must wait for the features of the newest accepted tokens: without those of
the last round half of the accepted drafts are gone (1.38 -> 0.69 with 3 drafts).

On the wafer (wafer-hw-006) the drafter accepts what the CPU reference does with the same list of 95,232 tokens: 1,026 right guesses in the six texts against 1,029; with all 202,048 tokens it would be 1,061.

## 9. Drafter (DFlash)

`docs/drafter.md`. In short: the strips beside regions 1 to 4 work as one tall block that makes a block of 6 tokens in about the time a region needs for one position; the stream PEs send h after target layers 1, 13, 25, 37, 49 to it
over lanes (color 9); the driver asks for a block whenever it feeds a token that is not a guess, and feeds the drafts behind it like lookup guesses. Everything on the target's side is optional (`WaferPlan(draft=..)`).

## 10. Where things are

| Part | Programs and generators | Twin and tests |
|---|---|---|
| target, regions | `csl/{cell,qtile,stream,norm,mid}`, `gen/{region,shape,pack,qtile}` | `ref/region_engine`, `tests/{test_region,run_region,check_twin,check_chain,check_pack}` |
| attention band and KV pool | `csl/{band,cache,softmax,scan,weights,fill,chunks}`, `gen/pool`, `plan/fill_plan` | `ref/{pool_engine,rope,attention}`, `tests/test_pool` and more (section 7) |
| embedding, driver, lookup, hand-offs | `csl/{emb,emb_root,relay,driver,lookup}`, `gen/{front,wafer}` | `tests/{test_loop,draft_rounds,run_wafer}` |
| drafter | `csl/d*.csl`, `csl/lane_in`, `gen/draft*.py` | `ref/{draft_engine,draft_attention}`, `tests/{check_draft*,test_draft,test_datt,run_draft}` (docs/drafter.md) |
| reference ("golden") | `ref/{gguf,model,dflash,gpu}` | `tests/{check_gguf,gate,test_gate}`, `experiments/` |
| host | `host/{device,engine,loader,pool,draft}` | `tests/check_engine` |
| service | `serve/` | `tests/{check_chat,check_service,accept_on_cs3}`, docs/running-on-alcf.md |

Colors: `gen/region.py` owns the registry of a region; the pool and the drafter get colors scoped to their rows and columns; `gen/wafer.py` picks those of the ways between them and asserts that none is taken.

## 11. Measured on the CS-3

Short hexadecimal names (8ce1d2b, ...) are commits of the development history, which is not part of this repository; the final build, wafer-hw-010, is the program of this directory (`program.json`).

| Run | What | Result |
|---|---|---|
| region1-hw-001 | one region, 208 x 624 cells, layers 11 - 21 with the real weights, no pool | bit-exact (9 passes); MLP block 11.2 k cycles, attention block without its pool 9.5 k |
| region1-hw-002 | the same, sums sent before the next decode, mid PE without a loop | bit-exact; MLP 10.6 k, attention 9.1 k. In the cells: A 2,519, B 1,367 cycles from values to sums, nothing waits for decoding; mid PE 576; norm round trip 1,496 |
| wafer-np-hw-001 | the whole wafer without pools (attention output zero), all 52 layers, embedding, head, token loop | tokens and logits bit-exact against the twin (2 tokens); 64 tokens the same with and without guesses; 1.093 M cycles per token, 685 tokens per second. Load 648 s |
| region1-hw-003 | region 1 again, eight ways to slice the decoding (steps per task turn) | all bit-exact. Cycles of a pass (11 layers): 1 step 211 k, 2 steps 206 k, 3 steps 207 k, 4 steps (so far) 215 k, 8 steps 252 k; decoding only after the reduce has left: 212 - 218 k. Decoding delays the hand-overs inside the tree reduces, and `down` is not ready in time when it is sliced finely |
| wafer-hw-002 | **the whole model** (compiled at 8ce1d2b; ring of the 2-row pools [2, 352, 3]) | six texts of 104 to 744 prompt tokens, 256 new tokens each: five equal golden in every token, the sixth for 96 tokens, then a near tie (golden's first two logits are 0.012 apart). Tokens and logits are the same with and without guesses. 590 tokens per second without guesses (1.270 M cycles per token), 640 - 820 with lookup guesses. Load 443 s |
| wafer-hw-002, long contexts (same artifact) | documents of 2,475 and 7,913 tokens with golden answers (50 tokens); logs of 8 K to 130 K tokens with four hidden codes at 3, 31, 64 and 93 % of the length (`tests/make_long_prompts.py`) | both documents equal golden in every token; **4 of 4 codes at 7,979 / 31,981 / 63,996 / 130,583 prompt tokens**; tokens and logits the same with and without guesses |
| gate on wafer-hw-002 | `tests/gate.py`, golden reads the wafer's own tokens | **passed: 1,536 tokens, 1,534 equal, 2 near ties (0.012 and 0.008 logits), 0 failures**; largest logit, wafer - golden: mean size 0.024, largest 2.4 at isolated positions where the model itself is sensitive (next row) |
| probe-hw-001 | h behind every region at nine positions, read by the host after a turn | every case twice the same bits. At the three positions with the largest logit differences h leaves golden gradually from region 1 on (0.1 %, 0.8 %, 12 %, 36 %); the emulation of the planned roundings makes the same error at one of them (cosine 0.94), so it is the model's sensitivity there; two more are being checked with random noise |
| region1-hw-004 | tree reduces with a FIFO in the cells, the norm PE gets one sum at a time | bit-exact; pass of 11 layers 193 k cycles (4 steps per turn; was 215 k): MLP block 10.0 k, attention 7.4 k |
| region1-hw-005 | the same with 16-bit sums inside a tile | bit-exact, 194.5 k: the products get faster, the decode slower. Not used |
| region1-hw-006 | FIFO at the roots too, the decode looks for an arrived packet between two steps | bit-exact, 198 k: attention 7.2 k, MLP 10.7 k. In this test (no pool) the cells are busy 80 % of the time, half of it decoding: what one block does not wait for, the next one does |
| serve-hw-001 | the chat service from start to stop (`tests/accept_on_cs3.py`) | 14 of 15 results right, the 15th with 71 of 72 checks right (`max_tokens`: the check itself was wrong and has been corrected): golden prompts through the API, conversations with everything cached, tool calls, cancelling, a 19 K-token document with three hidden codes, refusals |
| region1-hw-007 | new packing of the 5- and 6-bit tiles | bit-exact, 176 k (2 steps), 177 k (8 steps): MLP 9.1 k, attention 6.8 k |
| region1-hw-008 | 4b2d8a6: every descriptor of a cell's phase in registers before its values come, the mean read without a task | bit-exact, 148 k (was 176 k): MLP 7.9 k, attention 5.6 k. Values in to sums sent, medians: MLP A 1,538, B 1,298 (511 of them waiting for the down tile's decode), attention A 658, B 409; stream PE: totals to r_post 1,020 (the way to the norm PE and back included), then 132 to the block's end; mid PE: 576 from the MLP's sums to the packet, 89 for the attention's |
| region1-hw-009 | 74047aa: stream, norm and mid PE rewritten (descriptors known to the compiler, constants at fixed places), a faster decode, the down tile in two parts; the test can wait as long as a pool takes (`--pool`) | bit-exact. With a pool of 7,000 cycles a layer takes 12.0 k beside it (without one 13.0 k: then the decodes are what a phase waits for): MLP 6,860, attention 5,131. No product waits for a tile (values in to products 45 cycles everywhere). An MLP block: way of x' and the row reduce 2,135; A work 1,553; column reduce and packet 920; mid PE 528; B work 839; norm round trip 859 + 62 |
| region1-hw-010 | 4d425b8: segments that grow toward the root (section 5) | bit-exact against a new twin run (other order of sums), **11.4 k per layer** beside the pool: MLP 6,557, attention 4,808. Row reduce 209 cycles less, column reduce 37, norm round trip 36 |
| region1-hw-011 | 77d0a70: every block's input in two parts (an option that is not in this repository, section 4) | bit-exact; 11.4 k per layer beside the pool, as before: MLP 5,731 (6,557), attention 5,592 (4,808). The cells near the mid row wait 850 to 950 cycles until the sums of the first part have gone through. Not used |
| region1-hw-013 | 02a020e: only the MLP's input in two parts | bit-exact, 201.9 k with a pool of 7,000: no gain. A mean that left too late, r_post waiting for three sums it does not need, a tile decode under way when the activations came |
| region1-hw-014 | 0322da4: those three put right | bit-exact, 192.8 k; without a pool 176.3 k (whole inputs: 142.0 k) |
| region1-hw-015 | 35519af: the o tile not decoded in the pool's time | bit-exact, pools of 0 / 4,000 / 5,000 / 7,000 cycles: 170.0 / 172.8 / 174.1 / 194.1 k (an option that is not in this repository, section 4) |
| **wafer-hw-009** | 4d425b8 to bae2d65 (the same programs): the whole wafer with the cells, stream, norm and mid PEs of region1-hw-009 and the tapered region reduces; pools, drafter and driver as in wafer-hw-008. Link check: 982 classes, least stack 272 B, used 52 | 72 runs. Inside the build every run of a text gives the same bits; **all twelve texts give wafer-hw-008's tokens** (2,455 of them; the logits differ by 0.05 to 0.17 % in the median, because the sums run in another order); no wrong tag. A plain token takes 0.856 M cycles instead of 1.085 M: 16.5 k per layer. Table at the end |
| wafer-hw-003 | c54b68d: FIFO reduces, one sum of squares at a time, pools of 8beeba3 without time stamps (old packing) | all six texts equal golden in all 256 tokens, both documents too, four hidden codes everywhere; 635 tokens per second at 112 positions (1.183 M cycles), 590 at 8 K, 551 at 32 K, 511 at 64 K, 434 at 130 K. With another fill order of the pools the logits differ in the last digits (other order of the sums) and one near tie falls the other way. The logit at json token 47 differs by 7 to 10 % between three runs that differ only in rounding: the model's sensitivity, no device fault |
| wafer-hw-004 | 42406d7: the new packing of the tiles, the decode looks for arrived packets | tokens and logits bit-identical to wafer-hw-003 in all 24 runs; 667 tokens per second at 112 positions (1.124 M cycles per token), table below |
| draft-hw-001 | the production drafter alone (strips 1 to 4 with their gaps, attention PEs, feeders in place of the target), real weights | **bit-exact at the first attempt**, 7 passes, every sum, hidden vector and token; a pass with 3 new context positions takes 233 k / 293 k / 354 k cycles for blocks of 2 / 4 / 6 (172 k + 30 k per token of the block + 7.5 k per context position). A region needs about 245 k per position, so a block of 6 is about 110 k longer than what the anchor's way through region 0 hides |
| draft-hw-002 | the drafter with the norm factors folded into the row PEs' scales (branch draft2) | bit-exact; 3:6 327 k cycles (was 354 k), 1:6 312 k (was 339 k; the usual case since the driver feeds certain positions into the context at once) |
| **wafer-hw-006** | 7fa9645: **target and drafter on one wafer**, 48 runs: twelve texts plain, with lookup, with drafts, with both | tokens and logits the same in all 36 comparisons; golden as before. Drafts alone: 978 - 1,611 tokens per second on the six short texts (table), 1,105 at 130 K. With the lookup behind the drafts it is slower than drafts alone (396 - 818 on the short texts): up to 2,000 wrong guesses were fed, and those queue up before region 0, where the right token has to wait behind them. `csl/driver.csl` paces guesses since then |

Tokens per second of wafer-hw-006 (drafts: block of 6; in brackets right guesses per round):

| Text | Prompt | Plain | Lookup | Drafts |
|---|---:|---:|---:|---:|
| chat | 112 | 677 | 832 | **1,233** (1.7) |
| Chinese | 104 | 677 | 806 | **978** (1.0) |
| code | 129 | 676 | 737 | **1,369** (2.2) |
| JSON | 305 | 673 | 929 | **1,611** (3.3) |
| mathematics | 136 | 676 | 945 | **1,590** (3.1) |
| tool call | 744 | 664 | 734 | **1,333** (2.1) |
| document | 2,475 | 641 | 950 | 1,492 |
| document | 7,913 | 627 | 1,639 | 1,701 |
| log with codes | 7,979 | 627 | 837 | 1,469 |
| | 31,981 | 583 | 800 | 1,387 |
| | 63,996 | 537 | 713 | 1,294 |
| | 130,583 | 452 | 632 | 1,105 |
| draft-hw-003 | the drafter with the anchor's embedding in a reduce of its own | bit-exact; 1:6 305 k, 3:6 315 k cycles |
| **wafer-hw-007** | ad318c5: the drafter of draft-hw-002, guesses paced by region 0, context positions fed at once; 66 runs | all runs of a text bit-identical; golden as before. Table below. `lead` (how early before region 0 is free a guess goes in): 45 k and 60 k cycles differ by 1 %, 80 k costs 5 % |

**Tokens per second of wafer-hw-007** (256 new tokens, less for the documents; in brackets wafer-hw-006, guesses not paced):

| Text | Prompt | Plain | Lookup | Drafts | Drafts, then lookup |
|---|---:|---:|---:|---:|---:|
| chat | 112 | 676 | 861 (832) | 1,295 (1,233) | **1,339** (580) |
| Chinese | 104 | 677 | 833 (806) | 1,062 (978) | **1,121** (396) |
| code | 129 | 676 | 831 (737) | 1,422 (1,369) | **1,437** (635) |
| JSON | 305 | 672 | 1,115 (929) | 1,665 (1,611) | **1,904** (796) |
| mathematics | 136 | 675 | 1,073 (945) | 1,643 (1,590) | **1,843** (817) |
| tool call | 744 | 663 | 873 (734) | 1,391 (1,333) | **1,442** (805) |
| document | 2,475 | 641 | 1,576 (950) | 1,552 (1,492) | **1,777** (740) |
| document | 7,913 | 626 | 2,095 (1,639) | 1,738 (1,701) | **2,444** (1,838) |
| log with four codes | 7,979 | 626 | 1,089 (837) | 1,523 (1,469) | **1,668** (655) |
| | 31,981 | 583 | 1,108 (800) | 1,431 (1,387) | **1,627** (695) |
| | 63,996 | 537 | 979 (713) | 1,327 (1,294) | **1,516** (639) |
| | 130,583 | 452 | 803 (632) | 1,127 (1,105) | **1,259** (558) |

**wafer-hw-008** (9544bb1, 2026-12-04: the drafter of draft-hw-003 and the pools of pool2; layout byte-identical to the one that passed the link check, 978 classes, least stack 656 B). 48 runs. Tokens and logit bits equal wafer-hw-007 in
all 48 runs that both have (9,820 tokens); the six short texts equal golden in all 256 tokens, both documents in all 50; no result with a wrong tag. Means of the six short texts: plain 687 (673), lookup 951 (931), drafts 1,444 (1,413),
drafts with lookup **1,554** (1,515). Tokens per second, in brackets wafer-hw-007:

| Text | Prompt | Plain | Lookup | Drafts | Drafts, then lookup |
|---|---:|---:|---:|---:|---:|
| chat | 112 | 690 (676) | 878 | 1,325 | **1,385** (1,339) |
| Chinese | 104 | 690 (677) | 850 | 1,085 | **1,150** (1,121) |
| code | 129 | 689 (676) | 850 | 1,453 | **1,480** (1,437) |
| JSON | 305 | 686 (672) | 1,138 | 1,700 | **1,946** (1,904) |
| mathematics | 136 | 689 (675) | 1,094 | 1,677 | **1,884** (1,843) |
| tool call | 744 | 680 (663) | 894 | 1,426 | **1,478** (1,442) |
| document | 2,475 | 658 (641) | 1,617 | 1,592 | **1,824** (1,777) |
| document | 7,913 | 643 (626) | 2,153 | 1,785 | **2,512** (2,444) |
| log with four codes | 7,979 | 643 (626) | 1,119 | 1,564 | **1,714** (1,668) |
| | 31,981 | 593 (583) | 1,126 | 1,457 | **1,655** (1,627) |
| | 63,996 | 541 (537) | 990 | 1,345 | **1,539** (1,516) |
| | 130,583 | 459 (452) | 817 | 1,147 | **1,284** (1,259) |

**wafer-hw-009** (2026-12-22). Means of the six short texts: plain 872 (687), lookup 1,197 (951), drafts 1,754 (1,444), drafts with lookup **1,851** (1,554). With the shorter `lead` (section 8) **1,901**, and 1,491 instead of 1,403 at 130 K; the table is with the program's own. Tokens per second, in brackets wafer-hw-008:

| Text | Prompt | Plain | Lookup | Drafts | Drafts, then lookup |
|---|---:|---:|---:|---:|---:|
| chat | 112 | 876 (690) | 1,111 (878) | 1,613 (1,325) | **1,640** (1,385) |
| Chinese | 104 | 877 (690) | 1,078 (850) | 1,290 (1,085) | **1,333** (1,150) |
| code | 129 | 875 (689) | 1,072 (850) | 1,757 (1,453) | **1,747** (1,480) |
| JSON | 305 | 870 (686) | 1,427 (1,138) | 2,080 (1,700) | **2,339** (1,946) |
| mathematics | 136 | 875 (689) | 1,377 (1,094) | 2,053 (1,677) | **2,276** (1,884) |
| tool call | 744 | 860 (680) | 1,114 (894) | 1,730 (1,426) | **1,772** (1,478) |
| document | 2,475 | 825 (658) | 2,032 (1,617) | 1,935 (1,592) | **2,241** (1,824) |
| document | 7,913 | 802 (643) | 2,689 (2,153) | 2,158 (1,785) | **3,108** (2,512) |
| log with four codes | 7,979 | 802 (643) | 1,396 (1,119) | 1,885 (1,564) | **2,077** (1,714) |
| | 31,981 | 726 (593) | 1,380 (1,126) | 1,727 (1,457) | **1,974** (1,655) |
| | 63,996 | 650 (541) | 1,189 (990) | 1,574 (1,345) | **1,861** (1,539) |
| | 130,583 | 534 (459) | 929 (817) | 1,322 (1,147) | **1,403** (1,284) |

**wafer-hw-010** (2026-12-22): wafer-hw-009 with the scores of section 7 in vectors over the slots and the drafter's faster sums, compiled and packed from a clean checkout by the guide. 60 runs: in all 60 the tokens and logit bits of wafer-hw-009 for the same text, and the tokens of wafer-hw-008. Means of the
six short texts: plain 872, lookup 1,195, drafts 1,763, drafts with lookup 1,853, with the `lead` of 40,000 that the service uses **1,909**. Tokens per second:

| Text | Prompt | Plain | Lookup | Drafts | Drafts, then lookup | `lead` 40,000 |
|---|---:|---:|---:|---:|---:|---:|
| chat | 112 | 876 | 1,110 | 1,621 | 1,642 | **1,694** |
| Chinese | 104 | 876 | 1,077 | 1,294 | 1,334 | **1,412** |
| code | 129 | 875 | 1,071 | 1,767 | 1,749 | **1,791** |
| JSON | 305 | 870 | 1,426 | 2,091 | 2,341 | **2,406** |
| mathematics | 136 | 874 | 1,376 | 2,064 | 2,277 | **2,345** |
| tool call | 744 | 859 | 1,113 | 1,739 | 1,777 | **1,809** |
| document | 2,475 | 824 | 2,029 | 1,943 | 2,247 | **2,246** |
| document | 7,913 | 800 | 2,685 | 2,165 | 3,110 | **3,109** |
| log with four codes | 7,979 | 800 | 1,393 | 1,892 | 2,084 | **2,083** |
| | 31,981 | 725 | 1,379 | 1,735 | 1,978 | **1,991** |
| | 63,996 | 660 | 1,206 | 1,602 | 1,893 | **1,893** |
| | 130,583 | 543 | 946 | 1,347 | 1,430 | **1,517** |

Plain speed of the wafers without a drafter (749 MHz; cycles between two tokens and tokens per second without guesses, with lookup guesses in brackets; prompt speed of wafer-hw-004):

| Prompt | wafer-hw-002 | wafer-hw-003 | wafer-hw-004 | Prompt read at |
|---:|---:|---:|---:|---:|
| 112 | 1.270 M, 590 (726) | 1.183 M, 635 (780) | 1.124 M, **667** (821) | |
| 2,475 | 1.323 M, 566 (838) | 1.242 M, 603 (901) | 1.183 M, **633** (938) | |
| 7,979 | 1.350 M, 555 (739) | 1.269 M, 590 (790) | 1.210 M, **619** (826) | 3,000 tokens/s |
| 31,981 | 1.441 M, 520 (703) | 1.359 M, 551 (755) | 1.300 M, **576** (790) | 2,800 |
| 63,996 | 1.550 M, 483 (642) | 1.466 M, 511 (681) | 1.410 M, **531** (705) | 2,700 |
| 130,583 | 1.811 M, 414 (578) | 1.727 M, 434 (608) | 1.671 M, **448** (627) | 2,500 |
