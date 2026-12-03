# GPT-OSS-20B on one WSE-3: design

Interfaces, budgets and numerics of version 2, as built. Numbers are marked **measured** (with the run), **model**
(`models/gptoss20b/plan/cost_model.py`) or **estimate**. Paths without a directory are in `models/gptoss20b/`.

## 1. Rules (each one answers a problem of the Qwen3.8 engine: [adding a model](../../../docs/adding-a-model.md))

1. Every queue is bound once, at load. No run-time rebinding, no run-time route changes.
2. An expert is an index into a cell's memory, never a place on the wafer. Routes do not depend on the selection.
3. Layer, row and expert identity are run-time data. A compile parameter may depend only on a PE's *role*.
4. One program per role, one version per program.
5. Counters that live across tokens are reset per token or compared by wrap-safe difference.
6. Flow control is back-pressure on dedicated queues along a linear pipeline. A credit needs a written reason.
7. Bytes come from a link, cycles from a run, context from the floorplan.

## 2. Placement

The wafer has 755 x 1170 application PEs (memcpy takes the rest). Four regions, 2 x 2, run 6 consecutive layers each
(3 sliding-window + 3 full attention).

```
 one region (361 x 361)                        x = XC: stream column (hidden vector, 8 values per PE)
 +--------------+-+--------------+             y = YC: mid row (intermediates, 8 per PE and expert)
 |   cells      |s|    cells     |             (XC, YC): router PE (norm factor, top-4)
 |   180 x 180  |t|              |
 +--mid-row-----+R+--------------+             A phase: stream PEs multicast along rows, cells multiply, partial sums
 |              |r|              |                      reduce along columns to the mid row
 |              | |              |             B phase: mid PEs multicast along columns, partial sums reduce along
 +--------------+-+--------------+                      rows to the stream column
 | band row (361)                |
 | KV pool (361 x ~160)          |             the pool sits on the long axis, above the top regions and below
 +-------------------------------+             the bottom ones
```

Why this tiling (model): the token time is flat within 5 % for 2 to 8 regions, so the choice falls on memory, on the KV
pool and on the hand-off. 360 = 2880 / 8 gives cells exact 8 x 8 slices inside one MXFP4 block of 32 (no padding,
24 KB of weights per cell; 270 x 450 needs 31 KB). Four regions give a pool three full layers deep, which is what
sets the speed at long context. A hand-off to the region beside it runs on 360 rows in parallel.

Orientation: the hidden vector is on the *column*, so q, k and v appear on the mid *row* and leave vertically into a pool
adjacent along the wafer's long axis.

| Area | PEs | Holds |
|---|---:|---|
| 4 regions x 361 x 361 | 521 k | weights of 24 layers; region 0's cells also hold the embedding, region 3's the lm_head (8.9 KB per cell each) |
| 4 pools x 361 x 221 | 319 k | KV: 131,072 positions x 12 layers x 2 KB = 3.2 GB, plus the 12 window rings; 44 page rows |
| rest | ~43 k | 33 columns between the left and the right regions, margin |

The regions touch in the middle of the wafer, pools to the north and to the south (the top regions are the bottom ones mirrored).
Order: region 0 top left, 1 top right, 2 bottom right, 3 bottom left, so that the token goes from region 3 straight up to region 0.

## 3. Index maps

Cell (i, j): row i and column j count cells only (the stream column and the mid row hold none).

* stream PE i owns hidden 8i .. 8i+7; mid PE j owns intermediates 8j .. 8j+7 of every expert.
* A tile (gate/up) of expert e: inputs hidden 8i.. (8), outputs gate 8j.. then up 8j.. (16).
* B tile (down) of expert e: inputs intermediate 8j.. (8), outputs hidden 8i.. (8).
* One E8M0 exponent per output row and expert (the cell's inputs lie inside one block of 32).
* Attention A: the 360 mid PEs are 8 KV groups of 45 columns. A group's roles: q of head h, slice c (32 PEs; 16
  outputs each), k slice c (4), v slice c (4), 5 unused. Slice c of a 64-dim head = dims {8c..8c+7} and {32+8c..32+8c+7},
  so a RoPE pair (d, d+32) is always on one PE, and a cache column needs exactly one slice.
* Attention B (o_proj): mid PE (g, h, c) sends slice c of head (g, h); unused columns send zeros.

## 4. Formats and numerics

The program's 16-bit format is f16. Reasons: the MXFP4 expansion lands exactly in f16 (probe P1), and `@fmachs`
(f16 x f16 + f32) is the only fast multiply-add.

| Value | Where | Format | Against the official BF16 chain |
|---|---|---|---|
| expert weights | cell | 4-bit codes, expanded to f16 = value 2^-14, exact | same weights |
| attention, router weights | cell, stream PE | f16 = value 2^k per tensor, exact (E2: 0 inexact of 639 M) | same weights |
| embedding, lm_head | vocabulary block | f16 2^k; 77 + 1 of 1.16 G values differ by < 1e-12 of the maximum (E2) | same |
| hidden vector h | stream PE | f32 | more precise (official rounds to BF16 after every add) |
| input of a matrix product | fabric | f16(h * scale * 2^-6), **not** multiplied by the norm factor; 2^6 goes into that factor | 11 bits against 8 |
| norm factor r | router PE -> mid PEs | f32, multiplies the sums ("folded norm"); parallel to the A phase | order changed, same formula |
| partial sums, q k v sums | fabric | f32 | same |
| q, k after RoPE, v, KV cache | pool | f16 | 11 bits against 8, "KV in full precision" |
| softmax | pool | scores and exp in f32, weights f16 | |
| activation * expert weight | fabric | f16 | |

The chain must be at least as close to the exact f32 model ("golden") as the official BF16 chain is. That is tested, not assumed
(`experiments/E1-numerics`, results in its README): the engine chain is about 5 times closer. The official chain itself picks
another expert set than golden in 3.8 % of its routings, so agreement with it cannot be the yardstick; golden is. The gate
for tokens stays the accepted one (tie-aware, or runner-up within 0.5 logits), against golden. In the router the lower expert id
wins exact ties.

The 2^-6 is needed: the first token of every text carries an activation of 152,744 (channel 172, layers 7-17) and the final
norm's input reaches 180,105; f16 ends at 65,504 (`experiments/E1-numerics/ranges.py`, 4,111 positions). It leaves a
factor 23 above the largest value seen. An overflow would show as a non-finite hidden vector (the check at the token loop).

Exponents: gate/up spans <= 13 within a layer and down <= 16 (E2). A layer keeps a base s0 per matrix; gate/up stores
4 bits k = s - s0, down 8 bits. The constant 2^(s0 - 113) (E8M0 bias 127, f16 tile factor 2^-14) is folded into the factor
applied by the mid PE or the stream PE.

## 5. One MoE block

```
stream PE   x = f16(h s);  partial = [sum h^2, R x] (33 f32);  send x along the row
router PE   column reduce of the partials -> r = rsqrt(ss / 2880 + eps);  z = (R x) r + b;  top-4 ids, p = softmax
            -> ids (1 word), then p (4 f32) to the stream column;  r and ids, then p to the mid row
stream PE   forwards ids along its row (second part of the x packet: one 5-word receive at the cells)
cell        expand the 4 selected gate/up tiles; 8 products of 64 rows; add the exponents; column reduce (64 f32)
mid PE      sums r + bias; SwiGLU; times p_e; f16 -> 16 words along the column
cell        (down tile expanded while the column reduce runs) 32 products of 8 rows; row reduce (8 f32)
stream PE   h += sums 2^(..) + sum_e p_e bias_e
```

Attention block: the same two phases with 4-word packets, 16 f32 sums per mid PE and no experts; between the phases the
mid PEs exchange with the pool (section 6).

Cells never branch on what is selected, only on the block kind (even block: attention; odd: MoE).

## 6. Attention and the KV pool

Window and full layers share one program and one pool. Per token and KV group g (8 query heads, one K and V head of 64
dims): s[u][h] = q_h . k_u / 8 over the visible positions u, p = softmax over them and the head's sink logit,
o_h = sum_u p[u][h] v_u.

**Band row** (one PE per mid PE, next to the region). A group has 45 columns; slice group c = 0..3 is ten of them, in the order
q0 .. q7, k, v; five are spare. A band PE takes [r, 16 sums] from its mid PE (link down), forms sums r c + bias, rotates
(q, k), rounds to f16, and the ten PEs chain their 8-word segments into one packet [v | k | q7 .. q0] (each PE sends its
own words, then passes the upstream ones on). The v PE injects the packet into the pool.

**Page** = 5 PEs in a column: cache PE slice 0, slice 1, softmax PE, slice 2, slice 3. 45 pages side by side make a *page row*; a group
has 44 page rows (220 PE rows), 1,980 pages, so 131,072 positions need up to 69 slots per page (64 B per slot, layer and cache
PE: 13.2 KB for three full layers).

| Step | Where | What |
|---|---|---|
| 1 | packet tree, one color per slice | trunk column down the pool, every row of that slice branches off it; routers only |
| 2 | owner page | writes k, v into its slot |
| 3 | cache PE | S[j][h] = sum_i K[j][i] q[i][h]: for each filled slot j 16 `@fmachs` over the 8 heads |
| 4 | page column | the 4 partial scores meet at the softmax PE (two arms) |
| 5 | softmax PE | y = (s/8 - sink) log2 e; k[h] = rne(max over the page's slots); p' = 2^(y - k), as f16; l[h] = 2^k sum p' |
| 6 | page column | k and p' to the 4 cache PEs |
| 7 | cache PE | acc[i][h] = sum_j V[j][i] p'[j][h], then times 2^k[h] (an integer add to the exponent) |
| 8 | page row | row reduce of acc (128 f32) and of l (8) to the slice's root column |
| 9 | root columns | chain over the active page rows to the band; the last link is a router multicast over the slice's q PEs |
| 10 | band PE | o = acc / (l + 2^30), f16, 8 words to the mid PE (link up), which sends them as the B packet |

**No maximum exchange.** The sink is in every softmax, so 2^((s - sink) log2 e) is a common scale for all pages without any
communication; a page only factors its own power of two out to keep the weights in f16. In this scale the sink's weight is 2^30, and the f32 sums
hold scores up to about 62 nats above the sink. The largest seen is 46 (in a 64,000-token prompt; 33 in short ones). This removes a reduce, a
broadcast, three colors and ~600 cycles per layer. A band PE counts steps whose sum of weights comes near the end of the range (`stats[4]`; the host
reads the count: none so far).

**Chunks.** A page's filled slots are cut into chunks (`csl/chunks.csl`: one up to 6 slots, two up to 32, then 16 slots each). The cache PEs send the scores of
a chunk and go on with the next one's while the softmax PE turns the first into weights; the values are added in the same way. Every chunk has its own
power of two. Without chunks the three stages of a page waited for each other: 386 cycles per slot; with them 321 at 20 slots and 262 at 38 (simulator).

**Who takes part in a step** depends only on t, which every pool PE counts. Positions fill *segments*, each a range of page rows
times a number of slots, breadth first inside a segment: first the near rows (short contexts stay near the region), then the
whole pool. Window layers use the same pages as a ring of 135 positions on the 3 nearest page rows; the 128 newest are visible (7 spare ones, see section 6d). Page rows beyond the last active
one read the packet and wait for the next.

**Colors on a pool PE**: packet trees 4, page scores 2, page weights 1, row reduce 4, root chains 2 = 13. **Input queues**
of the busiest PE (a cache PE in a root column): packet, scores, weights, row reduce 2, chain = 6.

## 6b. Embedding and vocabulary head: two more block kinds, no extra area

The cells have room (15 KB of stack room with six layers), and both tables fit the collectives that exist:

* **Embedding ('e', first block of region 0).** Cell (i, j) holds 8 hidden values (stream PE i) of 559 tokens (column j), f16 2^k. The router PE
  sends the token id on the mid row; the mid PE whose column owns it multicasts the slot down its column, the others "none"; every cell puts
  its 8 values or zeros into the B phase's row reduce. The stream PEs receive the token's row. Cost (model): ~2.0 k cycles.
* **Head ('h', last block of region 3).** An A phase with 559 outputs per column: cell (i, j) multiplies its 8 inputs with 559 tokens'
  weights, the column reduce delivers 559 logits to mid PE j. The norm factor is not needed for an argmax (it is positive and common).
  Argmax: each mid PE folds its 559 logits to a maximum and keeps the fold's levels; the maximum is reduced along the mid row to the router PE,
  which multicasts it back; the PE (or PEs) holding it answer with 2^24 - id, reduced with max again, so the lowest id wins a tie. Cost
  (model): ~7.5 k cycles, of which the products are 2.4 k and the 559-value reduce 2.0 k.

## 7. Resources per role

| Role | PEs per region | Input queues (6) | Memory (48 KB) |
|---|---:|---|---|
| cell | 129,600 | A.mcast, A.reduce 2, B.mcast, B.reduce 2 = **6** | 24.6 KB weights, in regions 0 and 3 also 8.9 KB of the embedding or the head; 4.0 KB of stack room left there (measured) |
| stream PE | 360 | B.reduce 2, norm 1 or 2, router record, hand-off in = 5 or **6** | small |
| mid PE | 360 | A.reduce 2, router record, pool link = 4 | biases 12 KB, SwiGLU table ~10 KB |
| router PE | 1 | norm 2, in region 0 token, lookup; in region 3 max 2, back word | prompt and log buffers 32 KB in region 0, 3.8 KB of stack room left (measured) |
| band, cache, softmax PE | | section 6 | cache PE 13 KB of KV, 18.7 KB of stack room left (measured) |

Region colors: A.mcast 1, A.reduce 4, B.mcast 1, B.reduce 4 = 10. The norm reduce and the router record run on the stream
column and the mid row, where the cell lines of the other axis do not exist, and reuse their colors. Crossing the cells:
pool link 2, hand-off 1. Total 13 of 20.

## 6c. Regions in a ring, and the token loop

Regions 0 and 1 (top) are mirrored north-south, so that row 0 of all four lies at the seam in the middle of the wafer and the pools lie
at the outer edges. Hand-offs are 8 f32 per stream PE, every stream PE to the one with the same index in the next region, routers only:

| Hop | Path | Longest |
|---|---|---|
| 0 -> 1, 2 -> 3 | along the stream PE's own row, all rows in parallel, 1 color | 361 hops |
| 1 -> 2 | out along the row to a column of its own, over the seam, back along the mirrored row; the paths nest, 2 colors share the columns | ~900 hops |
| token 3 -> 0 | router PE to router PE, straight up the stream column, 1 color | ~360 hops |

`gen/wafer.py` verifies every path as a list of PEs and writes it as loops; `tests/check_wafer.py` executes the loops and compares them with
the lists (425,909 routes).

**Token loop.** Region 0's router PE holds the prompt and drives: token k of a turn is prompt[k], later the result of position k - 1. A
prompt token goes in as soon as region 0 is free, so a prompt runs through the four regions as a pipeline (back-pressure only, no
scheduling). The host writes the prompt, launches once, and polls a counter; it is not in the loop. A turn's last token is not fed.
Prompts longer than the buffer (4,096 tokens) are split by the host into turns of one dropped token each, which needs nothing on the device.

## 6d. Guesses, and going back

A token's result comes back after four regions, and three of the four regions are idle while it is under way. So the driver feeds up to two
guesses behind every token, and a third if the last guess that came back was right. A wrong one only passes through regions that had nothing to do.
The output does not depend on them.

* **Where guesses come from.** A column of 66 PEs beside region 0's pool (`csl/lookup.csl`) keeps the conversation's tokens, 2,048 each. For every token
  fed the driver asks: where did the last three (or two, or one) tokens occur before, most recently, and what followed? Every PE scans its part, the
  answers run up the column and the best one wins. No drafter model, nothing learned from other text.
* **Going back.** If a result differs from the guess fed in its place, the positions fed from there on are wrong. The next token goes in with the number
  of positions to go back. This word travels with the token: from router PE to router PE beside the hand-offs, in the records of the attention
  blocks to the mid PEs, down the links to the band PEs, and as the last word of the query packets to the cache PEs. Band and cache PEs go back
  before they use the position. The wrong keys and values stay where they are: the right token's overwrite them, and positions beyond the newest
  are never read (full layers count slots from the position; window layers have 7 positions more than the window).
* **Remembering a position.** `f_init(2)` makes every pool PE keep the position and the window layers' slots, `f_init(3)` goes back to it. Chat formats
  drop the model's reasoning from the history, so the service remembers the position before the answer and the next turn feeds only the final answer
  and the new message (`framework/serve/session.py`).

* **No head where no result is needed.** Prompt positions before the last leave out the vocabulary head (a bit in the same word, passed on in the last
  MoE block's record of region 3), so region 3 takes as long as the others and a prompt runs through at their pace.

## 8. Measured

Speed, start-up and quality of the whole model: [results](results.md). The steps before it, on CS-3:

* `moe-region-hw-001` (360 x 360 cells, layers 0-5): 7,130 cycles per MoE block (cell A 1,010, cell B 302, router to ids 767, mid PE 655), bit-exact
  against the emulator. 605 PE programs, 2 minutes of cluster compile.
* `region-hw-002` (layers 0-5 with attention, 32 page rows, a real transcript): bit-exact, every block 7.1-7.2 k cycles at short context, six layers 85.8 k.
