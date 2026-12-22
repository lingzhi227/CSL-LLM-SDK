# Gemma 4 26B-A4B on one CS-3: design

The whole model runs on one wafer: all 30 layers, embedding, vocabulary head, KV cache and token loop. The host writes a prompt and reads tokens; it is not in the loop.
Text only, greedy decoding, up to 131,508 positions.

PEs are named by role; every role is one CSL program (`csl/`). Every program has a twin in numpy (`ref/`) that does the same operations in the same order, so the device is compared bit for bit.

## 1. The model

`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized`, the official checkpoint trained for 4-bit weights.

| | |
|---|---|
| layers | 30, hidden size 2,816. Layers 5, 11, 17, 23, 29 attend to everything, the other 25 to the last 1,024 positions |
| attention, window layers | 16 query heads of 256 dims, 8 KV heads; rotary embedding on all dims |
| attention, full layers | 16 query heads of 512 dims, 2 KV heads; K and V are one projection; a quarter of the dims rotate |
| feed-forward | a dense MLP (2,112) **and** a mixture of 128 experts (704 each, 8 chosen per token), added after a norm of each |
| vocabulary | 262,144, embedding and head share one table |

Facts of the checkpoint that the design rests on (checked on all of it, `experiments/E0-grid`, `tools/convert.py`):

* Every quantized weight is exactly a 4-bit integer times a step; one step for 32 neighbouring inputs of a row. The published BF16 numbers are these products, rounded. The converter finds the
  integers and steps and verifies every weight.
* `q_norm`, `k_norm` and `router.scale` are one number per layer. With the norms of q and k this bounds every attention score by 32, so no maximum has to be exchanged before the softmax.

## 2. The wafer

```
            slot column 0    1     2     3     strip
 slot row 0     r4        r3    r1    r0      |  47 columns:
          1     r5 f      r6    r2 f  r14 pool|  embedding + head (44), pick column with
          2     r5 pool   r7    r2 pool r14 f |  the driver, merge column; rows 339-467:
          3     r8 f      r9    r11 pool r13  |  the drafter's array instead (section 13)
          4     r8 pool   r10   r11 f r12     |
```

* A **region** holds two layers: 176 x 176 cells, a column of stream PEs in the middle, a row of mid PEs in the middle, the router PE where they cross. Below it: the band row and the window pool
  (56 rows). Together 177 x 234 PEs, a **slot**. The wafer takes 4 x 5 of them.
* Regions 2, 5, 8, 11 and 14 hold a full-attention layer; its KV pool takes a second slot. 15 regions and 5 such pools fill the 20 slots.
* 47 columns are left beside the slots, a strip of 47 x 1,170 PEs. The first and the last region are next to it.
* Slot rows are mirrored in turn, so that regions face each other across a border and hand-offs stay short (`plan/floorplan_search.py` chose the path).

One token is in one region at a time, so 15 tokens can be under way. That makes prompts fast and guesses free (section 8).

Why 176 x 176 and two layers: a block's time is mostly fixed costs (starting tasks, crossing the region), so larger regions with more layers each are not much faster per layer, and smaller ones cross
the wafer too often. `plan/cost_model.py` compares the shapes; the fixed costs it assumes are measured ones.

## 3. What a cell holds

Cell (row i, column j) holds the part of every matrix of its region that meets hidden values 16 i .. 16 i + 15 and channels 4 j .. 4 j + 3 (feed-forward) or the column's slice of the attention heads.
All matrices are cut into two kinds of slices (`csl/slices.csl`):

* **A slice** (gate, up, q, k, v): 16 inputs x 8 outputs, 32 words of codes and 8 steps.
* **B slice** (down, o): 8 inputs x 8 outputs, 16 words of codes and 8 steps. Two neighbouring columns get the same 8 channels, and each computes 8 of the row's 16 outputs: half the steps to store.

An expert is an index into this memory. Routes, lengths and order are the same for every token. The dense MLP is three more slices that are always chosen (2,112 = 3 x 704). Work goes in batches of four
slices: one dense batch (the fourth is a filler whose activations are zeroed) and two batches of experts.

A cell of a region with a full layer has 36.3 KB of weights and 560 bytes left for the stack (`tools/build.sh --link`). `tools/cell_size.sh` measures the cells alone in a minute and belongs before every change of the cell.

## 4. Numbers

Weights stay exactly what the checkpoint defines, code x step. (The wafer does not round them to BF16 again; the published numbers are the rounded ones.)

| | |
|---|---|
| residual stream, sums, norms, scores | f32 |
| what travels along rows and columns into the cells | f16 |
| A weights | the code as a *subnormal* f16, (code + 8) 2^-20, f32 sums of exact products, then the step (times 2^20). The sums start at -8 2^-20 sum(x) |
| B weights | f16(code x step), exact products, f32 sums |
| K, V | f16 |
| norms | the factor of q, k, v is applied after the products: a norm is a sum over the whole vector, its factor one number per vector, and everything up to the softmax is linear in it |
| GELU | x P(x), P from a table of 8,192 entries |
| 2^x in both softmaxes and in the router | exponent bits and a degree-3 polynomial, 7.5e-5 relative; the results travel as f16 |

`experiments/E1-numerics` compares this arithmetic with the exact f32 model and with the official BF16 chain on 3,576 positions: 9 tokens differ from the exact model (0.25 %), the official chain differs in
22 (0.62 %).

## 5. A region

A block is a relay between rows and columns. Sums run along a line to a root in its middle through a two-level tree; packets run from the middle to both ends through the routers.

```
 stream PE --x--> row of cells --sums--> mid PEs --activations--> columns of cells --totals--> stream PE
```

**Feed-forward block**, as the PEs see it. The five norms around it cost two round trips to the router PE, not five:

1. Stream PEs send [h | a] along their rows (a: the attention block's output before its norm) and the sums [o^2, h^2, h a, a^2] to the router PE.
2. The 32 router columns compute R h and R a, 4 experts each. The router PE sends back r_pa, the factor of a's norm; the mid PEs of these columns make the logits z = R h + r_pa R a and send them to the
   router PE. (A control wavelet behind each PE's 4 words turns its router to pass the outer PEs' on, so 64 words per side arrive at one per cycle.)
3. The stream PEs add r_pa a to h and send the inputs of the dense MLP and of the experts. The cells start on the dense batch.
4. The router PE picks the 8 largest logits (a tournament, `csl/top8.csl`) and sends the ids four at a time, so the cells start before the second four are known.
5. Three batches run through the cells and mid PEs, overlapped: 32 sums up a column, activations in the mid PE, 32 f16 down the column, products for the row.
6. The totals of dense and experts arrive at the stream PEs. A second round trip of five sums gives (cu, cv): both post norms and the norm of their sum in two factors.

**Attention block:** x along the rows; q, k and v of one slice per column come up to the mid PE, which passes them down to the band PE (section 6) while they are still being summed; the result comes back
the same way and becomes the column's packet.

**The tag.** A word that says which position this is travels with the hidden vector from region to region, from the router PE to the mid row, down the links and with the queries into the pools. Caches
compute page and slot from it. Going back after a wrong guess needs nothing else.

## 6. KV cache

The band row has one PE per column. It rotates q and k (cos and sin of the next position are computed ahead), converts to f16 and sends the packet to its whole pool column; the sums of squares go to the
norm root, whose factors reach the softmax PEs separately.

**Window pool.** A KV head has 22 columns: 16 slices of 16 dims, the softmax column in their middle, 5 spare. A row is a page of 19 positions; 56 pages make a ring of 1,064, 40 more than the window, so
positions fed on a wrong guess overwrite nothing that is needed. Every page scores all its slots, the softmax PE hides those that may not be seen, and each page's contribution goes up a tree with an
exponent of its own.

**Full pool.** A KV head has 88 columns: 64 slices of 8 dims and a softmax column. 234 pages of 562 slots: 131,508 positions. Position t is on page t mod 234, so short contexts use all pages evenly. The slots
of a page are worked on in chunks of at most 32; scores of a chunk leave while the next are computed, and the softmax PE overlaps with both.

**Softmax without a maximum.** A page computes e = 2^y for its slots (|y| <= 46.3), their sum l, and sends the weights e FV 2^(PS - k), k the exponent of l. The cache PEs scale their sums back by 2^k. The band
(window) or the first pool row (full) divides by the sum of all l.

## 7. Hand-offs

Stream PE i of a region sends its 16 values to stream PE i of the next one, through routers only. Between neighbours in a slot row the way is the PE's own row. Over a border between slot rows each row
goes out to a column of its own, across, and back along the mirrored row; the ways lie inside each other, so one color is enough (`gen/wafer.py`). 14 hand-offs, 5,990 hops in all.

**Load time.** cslc makes one image per combination of program, parameters and *routes* of a PE, and the CS-3 loads about a thousand images per minute. The cells alone need 2,304 combinations; the
hand-offs cross them in 79 different ways and make 18,601 of them, 22,022 images for the wafer, 23 minutes. Placing the regions of one kind in one loop saved only 1,300. What would help is to set the
hand-offs' routes at run time, which needs code in the cells, and there is no room for it (section 3).

## 8. The vocabulary strip and the token loop

* **Table.** 44 columns x 1,039 rows of PEs (`csl/table.csl`), each with 64 hidden values of 253 tokens as f16 and 24 values of the same tokens of the drafter's own head as 4-bit integers. The other rows
  of the strip: the drafter's array with its lanes (129, section 13), the head's root row, the driver's row.
* **Embedding.** The driver sends [token and flags, tag] to all of them. The row that holds the token puts its values into a reduce along every column (the others put zeros); the sums, times 53, go to the
  first region's stream PEs on four lanes per column, and on a fifth to the drafter's array if the flags say so.
* **Head.** The last region's stream PEs send f16(h w_norm); the merge column joins four of them to a packet of 64 values per column. In the head's root row (`csl/hroot.csl`) these packets meet the drafter's.
  Its last PE decides which goes first, tells the row and the driver, and the packet goes to all rows with a first word that says whose it is. Each PE makes 253 partial logits, a row reduce adds them, the
  pick column finds the largest. The last norm's factor and the soft cap do not change which is largest. The target's packets also go to the drafter's array.
* **Driver** (`csl/driver.csl`). Holds the prompt, feeds, counts results, writes the log, stops at a stop token. Prompts longer than 4,096 tokens go in as several turns.
* **Guesses.** A result comes back after 15 regions, and 14 of them are idle meanwhile. So the driver feeds the drafter's guesses as they come. A right guess saves a whole round; a wrong one only passes
  through regions that had nothing to do. A chain of guesses starts from every known token whose successor was not guessed; when a result differs from the guess fed in its place, the positions behind it are
  taken back and what is under way for them is ignored. The output does not depend on guesses.
* **Remembering a position.** `f_init(2)` keeps a copy of the window pools and the driver's position, `f_init(3)` goes back. Chat formats drop the model's reasoning from the history; the service goes back to the
  question and feeds only the answer.

## 9. Results

Speed and the gate: [results](results.md), from the run records in `evidence/`.

## 10. How correctness is checked

1. **One PE** (`tests/micro`, `framework/tools/sim.py micro NAME --model models/gemma4`): a kernel against numpy, in seconds, with its cycles. The way to tune.
2. **A pool, a region, a small wafer** in the simulator (`framework/tools/sim.py run` with `tests/test_pool.py`, `test_fpool.py`, `test_region.py`, `test_strip.py`, `test_loop.py`): bit for bit against the twins, with real
   weights (corners of the tensors).
3. **The link** (`tools/build.sh --link`, i.e. `framework/tools/mini_link.py`): every program class of the production size and every descriptor stride with the real parameters, a few minutes.
4. **A full-size region** on the CS-3 (`tests/run_region.py`): real weights and text, cycles of every stage.
5. **The wafer** (`tests/run_wafer.py`) and the **token gate** (`tests/gate.py`): the exact f32 model reads the wafer's own tokens. A token passes if it is the exact model's choice, or its second choice at most
   0.5 logits behind.

## 11. What cost time

[Lessons](lessons.md).

## 12. What would make it faster

* **The full pool in long contexts.** Per chunk of 32 slots its softmax PE works 4,100 cycles and its cache PEs 3,900, so only both together can get faster. Measured on one PE: the two kernels of the cache PE
  take 2,285 cycles instead of 3,233 if they sum 8 products (scores) and a chunk's products (values) in f16; the error of a step against float64 grows from 5e-4 to 1.2e-3, still below the rounding of the
  official BF16 arithmetic. The softmax PE would need its polynomial in f16 too. Together about a quarter of the pool's time: 10 % more tokens per second at 130,000 tokens, 3 % at 32,000. Chunks of 64 slots
  gain 3 % of the pool's time only.
* **The way from the drafter to its next step.** Between two guesses the wafer needs 62,400 cycles; the array alone needs 48,732 from its first sums to its last. The rest is the way to the vocabulary and
  back: HEAD's lanes, a multicast over 1,170 rows, the product with the drafter's own head (3,300 cycles in the simulator), the row reduce, the tournament of the pick column (up to 4,800 cycles from a PE's
  logits to the driver's result), the id and its embedding. In the replay, 4,000 cycles fewer per guess are 2 to 3 % more tokens per second.
* **The full layer of the drafter** is the longest single part of its step (a hidden PE waits about 10,900 cycles for it), because one PE per column makes the softmax weights of both arms.
* **Load time**: section 7.

## 13. Version 2: the drafter

Google publishes a drafter for this checkpoint (`gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant`, Apache 2.0): 4 layers of 1,024 values, feed-forward blocks of 8,192, three layers with window attention and
one with full attention. It has no keys and values of its own; its queries read those of the target's last window layer (28) and last full layer (29), which are both in region 14. Inputs of a step: the
embedding of a token and a hidden vector (the target's behind its last norm, or in a chain of guesses the drafter's own). `ref/drafter.py` is the exact model, `experiments/E2-drafter` has the measurements (`results/chains.json`: how many guesses are right, per text).

**What it brings.** On 29 texts its first guess is right in 90 % of the cases, and 6.3 guesses in a row on average (chains of 20). Replaying the token loop with its guesses (`experiments/E2-drafter/speed.py`, which reproduces
version 1's nine measured speeds to 0.2 %) gives 2 to 3 times version 1's speed. From the same measurements:

* A guess never changes the output, so the drafter's arithmetic only has to be good, not exact: f16 sums cost no right guesses.
* It sees the last 1,024 positions in all four layers. More would only help the full layer in very long contexts (at 32,000 tokens 4.3 right guesses in a row instead of 3.0 with 16,384 positions).
* Version 1's guesses, a lookup in the conversation, add nothing beside the drafter: their column is gone.
* The target's vocabulary table cannot choose the guesses. Even the best linear map from the drafter's output to the table (trained, `fit.py`) is right in 85 % instead of 90 %, and in Chinese half as often. The
  drafter's own head is needed: 4 bits per weight, in the table PEs beside the target's f16 rows.

**The array** (`gen/drafter.py`, `csl/d*.csl`): 64 x 128 cells, a column of relay PEs and a row of hidden PEs through them, the root where they cross. It lies beside region 14's pool: 20 columns of the idle part
of the slot, the relay column, and the 44 table columns of the strip, whose rows are as many vocabulary rows less.

| PE | holds | does |
|---|---|---|
| cell | 16 hidden values x 64 channels of every matrix, 4 bits per weight (13 KB); 16 positions of K and V for each kind of layer | products in f16, scores and sums of values |
| relay, one per row | a row's part of the queries (32 or 64), 64 channels | rotates q, divides by the softmax's l, gelu(gate) up; sends the row its packets; lanes of 64 values for embedding, hidden vector, head |
| hidden, one per column | 16 values of x, the norms' weights | norms, residual sums, softmax of the full layer |
| root | the sum of the squares of x | the norms' factors; announces steps to the relays |

* A step is a sequence of alternating matrices: x goes down a column, sums run along the rows to the relay; the relay's packet goes along the row, sums run down the columns to the hidden PE. The cells know the
  order.
* **Unpacking.** A long vector operation of a cell slows down a sum that passes through it, and delays the step if the next packet comes meanwhile. Three things keep it off the critical path. The matrices for
  which there is room lie in the cells as f16 numbers (the window layers' Q, O and DN, the full layer's O). Those with inputs from the column are only masked, not converted: a code + 8 masked out of its word is
  a tiny f16 number already, as in the table PEs below. And a cell unpacks only when its part of a sum is over, for as long as the PE at the sum's end needs for it (`GAP_ROW`, `GAP_COLUMN`, `GAP_FULL` in
  `csl/dcell.csl`). A step whose matrices are all unpacked before is 3 % faster, no more.
* **Sums** (`csl/dsum.csl`). f16, two in a word; f32 for scores and values. The two streams of a segment's leader are joined by a small hardware FIFO instead of a task, so a leader that computes does not hold
  up its line.
* **Scales.** An f16 ends at 65,504, and the hidden PEs square the columns' sums. Single values of the real sums are up to 24 times their rms, so the packed matrices are scaled for sums of
  rms 1/8 (`host/drafter.py`, `Weights`); the norms behind them take the scale out again, and it costs no cycle. The largest sum of squares is then 2,000.
* **Norms in one round trip.** The hidden PEs send [sum o o, sum x wo, sum wo wo]. The root keeps the sum of x x from round to round itself, so it knows both rms(o) and rms(x + f wo) and sends both factors
  back. Meanwhile the hidden PEs do all that does not need the factors.
* **Attention.** A KV head of the window layers is 16 rows: a segment of the column's reduce tree, whose leader makes the softmax weights of its column's positions. A KV head of the full layer is an arm of the
  column; the hidden PE makes the weights of both. Every column makes weights relative to its own sum l; the relay sums l over the columns.
* **Keys and values.** Position t lies in column t mod 64. The last page rows of region 14's two pools send k, v and their factors of every position to the relay column; each relay takes its row's part.
  A step hides the slot that a column's next position will take, so a position written by a wrong guess is never seen.

**Its way in and out** (`gen/strip.py`, `gen/wafer.py`)

* **Lanes.** Column c of the strip is lane c: the embedding turns west in the array's row c, the target's hidden vector in the c-th row from below, HEAD's output takes the same way back. HEAD is a unit matrix that
  brings values 24 c .. 24 c + 23 to column c.
* **The drafter's own head in the table PEs.** A code + 8 lies in 4 bits; masked out of its word it is an f16 subnormal, (code + 8) 2^-20 or 2^-24, with which the PE multiplies directly. The 8s are taken out at the
  end, and each token's sums get their steps. So nothing is unpacked.
* **When a chain starts** the drafter needs the target's vector from which the token was chosen. A relay keeps the last eight and the id word says which. If that one is still on its way the relay waits for it.
* **Trains of keys and values** (`csl/tap.csl`). The last page row of each of region 14's two pools sends the position's k, v and factors east on a color whose routers are rings of two positions: first pass the words from
  the west, then the PE's own; its control wavelet turns its own router back and the next one's on. Nothing has to be reset between positions. (The first version let the PEs' own words go first and reset the
  routers when the next position came. The PE to the west can be earlier with that position, and its words then meet a router that has not been reset.)
* The two trains reach the relay column from its two ends. Every relay hears them whole and keeps its row's part (`host/drafter.py`, `places`).

**Measured** (749 MHz)

| | first program with the drafter | now (`walk-version-2`) |
|---|---:|---:|
| a step of the array, first sums to last, cycles | 67,629 | 48,732 (`drafter-hw-006`) |
| from one token to the next when guesses are right (median: JSON, code, mathematics), cycles | 83,300 | 62,400 |
| tokens per second, JSON / code / mathematics | 5,438 / 4,633 / 5,228 | 6,253 / 5,343 / 6,022 |
| tokens per second after 130,000 tokens | 2,096 | 2,116 |

* Both programs give version 1's tokens in all 23 runs, 5,763 tokens.
* The gain is smaller where guesses fail (Chinese, the travel question) and at 130,000 tokens, where the regions with full attention take 108,600 cycles and set the pace, not the drafter.
* Error of the array's hidden values against the exact drafter: 0.09 to 0.35 % (`evidence/drafter-hw-006`).
