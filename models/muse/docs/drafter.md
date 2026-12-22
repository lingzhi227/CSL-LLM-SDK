# The DFlash drafter on the wafer: design of record

Part of `docs/design.md` (section 9). Built as described here. The drafter alone is bit-exact on the CS-3 (section 8b); in the whole wafer (wafer-hw-006 and 007, design.md) tokens and logits are the same with and without it.

## 1. What it does

After a round the driver knows the next token of the text, the *anchor*, at position P0. The anchor goes into region 0 at once. While region 0 works on it, the drafter makes a block of P tokens [anchor, mask, mask, ..]
in one pass of five layers and returns P - 1 drafts, for the positions P0 + 1 .. P0 + P - 1. They are fed behind the anchor through the mechanism that exists for lookup guesses. The output does not depend on them.

* A pass with a block of 6 takes 305 to 333 k cycles (section 8b), 60 to 90 k more than a region needs for one position (about 245 k): the anchor's way through region 0 hides most of it.
* A round costs T + a d (T: one position through all regions, d: one region, a: right drafts; design.md section 8). Measured on six short texts (wafer-hw-007, the drafter of draft-hw-002): 1,062 to 1,665 tokens per second with drafts alone,
  1,121 to 1,904 with the lookup behind them, 663 to 677 without guesses.
* The drafter's answers are guesses: every simplification is allowed that costs little acceptance (section 8: measured before it is used). Its arithmetic still has a bit-exact twin, because that is how faults are found.

## 2. The model (ref/dflash.py is the reference)

5 layers, hidden 6,656, MLP 19,968 (silu(gate) up, down), 32 query heads x 128, 8 KV groups x 128 (4 heads share one), q and k RMS-normalised over 128 dims with learned weights, then rope (theta 500,000), v plain,
softmax(q k / sqrt(128)). One norm before each sub-block (RMS over 6,656, learned weights), none after. No gate on the attention output.

* Context feature of position t:  f(t) = rms(sum over the 5 sources W_k h_k(t)) w_enc,  h_k = the target's hidden vector after layer k in {1, 13, 25, 37, 49}. K and V of *every* layer come straight from f(t); they never change.
* Block: P positions, input [E(anchor), E(mask), E(mask), ..] (the table's values, not divided by their RMS). Its positions see the context and each other, in both directions.
* Output: final norm, vocabulary matrix of the target, argmax, for the positions 1 .. P - 1 of the block.

Formats in the file: gate, up, q, k, o, fc: Q4_K. down, v: Q6_K. The vocabulary matrix is the target's, Q5_K. All are used as they are, in tiles of their own (`csl/dtile.csl`, formats in `gen/draft_pack.py`): the target's tiles (`csl/qtile.csl`) are 32 outputs wide, a drafter's cell has 8 or 24 per matrix and up to 12 positions at once.
So gate and up are one tile (32 inputs x 48 outputs, two halves), q, k and v one of 64 x 24 with mixed bits; sums inside a block of 16 or 32 inputs are f16, across blocks f32. Cycles per product (simulator, one PE): 0.39 gate | up
and vocabulary, 0.43 down, 0.55 q | k | v, 0.67 o, against 0.56 to 1.29 with tiles of 32, 16 and 8 outputs; decoding 0.7 per weight (4 and 5 bits), 1.2 (6 bits), 2.0 (q | k | v).

## 3. Geometry

The strips beside regions 1 to 4 (x = 625 .. 754, 209 rows each) work as **one tall block** of 832 cell rows: hidden values on the columns, channels and attention dims on the rows.

```
 x = 625        626 .. 677      678        679 .. 730       731 .. 754
 lane PEs       52 cells        row PE     52 cells         24 attention PEs          one row
```

* Column j = 0 .. 103 of cells: hidden 64 j .. 64 j + 63. Row R = 208 (s - 1) + i of strip s = 1 .. 4, i = 0 .. 207 the region's stream row with the same number (same wafer row).
* **Mid row** YM = the region mid row of region 2 (wafer row 597): mid PEs (104, above and below their columns), in the middle (678, 597) the **centre PE**. The mid rows of regions 1, 3, 4 (wafer rows 332, 806, 1062) and
  the pool rows between the strips are crossed by routes only. Column lines have 312 cells above the mid row and 520 below, with gaps of 56 rows (pools between strips 1 and 2) and 47 rows (between 3 and 4).
* Colors free where the column lines cross the pools: 7 - 17. Color 6 is the results' way in column 753. Color 9 is free along every region row: the **lanes** from the stream PEs to the strip.
* MLP: row R has 24 channels. Pairs of rows share 48 channels = 3 blocks of 16 inputs of `down` (Q6_K): the even row has the first block and the first half of the third, the odd row the second block and the second half.
* Attention: rows i mod 26 = r < 16 of head 8 (s - 1) + i div 26 (so a head never crosses a gap or the mid row). It has the 8 dims {4 r .. 4 r + 3} u {64 + 4 r .. 64 + 4 r + 3} of q and k (four rope pairs) and the dims
  8 r .. 8 r + 7 of v and of the attention output. k and v of a KV group are computed and stored four times, once per head: that costs 8 % more weights and saves a distribution network.
* Vocabulary: a short list of tokens, ids from the host, in parts of 48 per row: 2 parts in rows with a part of a head, 3 in the others, whose cells have 8 KB more room: 95,232 tokens. The number of parts is data of the row
  (`role`); the products of a part take 8.1 k cycles for a block of 6. Accepted drafts per round by the size of the list: section 8.

Cell memory in bytes (strip 1, active row, the fullest): sources 2 x 1,280, five layers 24,640, vocabulary 4,864 (2 parts): 32,064. Buffers 6,880: tile with the decode's scratch 3,456, x and f 1,584, sums 1,536, small ones. Code of our own,
collectives, memcpy and the task table: the other 9.4 KB. Free stack in the whole wafer (link check, no time stamps), the fullest PE of each program:

| dcell | drow | dmid | datt | dlane | dsoft | dctl |
|---:|---:|---:|---:|---:|---:|---:|
| 832 | 14,576 | 29,696 | 30,640 | 32,704 | 39,488 | 43,040 |

The floor is 512 B. A debug build of the drafter alone has exactly that in the fullest cell: nothing can be added to `dcell.csl` without taking something out.

## 4. Lanes: where the features come from

* The stream PEs of region r = 1 .. 4 send h after target layer 13, 25, 37, 49 (f16, 16 words) east on color 9 to the lane PE of their row, for every position that goes through, also wrong ones and prompt positions.
* Region 0: after layer 1 they send h to the embedding's root PEs (x = 625 in region 0's rows) on the same color. These already have the embedding E(t). A **bus** takes both to the lane PEs of strip 1: the root PE of row i
  sends its own 16 words, then passes on those of the rows behind it; the lane PE i of strip 1 takes the first 16 words that come and passes on the rest (rows 0 face each other at the seam). Strict order E(t), h(t), E(t + 1), ..
* Every lane PE keeps the last 32 packets of each kind in a ring. Packets have no tag: their number is the number of the position *in the order of feeding* (`seq`), which the driver counts. The driver asks by number, and a
  lane PE that does not have a number yet waits for it.

## 5. A pass

Command of the driver to the centre PE, three words:  `C | P << 4`,  `P0`,  `seq_f | seq_e << 16`.  C = 1 .. 6 new context positions P0 - C .. P0 - 1, features number seq_f .. seq_f + C - 1. P = 0 (context only, while a
prompt is read) or the block's length 2 .. 6, anchor E number seq_e. T = C + P. The answer to a block: 6 words, P - 1 tokens first.

The centre PE sends the command, and later the norms' factors, once into a **tree of routers** (color 15): the row PEs' column, the mid row, and from its west end the lane PEs' column. No program relays it, except the mid PEs, which pass it on to their cells on the
column multicast (the cells have no input queue left). After that everybody follows the same schedule, which depends on C and P only.
D: column multicast (mid -> cells), R: row reduce (cells -> row PE), W: row multicast (row PE -> cells), U: column reduce (cells -> mid). Packets in f16; behind a position's values stands the sum of every block of 32 values ("s"), which the
mins of the K-quant blocks are multiplied by: a cell has one receive per phase.

| Step | Packet | Content |
|---|---|---|
| 0 | D | the command |
| 1 features | R | lane PE only (the cells add zeros): [h of its source, 32 C], strip 1: [h_1 32 C, h_13 32 C] f32 |
| | W | [32 values, s, 0] per position and source |
| | U | sum over the sources W_k h_k: 64 C f32 |
| | D | h w_enc of the features, not divided by its RMS: [64, s, s] per position. The cells keep it for all layers (a cell of strip 1 takes the packet of step 1b first) |
| 1b anchor (P > 0) | R | strip 1, lane PE only: E(anchor), 32 f32. It starts when the first reduce has left, and waits for the embedding alone, which comes down the bus behind the last position's h |
| | W | strip 1: the 32 values, f16 |
| | U | 64 f32 (strip 1: the cell whose column has these 32 values passes them on). The mid PEs make the block's first x of it |
| 2 attention | D | x = h w: [64, s, s] per position |
| (active rows) | R | [T][q 8, k 8, v 8] f32, context positions first (their q is not used) |
| | | row PE -> attention PEs of its row -> row PE (section 6) |
| | W | attention output: [8, s, 0] per position |
| | U | o tile: 64 P f32;  h += |
| 3 MLP | D | x |
| | R | [P][gate 24, up 24] |
| | W | f16(silu(gate) up): [P][24] (6-bit blocks have no mins) |
| | U | down: 64 P;  h += |
| 4 last | D | final norm, positions 1 .. P - 1 |
| | R | [P - 1][48] scores, part after part |
| | | row PE: key = round(score 2^6) << 18 and the token, 13 + 18 bits; keys of positive scores are positive f32 in their order, so one maximum per position, then one along the row PEs' column, are enough: no second round trip for the token. Scores of two rows that differ by less than 1/64 count as equal |

Steps 2 and 3 for every layer; with P = 0 only the k and v part of step 2 (no D, no W, no U): the attention PEs store K and V and the next layer follows.
A norm does not hold up the pass: the mid PEs send x' = f16(h) f16(w) and the sums s at once; the positions' sums of squares leave behind the packet (reduce along the mid row), the centre PE makes r = 1 / rms and sends it into the command's
tree, PM words per norm, and the row PEs, which have them thousands of cycles before the sums, fold them into what they multiply the sums by anyway (for q and k into the cosines and sines). Mid PEs and lane PEs drop the factors. So r_f of the
features is applied again in every layer, and every x has an exponent of its own, because h is not divided by its size: X of the norms 1 .. 11 in `Scales`.

Powers of two (`gen/draft_pack.Scales`), from the ranges on real text (**measured**, `experiments/draft_ranges.py`, two texts with position 0, block of 6): sums of o and down carry 2^4 (the projection 2^2), those of the A tiles 2^(14 - X), the vocabulary's 2^(12 - X);
values on the fabric: x 2^-X, X = 2, 5, 6, 6, 8, 7, 9, 8, 9, 9, 9 (normalised at most 30), features 2^-12 (1,600), h of the target 2^-13 (1,470 seen, 3,300 provided for), attention output 2^-8 (21), activations 2^-8 (102). A single product of a code (up to 2^15) and a value, and a block's sum, stay below 65,504 with a factor of 2.5 or more to spare. h up to 390, q before
its norm up to 118, gates up to 21 (the sigma table ends at 16, where sigma is 1), scores of the winners 27 to 75.

**Twin** `ref/draft_engine.py` (op by op, with the attention PEs' twin) against `ref/dflash.py` in f32, random weights in the real formats, contexts and blocks of all lengths, one value of 3,300 in every source at position 0: relative error of the
last hidden state 1.6e-3 to 3e-3, all drafts equal.

Cells decode the next tile while the fabric works: as soon as the sums of a phase are under way, in one go (nothing that comes in the meantime could be used without the tile). The reduces therefore must not need a task between a
leader's two streams: `csl/lib/reduce_stream.csl` on every line but the maximum of the keys, at whose time nobody computes. The tiles stand in memory in the order of their use.

**Twin with the real weights** (`tests/check_draft_real.py`, prompt of "chat" from position 0 on, context of 14 and 17 positions, blocks of 6 and 4) against `ref/dflash.py`: relative error of the last hidden state 1.1e-3 to 2.3e-3, all 8 drafts equal.

## 6. Attention PEs (built: `csl/datt.csl`, `csl/dsoft.csl`, `gen/draft_attention.py`; twin `ref/draft_attention.py`; `tests/test_datt.py`)

24 columns x 16 rows per head: a small KV pool with the context in a ring. Position t lives in attention column t mod 24, slot (t div 24) mod S. S = 43: ring of 1,032 positions, 6.9 KB per PE for five layers (S = 86 for the official 2,048).
A column's softmax PE is the PE of the head's next row (i mod 26 = 16). A PE finds its column from its x coordinate and everything else in the header of the pass: there is nothing to upload and nothing to reset.

* Row PE -> attention PEs (color 5). Once per pass two words [C | P << 4, P0]; per layer [q 8 P | k 8 T | v 8 T] f16 after the norm's weights and the rotation, [squares of q P | of k T] f32, partial sums over the row's 8 dims before
  the weights (4 P + 8 T + P + T words). Back (a chain on colors 18, 19): [acc 8 P | l P] f32, o = acc / l. With P = 0 there is no answer and the layers may follow each other at once. T <= 24: a column owns at most one new position.
* Steps of a layer:
  1. every PE stores K (raw) and V of the position it owns: context positions for good, block positions as if they were context (the next pass writes over them);
  2. header down the column (f32 reduce, colors 0, 1): what the softmax PE must know about this layer, the squares of the new key and of the queries. The softmax PE makes the factors r_k and r_q log2 e from them, all at once;
  3. query by query: scores of the 43 slots (8 dims, f16, widened) down the column; weights 2^y as f16 with an exponent, their sum l and r_k up the column (color 2), while the next query's scores are added up;
  4. query by query: acc[p] = sum over the slots V w (8 dims, f16, widened); after the last one the chain along the row. The new K slot is multiplied by r_k.
* One exponential serves the 16 rows of a head. No common maximum over the columns is needed: with the file's weights of the q and k norms |y| <= 58.7 in base 2 (layers 0 .. 4: 33.9, 58.7, 27.6, 45.4, 39.2), and 2^y fits f32.
* Valid: positions in (P0 + P - 1 - 24 S, P0 + P - 1], and not below 0. A block that ends farther back than the one before it leaves at most 5 stale places among the 1,032 oldest.

Cycles of a layer, packet out to answer in, simulator, full ring of 1,032, 16 rows x 24 columns: P = 3: 3,420, P = 5: 4,770, P = 6: 5,460 (about 675 per query, the softmax PE is the slowest of the chain; the first layer of a pass 220 more, for its header). A layer with P = 0: 770. Memory: 18 KB used of 48 with S = 43 (link check).

## 7. Programs, files, resources

| Program | Where | Queues in / out |
|---|---|---|
| `dcell.csl` | 832 x 104 | column multicast 1, row multicast 1, column reduce 2, row reduce 2 / column reduce, row reduce |
| `dmid.csl` | mid row, 104 | column reduce root 2, norm reduce 2, tree 1 / column multicast, norm reduce |
| `dctl.csl` | centre PE | norm reduce root 2, maximum root 2, command 1 / the tree, answer to the driver |
| `drow.csl` | 832 | row reduce root 2, tree 1, attention 1 (so a chain, not a tree), maximum 2 / row multicast, attention, maximum |
| `dlane.csl` | 832 | tree 1, lane 1, bus 1 (strip 1) / row reduce, bus. It is the first PE of its row's reduce line: zeros in all reduces but those of the features and of the embedding |
| `datt.csl`, `dsoft.csl` | 24 x 512, 24 x 32 | section 6 |

`gen/draft_shape.py` (geometry as a dataclass that also has small test shapes, index maps, memory of a cell), `gen/draft.py` (lines, colors, layout text; `Drafter` for `gen/wafer.py`, `Alone` with feeders for tests), `gen/draft_pack.py` (cell words,
constants), `ref/draft_engine.py` (twin), `tests/check_draft.py` (twin against `ref/dflash.py`), `tests/check_draft_routes.py` (layout text against the plan, every stream followed), `tests/test_draft.py` (simulator against the twin, `csl/dfeed.csl`
and `csl/dhost.csl` in the place of the lanes, the bus and the driver), `host/draft.py` (loading), `tests/micro/*dtile*` (tile kernel on one PE), `tools/pack_draft.py` (the real file as cell words, 2.7 GB, 4 minutes),
`tests/export_draft.py` and `tests/run_draft.py` (the production shape alone on the CS-3 against the twin).

Colors are a fixed table (`gen/draft.py COLORS`). The tall column's lines are built over the 833 rows that have a part of them and then stretched by the framework's `expand_skips`: the rows between pass every color that crosses them.
118 ELF classes in the wafer, 80 of them cells.

## 8. Shortcuts and what they cost (experiments/A1-acceptance, `shortcuts.py`; base: 2.06 accepted drafts per round with 5 drafts)

* Embedding of the anchor: the bus brings the row divided by its RMS. The RMS of all rows of the table lies between 0.0622 and 0.0628, so the mid PEs multiply by 0.0625. The mask's embedding is a constant of theirs.
* Vocabulary list, the first n tokens and all ids >= 200,000: everything 2.06, n = 131,072: 1.99, 114,688: 1.94, 98,304: 1.93, 65,536: 1.81. The wafer's list: 95,232 in all. On the wafer (wafer-hw-006, six texts) 1,026 drafts were right, against 1,029 of the CPU reference with the same list.
* Softmax without a common maximum: |score| <= 40.7 nats = 58.7 in base 2 (layer 1) from the file's weights of the q and k norms.
* Context of 1,032 positions instead of 2,048, f16 sums inside a block: measured in the same experiment.

## 8b. Measured on the CS-3

(The hexadecimal names are commits of the development history, not part of this repository.)

The production drafter alone (`gen/draft.py --prod --debug`, 132 x 940 PEs with the strips' gaps, real attention PEs, feeders in the place of the target), real weights, positions 0 to 35 of "chat": `tests/run_draft.py`. Seven passes,
C:P = 6:0, 6:0, 2:6, 3:6, 1:2, 6:4, 6:6. The five with a block are compared with the twin: every token, feature, hidden vector after every sub-block and row sum was equal, bit for bit, in all three runs (the two without a block have no
answer; their K and V are in what the others compute). Cycles of a pass, from the command at the centre PE to the keys (median of three):

| Run | What is new | 3:2 | 3:4 | 3:6 | 1:6 | 6:6 |
|---|---|---:|---:|---:|---:|---:|
| draft-hw-001 (3890506) | the mid PEs wait for the norms' factors, a packet takes them 4.0 k | 232,590 | 293,009 | 353,931 | 338,655 | 375,996 |
| draft-hw-002 (1a9186e) | the factors go to the row PEs (section 5), a packet takes the mid PEs 1.4 k | 209,135 | 267,844 | 326,905 | 311,776 | 348,837 |
| draft-hw-003 (cd8681f) | the anchor's embedding in a reduce of its own (step 1b) | 197,464 | 256,137 | 315,141 | 305,062 | 332,689 |

Where the cycles of draft-hw-003 go (attention and MLP: median of the five layers):

| C:P | pass | 1 features | 1b first x | 2 attention, per layer | 3 MLP, per layer | 4 vocabulary |
|---|---:|---:|---:|---:|---:|---:|
| 3:2 | 197,464 | 17,464 | 6,629 | 17,886 | 13,805 | 14,872 |
| 3:3 | 227,306 | 17,474 | 6,672 | 20,501 | 16,251 | 19,201 |
| 3:4 | 256,137 | 17,479 | 6,722 | 22,909 | 18,733 | 23,563 |
| 3:5 | 285,644 | 17,477 | 6,773 | 25,468 | 21,207 | 27,899 |
| 3:6 | 315,141 | 17,484 | 6,822 | 27,973 | 23,696 | 32,273 |
| 1:6 | 305,062 | 12,247 | 11,805 | 25,995 | 23,696 | 32,292 |
| 6:6 | 332,689 | 25,572 | 2,411 | 30,758 | 23,702 | 32,296 |

* One token more in the block costs 29 k cycles, one context position more 5 k (the sixth 8 k).
* Up to C = 4 steps 1 and 1b together take 24 k, whatever C is: the first x then waits for the embedding, which in this test starts down the bus together with the command. That it is the bus (208 PEs) follows from the equal sums; it was
  not measured by itself. From C = 5 on the features take longer.
* A layer of 3:6, 51.7 k, medians over the PEs: products in the cells 25.0 k (q | k | v 8.6, o 2.5, gate | up 9.3, down 4.6; a cell never waits for a decode), mid PEs 2 x 1.4 k,
  attention PEs 6.1 k, row PEs 5.5 k (attention 2.4, answer 1.0, MLP 2.1), the rest, about 12 k, the four ways over the columns and the rows.
* The vocabulary: three parts of 8.1 k products each and 2.0 k in the row PE per part, for 5 positions x 48 tokens.

## 9. The driver's side (csl/driver.csl, tested with a stand-in: gen/draft_stub.py, tests/test_loop.py --blocks)

* A *round* begins with the anchor, the token that is certain and not a guess. It goes into region 0 together with a command for a block. The drafts are fed as they come and as region 0 takes them; behind the last one the lookup
  goes on (up to 24 positions ahead). The first result that differs ends the round, its token is the next anchor.
* Why this order (`experiments/A1-acceptance`, "How the driver should mix"): where draft and lookup disagree the draft is right in 65 - 73 % of the cases, the lookup in 4 - 12 %; behind the fifth draft the lookup is right three times in
  four. Model with T = 1.10 M, d = 0.23 M cycles on six texts: no guesses 681, lookup alone 878, drafts alone 1,451, drafts then lookup 1,506 tokens per second.
* The drafter's context: every command names the positions that have become certain since the last one, 1 to 6. While a prompt is read, commands without a block do that for its last 1,032 positions (the last 1 to 6 wait for the first
  block), and after every right guess for the position before it: the drafter is idle then, and the next block starts with one context position (pass 1:6 instead of 3:6, 10 k cycles less).
* Features are named by `seq`, the number of their token in the order of feeding since the start. At most 6 certain positions can wait for their command, and at most about 7 newer ones have passed a region by then: the lane PEs keep
  the last **32** packets.
* Turn: `ctl[6]` tokens of a block (0: lookup alone), `ctl[7]` positions the drafter's context holds.
