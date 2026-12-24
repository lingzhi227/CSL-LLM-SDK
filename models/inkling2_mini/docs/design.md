# Inkling 2 Mini on one WSE-3: design

Interfaces, budgets and numerics. Numbers are marked **measured** (with the run), **model** (`plan/cost_model.py`) or **estimate**. The model itself: [model.md](model.md).
Details of two parts: [band and ring](pool.md), [vocabulary strip and token loop](vocab.md).

## 1. Rules

They come from the problems of the earlier engines ([lessons](../../../docs/lessons.md)).

1. Every queue is bound once. Routes do not depend on data. An expert is an index into a cell's memory.
2. Layer, pass, position and expert are run-time data. A compile parameter depends on a PE's role only. One program per role.
3. One task per asynchronous operation and an explicit microthread for each: an activation is a flag, not a counter.
4. A self-chaining task that is still pending when a step ends must find nothing to do in the next one.
5. No vector operation whose destination overlaps its own source except in place, no zero-stride destination. f32 operands on even word addresses.
6. Two-level reduces: no long task on a PE between the two parts of its reduce.
7. Counters that live across positions are reset per position or compared wrap-safe. Positions are u32, 20 bits in the tag.
8. A fixed numeric window is measured at the longest context, saturates instead of overflowing, and counts what leaves it.
9. The host fences with a read from every PE whose state a command changed.
10. Bytes come from a link, cycles from a run, context from the floorplan.
11. A memory descriptor's stride stays below 256. `@get_dsd(mem1d_dsd, .{ .stride = S })` with S >= 256 compiles and silently accesses the wrong places, in the simulator too
    (measured in an earlier engine; for strides in `tensor_access` and `mem4d_dsd` not measured, so the rule holds for them as well). `framework/tools/mini_link.py` computes every
    stride of the real layout: here at most 17.

## 2. Placement

A **region** holds the weights of consecutive layers: 144 rows x 288 columns of cells, the *stream line* (one PE per row, 16 hidden values each) through the middle of the columns, the *mid line* (one PE per
column, 4 channels of every expert each) through the middle of the rows, the *root PE* where they cross. At one end of the columns the *band* (one PE per column) and the *ring*, 16 lines that keep the
newest 1,024 + 64 positions of every application.

Two NVFP4 layers or one MXFP8 layer per region: 14 regions. Region 0: layers 0, 1; .. region 2: 4, 5; **regions 3 to 8: the looped layers 6 - 17**; region 9: 18, 19; regions 10 - 13: 20, 21, 22, 23.

Why this shape (model): 144 x 288 with two layers is within 1 % of the fastest tiling; 144 hidden rows make a cell's 16 inputs exactly one NVFP4 block; weights 33 KB per cell; six regions in the loop mean that
six positions can be in it at once, which is what guesses and prompts live from.

Floorplan (`gen/wafer.py SPOTS`). Wafer 755 x 1,170 PEs. Regions are turned by 90 degrees: stream line and cell rows along the wafer's x, cell columns along y. Four bands A .. D of 289 rows, 14 free rows between them; four
columns of regions, 162 wide (145 stream line and cells, 1 band, 16 ring), and the vocabulary strip at the right edge. `<` ring to the left, `>` ring to the right.

```
      x: 0        53                215                377                539                701   755
 A    | old R2 53 | < R2  (4, 5)    | < R3  (6, 7)     | R4  (8, 9) >     | R1  (2, 3) >     | strip |     4 rows: junction
 B    | encoder   | old R8, 162     | < R8  (16, 17)   | R5 (10, 11) >    | old R5, 162      |       |     2 rows
 C    | encoder   | < R9 (18, 19)   | < R7  (14, 15)   | R6 (12, 13) >    | R0  (0, 1) >     |       |     6 rows: entry line, exit line, the strip's special row
 D    | < R10 (20) | R11 (21) >  | < R12 (22)  | R13 (23) >  | old R13, 53                  |       |     (162 each, from x = 0)
```

* The loop R3 .. R8 is a ring of neighbours: vertical steps go straight (289 hops), the two steps inside a band (R3 to R4, R6 to R7) connect mirrored regions by ways that lie in each other. The junction is in the free rows between R8 and R3.
* Every hand-off has 145 parallel ways of one colour, routers only: from the stream line along y to a row of its own, along x, along y to the next stream line (`gen/wafer.py`). The longest (R1 to R2) takes about 900 hops; what counts is the loop: about 2,000 hops per pass.
  The generator checks that the ways of a hand-off do not meet and gives each hand-off a colour that is free on every PE it crosses.
* The fields marked *old* hold the old pools of the full-attention layers, the keys and values of all positions behind the ring: 53 lines per set, three sets in R5 and R8, one in R2 and R13. With 8-bit codes they have room for 217,088 positions
  ([band, ring and old pool](pool.md#the-old-pool-full-attention-layers)).
* The field *encoder* (53 x 586 PEs free of ways) holds the image encoder, 49 x 534 ([its page](encoder.md)). It was kept for the checkpoint's draft model; there is no second field of that size, so a program can have one of the two. What is still free (18,527 PEs)
  are strips of at most 4 columns and a corner of 49 x 52.

## 3. One position's way

A **visit** is one run of a region's blocks for one position and one pass. A position visits regions 0 - 2, then 3 - 8 three times, then 9 - 13; the vocabulary strip makes the token.

**Bundle.** What travels with a position from a region's stream PEs to the next region's: `[tag | S[6][16] f32]`, 97 words per stream PE; root PE to root PE in the same way `[tag | G]` (section 5). A stream PE sends it in two parts: `[tag | S 0 .. 4]`, 81 words, as soon as the last block's mixing is done (they are final then), and `S 5`,
16 words, at the visit's end: the next region makes its first sums while this one still works on the last block. At the end of a pass slot 3 leaves as a copy of slot 2, and the receiver puts h into slot 4. The root PE's bundle goes with the first part. States S:

| slot | holds |
|---|---|
| 0 | embedding, normalised |
| 1 | block 0, normalised |
| 2 | block 1, normalised (of the current pass) |
| 3 | in the loop: block 1 of the pass before, normalised; after it: block 2, normalised |
| 4 | in the loop: block 2 of the pass before (raw at the start of a pass, then normalised) |
| 5 | h, the current sum |

**Tag** (u32): bits 0 - 19 position, 20 - 21 pass, 22 - 25 positions in the wave, 26 "no result wanted", 27 make a snapshot, 28 go back to it ([the way back](pool.md#the-way-back)). A block is *gated* in a pass > 0 of a looped layer.

**Waves.** Regions are a pipeline paced by back-pressure. Region 3 has two sources, region 2 and region 8, and no arbiter: the driver sends positions in waves of n (1 to 8). A *junction* (one PE per stream PE,
between region 8 and region 3) takes n bundles from region 2, then n from region 8, then again n from region 8, then the next wave. Region 8 sends passes 0 and 1 to the junction and pass 2 to region 9. Every region holds two bundles
(the one it works on and the copy that waits to leave), so a wave of n <= 2 x 6 cannot block the loop (shown on the CS-3 with waves of 8 in a loop of 4 regions during development). Prompts run as waves of 6.

Because every PE sees the visits of an application in the order of the positions, convolution histories and caches need no other bookkeeping than the tag's position.

## 4. Numbers

| value | where | format |
|---|---|---|
| states, sums, mixing, factors, scores | | f32 |
| what goes along rows and columns into the cells | | f16 |
| expert weights, NVFP4 | cell | 4-bit code expanded to f16 = value 2^-14 (exact); the E4M3 scale multiplies the f32 sums (gate, up) or the f16 weights (down, exact); the expert's factor is applied at the mid PE |
| expert weights, MXFP8 | cell | E4M3 expanded to f16 = value 2^-8 (exact) |
| other matrices | cell | f16 2^k, exact (`experiments/E0-formats`) |
| keys, values | ring, the newest 1,088 positions | f16 |
| keys, values of the full-attention layers | old pool, every position | 8-bit codes, one f16 scale per position, slice of 16 dims and kind |

*Factors are applied late.* A matrix product starts from an input that is not normalised yet; the factor r of the norm, which needs a sum over the whole vector, is multiplied to the finished sums at the mid or band PEs. The clips of q and k and the
norm of v are factors too; they are applied in the softmax PEs (section 7).

How far this arithmetic is from the exact model, and which ranges the values take: `experiments/E1-numerics`.

## 5. The root PE and the mixing

The softmax over the states, the norm of the mixture and everything the next step needs come out of one round trip.

1. Stream PEs send sums over their 16 values, in two reduces. *Early*, while the cells still work on the block before (or the region before on its last block): `[gs nq x 6 | ms nm x 2]`: gs = query . S[j] for the block's mixing
   queries (1; 3 in a full-attention layer), ms = message query . S[3], S[4] (gated blocks: 3 in attention, 1 in an expert block); slot 5's are not valid yet. *Late*, when h is there: `[hs 6 | gs[5] nq]`, hs[j] = h . S[j]. (The loop's first block in a
   later pass has the raw slot 4 in its messages and sends everything in one reduce.)
2. The root PE keeps G[i][j] = S_i . S_j of the normalised states. Early: the exponentials e_j of the finished states relative to their largest, their sum, e G e, the messages. Late: r_x = rsqrt(hs[5] / D + eps), one more exponential, one reciprocal, and
   C_j, r_u follow (`csl/mixing.csl`): 450 cycles instead of 910 (gated: 1,610) on the critical path (simulator). When a block's sum becomes a finished state, its row of G is r_x hs: no further communication.
3. Records (section 6) bring the coefficients to the stream line and the mid line.

## 6. Blocks

Letters: X = 16 values of a row, O = slot order on the fabric 0, 1, 2, 5, 3, 4 (f16, `P[i][O]`, 48 words). Every line has run-time lengths. f32 unless noted.

| line | attention block | expert block |
|---|---|---|
| stream line -> root | `part` (18 / 30); gated: then `yy` 3 | `part` (14); gated: then `yy` 1 |
| root -> stream line | `[C nq x 6 | M 3 x 2 | r_x]` 13 / 25 | `[C 6 | M 2 | r_x]` 9; then ids 2 words (8 bytes, rank 0 first) |
| root -> mid line | `[tag, rq, rk, rv]` 4; gated: `[tag, 0, 0, 0]`, then `Z 3 x 6`, then `[tag, rq, rk, rv]` | `[tag, r, Z 6]` 8; gated: then `[r]` 1; then `[p 8 | f13 8]` 16 |
| row multicast (stream PE -> cells) | `[tag | xq | xk | xv]` 25; gated: `[tag | P]` 49 in two receives (25, 24), then `[xq | xk | xv]` 24 | `[tag | P]` 49; then `[x]` 8; then ids 2 |
| column reduce (cells -> mid) | gated: `z-sums` 6; then 32 | ungated, router columns: 24; gated: all columns `z-sums` 6, router columns 4; then 64 |
| column multicast (mid -> cells) | gated: `[z]` 1; then 6 | gated: `[z]` 1; then 16 |
| row reduce (cells -> stream PE) | gated: 96; then 16 | gated: 32; then 16 |

**Attention block, ungated.** Round trip of the mixing -> stream PE: xq, xk, xv = f16(w * sum C_j S_j) (equal in window layers, always sent three times) -> cells: 32 sums per column -> mid PE -> band (section 7) -> 12 f16 per column
-> cells -> 16 sums -> stream PE: convolution, new h.

Column j = 36 g + u of KV head g. u = 4 s + c for slices s = 0 .. 3, u = 16 + c for the softmax columns, u = 4 s + c + 4 for s = 4 .. 7 (c = 0 .. 3).
* slice column (g, s, c), dims d = 16 s + 4 c .. + 3: outputs `[q[h 3][4] | gate[h 3][4] | k[4] | v[4]]`; B inputs `o[h 3][4]`.
* softmax column (g, c): outputs `[rel[h = c][16] | sink[h = c] | 0 ..]` for c = 0 .. 2; `[kdyn 4 | vdyn 4 | 0 ..]` for c = 3 (full layers: the per-position taps; positions 12 .. 15 and 28 .. 31 of the 32, so that they use xk and xv);
  B inputs zero.
  Layout of the 32 outputs by input vector: 0 .. 23 from xq, 24 .. 27 from xk, 28 .. 31 from xv. So kdyn is at 24 .. 27 and vdyn at 28 .. 31, rel at 0 .. 15, sink at 16.

**Gate phase** (looped layers, passes 1 and 2). While the mixing's round trip runs, the cells multiply the states of packet P with the gates' down matrices. Every column has at most one *rank* (one of the 64 numbers z of one gate):
column j < 4 R has rank j mod R of gate j div R (0 q, 1 k, 2 v, 3 experts; R = 64). z-sums `[Du . S_j, j in O's first four | Dm . S_3, Dm . S_4]`. The mid PE combines them with Z (6 coefficients per gate: r_u C_j and r_m M), sends z as f16 back; the cells
make F z and G z for their row; the row reduce delivers `[gate][f | g][16]`; the stream PE: y = (1 - tanh f) u + tanh(g) m, x = f16(w * y), yy = y . y for the factor r = rsqrt(yy / D + eps), which the root sends to the mid line.

**Expert block.** Ungated: the 32 router columns (16 on each side of the stream line, 4 experts each) multiply all states in P (here P = f16(w * S_j)) beside the round trip: 24 sums `[e 4][O]`, combined at the mid PE with Z = r_u C. Gated: the
router's input depends on the gate, so the same columns multiply x after it: 4 sums times r. Either way the mid PE makes s = sigmoid(z) and s + bias, and 4 words per column go to the root PE (switched routers).
The root picks the 8 largest, ids to the stream line and from there along the rows, p_e = 8 s_e / sum and the experts' factors to the mid line.
Cells: 8 chosen slices (16 inputs x 4 gate + 4 up outputs): expand, products, scales: 64 sums `[e][gate 4 | up 4]` -> mid PE: times r f13, activation, times p_e f2 -> 32 f16 `[e][4]` -> cells: products with the down slices -> 16 sums.

**A cell's memory** (host symbol `w`, u16 words), expert layers first: per layer A slices 0 .. 127 (36 words: codes [plane 4][output 8], plane n = inputs 4 n + nibble; scales 8 bytes), B slices (24 words: codes [plane 4][output 4].. see `gen/pack.py`), then per layer the
attention tiles `[16][24]`, `[16][4]`, `[16][4]` and `[12][16]`, then the gates' ranks, then (router columns) the router tile. 32.8 KB for two NVFP4 layers, 25.5 KB for one MXFP8 layer.

## 7. Band and ring

Per application the ring keeps 64 pages of 17 slots per KV head: 16 lines x 4 pages side by side, position t on page t mod 64. Page (line r, c) = r 4 + c lives in the columns with the same c: 8 cache PEs (one per slice s: 16 dims of k and v, f16) and
its softmax PE. So a band PE's column in the ring belongs to its own c, and the four band PEs of a slice work together:

1. link from the mid PE: `[tag, rq, rk, rv | 32 sums]`.
2. factors, convolution of k and v over the positions (history per application, 16 positions deep), f16.
3. the four PEs of a slice chain their `[q0 q1 q2 k v][4]` (10 words) to c = 0, which sends the slice's packet `[tag | 4 x 10 words]` down all four columns at once (one colour, routers only).
4. sums of squares of q0, q1, q2, k, v over the KV head's 128 dims run along the same chain and then from head PE to head PE to softmax column c = 0: factors `[fq 3 | fk | fv]` go down the four softmax columns. They are needed only when the scores are done.
5. relative positions: softmax column c = h makes r for query head h, clips it (one PE holds all 16 numbers) and the three are gathered and sent along the KV head's band: 24 words; every slice sends its two numbers per head, `rel[h][2 s, 2 s + 1]`, down behind its packet (3 words).
   The cache PE of slice s keeps the rows 2 s, 2 s + 1 of the layer's table P and treats them as two more key dims, which depend on the distance t - u instead of the slot.
6. cache PEs: `T[h][j] = sum q[h][i] K[j][i]` and `B[h][j] = sum rel[h][i] P[i][t - u_j]`, 3 x 17 each, chained to the softmax PE (they need different factors).
7. softmax PE: y = ((T fq[h]) fk[j] + B) log2 e (hidden slots: minus a large number), e = 2^y, l[h] = sum e; weights `e fv[j]` as f16 with the exponent of l taken out.
8. cache PEs: `acc[h][i] = sum V[j][i] w[h][j]`; column trees to the band; the four columns' sums are added along the slice's chain, divided by l[h] + e^sink (summed in the softmax columns, the inverse comes along the band), and the 48 numbers go to the four
   band PEs, which take their dims, multiply by sigmoid(gate) and send 12 f16 up the link.

No maximum is exchanged: |score| <= 45.3 tau + |B|, so 2^y stays inside f32 (`experiments/E1-numerics` checks the bounds).

Every slot of a page is computed in every step (hidden ones are masked), so the work of a step does not depend on how many positions the ring holds.

**Full-attention layers** (5, 11, 17, 23) use the ring in the same way for the newest 1,024 positions. All earlier ones lie in the *old pool* behind the ring (section 2), which the same packet reaches; they have no
relative-position bias. Its sums come back through the ring's last line and are the beginning of the ring's own ([the old pool](pool.md#the-old-pool-full-attention-layers)).

## 8. The vocabulary strip, the driver, guesses

A table of PEs that each hold 48 hidden values of 172 tokens of both tables, a reduce for the lookup, a multicast and a reduce for the logits, a column that picks the largest, a driver with the prompt, the log and the loop
([vocabulary strip and token loop](vocab.md)). Embedding rows are stored after their norm (f16). Positions go in waves, and the driver sends guesses behind the next token: the continuation of the last place in the
conversation where the same tokens occurred (the lookup column keeps the text). A guess stays only if the model chose the same token, so the output does not depend on them.

## 9. Order of the work

1. Kernels of one PE against numpy (`tests/micro`).
2. Region: expert block ungated, gated; attention with a stub instead of the band; then the band and the ring; small shapes, bit for bit.
3. One full-size region with real weights and a real text on the CS-3.
4. Hand-offs, junction, loop of small regions with waves; the strip; the closed loop, small.
5. The whole wafer: link check, compile, token gate, speeds; speed work; the service.

## 10. Measured

The whole model: 770 tokens/s plain at the start of a conversation, about 973,000 cycles per token for 48 layer applications, the strip and the hand-offs; 605 after 200,000 positions, because the old pools have more to
read ([results](results.md)). The blocks of each region's last visit after the first text (position 446, plain; `tests/run_model.py` logs them), in cycles; regions 10 - 13 have one MXFP8 layer; regions 3 - 8 in their third pass, gated:

| region | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attention | 8,037 | 7,731 | 8,356 | 13,188 | 10,962 | 10,515 | 10,534 | 11,074 | 10,497 | 7,885 | 7,792 | 8,376 | 8,390 | 9,967 |
| experts | 8,360 | 8,319 | 9,129 | 12,128 | 12,186 | 13,079 | 12,249 | 12,197 | 13,024 | 8,381 | 8,003 | 8,002 | 8,009 | 8,622 |
| attention | 7,331 | 7,295 | 8,708 | 9,854 | 9,845 | 11,071 | 9,922 | 9,924 | 11,080 | 7,386 | | | | |
| experts | 7,894 | 7,856 | 7,873 | 10,505 | 10,539 | 10,631 | 10,623 | 10,571 | 10,577 | 7,911 | | | | |
