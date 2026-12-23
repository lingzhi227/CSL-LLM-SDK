# Band, ring and old pool

What lies at the end of a region's columns: the band (one PE per cell column) and the ring of the newest positions. Background: `design.md` section 7, `model.md` (Attention). This file fixes the protocol; colours, queues, tasks and buffers are the implementer's.
Local coordinates as in `gen/region.py`: band y = H + 1, ring lines y = H + 2 .. H + 1 + R. `x = plan.cell_x[j]` for column j. The stream line's column XC has no role below the region (idle PEs).

## Shapes

* KV head g has 36 columns j = 36 g + u. Slice columns (s, c), s = 0 .. 7, c = 0 .. 3: u = 4 s + c for s < 4, u = 4 s + c + 4 for s >= 4. Softmax columns (c): u = 16 + c. (`gen/pack.py column`.) The stream line's column lies between two KV heads (production: between j = 143 and 144).
* A slice is 16 dims of the 128 of a head: dims 16 s .. 16 s + 15. Column (s, c) owns dims 16 s + 4 c .. + 3 of q (three query heads), k, v and o.
* Ring: R lines (16), 4 pages per line: page (r, c) = 4 r + c uses the 8 cache PEs and the softmax PE in the columns with this c. P = 4 R = 64 pages of S = 17 slots, a ring of 1,088 positions: position t is on page t mod P, in slot (t div P) mod S.
  Visible: the WIN = EXT = 1,024 newest positions, distance 0 .. WIN - 1. The ring is longer than the window so that positions fed on a wrong guess (at most 64 back) overwrite nothing.
* Applications: A region has LA attention layers (1 or 2) and, if its layers are looped, 3 passes. Application index a = pass x LA + layer. Every application has keys, values and convolution histories of its own. The relative-position table belongs to the layer.
* Tests must work with small shapes: one KV head, R = 2, S = 3 .. 5, WIN < P S, any LA, passes 1 or 3. Everything that depends on R, S, WIN is a parameter.

## Links

Down, from the mid PE, 36 words: `[tag | rq | rk | rv | sums 32]`; tag as in `design.md` (bits 0 - 19 position t, 20 - 21 pass). Up: 6 words, 12 f16. (`csl/mid.csl` attention(), `csl/stub.csl` shows the other end.) Region visits come in an order that is the same for all PEs; the next step's words may
arrive while this step's last sends are still under way, and the program must be ready for a step of another application as soon as it has sent its result up.

`sums` in a slice column, true value = sum x factor x KA (KA a constant per layer, the scale of the weights): `[q[h 3][4] | gate[h 3][4] | k[4] | v[4]]`, factors rq, rq, rk, rv.
In softmax column c < 3: `[rel[16] of query head h = c | sink of h = c | ..]`, factor rq. In softmax column c = 3, full layers only: positions 24 .. 27 `kdyn[lag 4]` (factor rk), 28 .. 31 `vdyn[lag 4]` (factor rv), shared by the KV head's 128 dims.

## What is computed (golden formulas: `ref/model.py attention, keys`)

    k(t) = conv of the raw k over the positions t .. t - 3, the raw one itself included, scaled; window layer: 4 constants per dim that contain everything;  full layer: ((static[lag][dim] + kdyn[lag]) summed over the lags + raw) / 3
    v(t) the same
    fq[h] = min(1, CLIP / (|q_h| + 1e-6)) tau;  fk = min(1, CLIP / (|k| + 1e-6));  fv = rsqrt(mean v^2 + 1e-6)            over the head's 128 dims;  CLIP = sqrt(512)
    r_h = rel_h min(1, 8 / (|rel_h| + 1e-6)) tau
    score[h][u] = fq[h] fk(u) (q_h . k_u) / sqrt(128) + sum_i r_h[i] P[i][t - u]
    p = softmax over the visible positions and the sink logit;  o_h = sum_u p fv(u) v_u;   up: sigmoid(gate) o, the column's 4 dims of the three heads

tau(t) = 1 in window layers, 1 + 0.1 ln(max((t + 1) / 8192, 1)) in full ones. The softmax PEs of the band make it from the tag's position while the sums are on their way (`csl/tau.csl`, 85 cycles, 1.0e-6 off at the most).

## Protocol (per step)

As built (`csl/{band,bslice,bsoft,rcache,rscan,rsoftmax,rweights,rfill}.csl`; the order of everything on the fabric is in their header comments).

A step is a **pipeline over the three query heads h**. Four pages share the links of a ring line, so each of their streams moves at 4 cycles per word, and the softmax PE has about as much to do per head as the cache PEs: scores of
head h + 1, weights of head h and values of head h - 1 are made at the same time.

0. The mid PE's first 4 words come long before the sums: factors, the part of the convolution that is older than the step, and the word `[where]` (page, slot, application, layer, "window full", "old pool takes part": `csl/rfill.csl`), which the head
   PEs and softmax PE c = 0 send ahead into the ring. The PEs there work out slots, table addresses and hidden slots while nobody waits.
1. Slice PE (s, c): the sums are multiplied with their factors while they come in; convolution (raw k and v of 16 positions per application, so steps may be taken back by 12). Segment `[q0 4 | q1 4 | q2 4 | k 4 | v 4]` f16, 10 words,
   still without fq, fk, fv.
2. The four PEs of a slice are a chain c = 3 -> 2 -> 1 -> 0. Every PE sends its segment, then passes on what comes from the east. c = 0, the *head PE*, sends the 40 words down all four columns at once: a router multicast that runs east along the four and turns south
   at each. Nobody needs the whole packet in between: the head PE passes it from queue to queue.
3. Squares of q0, q1, q2, k, v (5 f32): down the same chain, then from head PE to head PE (from both sides) into softmax PE c = 0, which makes `[fq[3] log2(e) / sqrt(128) | fk | fv]` and sends it down the four softmax columns. A clip factor is 1 if
   the sum of squares is at most the limit's square, else limit / sqrt. The ring's first weights wait for these factors: this path is as critical as the packet.
4. rel: softmax PE c = h clips its 16 numbers, times log2 e, f16; gathered at c = 0, which sends all 24 words along the band; head PE s passes on `[h][2 s, 2 s + 1]` (3 words) behind the packet.
5. Cache PE, h = 0, 1, 2: `T[j] = sum_i q[h][i] K[j][i]`, `B[j] = sum_m rel[h][m] P[2 s + m][t - u_j]` (hidden slots: -1000), `[T | B]` 2 S f32 into the page's line, added from both sides towards the softmax PE. T of head 0 goes first, alone.
   The bias of a page's slots are S neighbouring numbers of the table: `csl/rscan.csl` says how it lies (2 S - 1 numbers per page distance and row, 4 KB per layer).
6. Softmax PE, per head: `y = (T_west + T_east) (fk[j] fq[h]) + (B_west + B_east)`; `e = 2^max(y, -110)`; `l[h] = sum e`; `[g | w[j] f16]`: w = e fv[j] 2^(5 - k), g = 2^(k - 5), k the exponent of l. l[h] up the column (a chain, 1 word).
7. Cache PE, per head: `acc[i] = g sum_j V[j][i] w[j]`, 16 f32 up the column (a chain).
8. Softmax PEs of the band, per head: l along their chain, c = h adds `2^(sink log2 e)`, c = 0 sends 1 / l along the band (the colour of step 4) to **all** slice PEs, which multiply their sigmoid(gate) with it.
   Slice PEs, per head: every column has 16 sums of the slice, every PE needs 4 of them from all four columns. West: PE c + 1 hands on the dims of 0 .. c, each PE adds its own column's and keeps its dims; then the same eastwards. f16((own + west stream + east stream) x sigmoid / l)
   up the link, 2 words per head.

**Differences from the first specification**, and why: heads one after the other instead of 2 x 3 x S numbers at once (3,235 -> 2,204 cycles per step at R = 2, S = 17); the sums exchanged between the four columns instead of collected at the head PE and
sent back (two phases of 12 words instead of 48 words three times; o is rounded to f16 once, after the gate, not twice); no bias constant of the exponents (next paragraph).

**Numeric window.** |q . k| fq fk / sqrt(128) <= 45.3 tau and |B| <= 16 tau (what the weights allow; 15.1 was seen), so |y| <= 88.4 tau after the multiplication with log2 e (56 was seen). Window layers stay below 100. In full layers y may pass 100 from position
30,400 on: from 30,000 on the softmax PEs cut it at 100 as well (`[where]` says so; 14 cycles per head). f32 has room for 2^-100 .. 2^111 (all slots and the sink) without a bias, because the exponent of a page's sum is taken out and put back by
multiplication: what leaves the range at the lower end becomes zero. Hidden slots weigh 2^-110. The sink is cut at 110 / log2 e. `csl/rweights.csl` has the numbers.

**Why nothing can lock.** Every PE does its sends and receives in one fixed order per step, the same for all PEs of a role. Blocking operations only wait for neighbours of the same slice or group that have the same to do at the same time, and the west phase of an exchange is over before the east phase
begins, so none of them needs a buffer. All other transfers run on microthreads; one that finds its receiver busy waits in the network on its own colour
and holds up nobody else. The first word of the next step (`where`) may find a ring PE that is still busy with its last send: it waits in the same way, and that PE needs nothing more from the band PEs that have gone on.

## The way back

What a position leaves behind in every application, and how far back the text may be cut without help:

| state | where | good for |
|---|---|---|
| convolution inputs of the last 16 positions | stream PEs (block totals), slice PEs of the band (raw k, v) | 12 positions |
| ring of 1,088 positions, 1,024 visible | cache PEs (k, v), softmax PEs (fk, fv) | 64 positions |
| old pool, a slot per position | | any number |

Wrong guesses need 7. A conversation needs more: the chat format drops the model's thoughts, so the next request parts from the resident text at the last prompt's end, a whole answer back. Then the first positions would convolve with the dropped answer, and the slots of the window's oldest positions hold
the dropped answer's keys. (Without the help below the service's follow-ups failed the token gate: [lessons](lessons.md).)

So the wafer makes a **snapshot** of the first two rows of the table when it is told to: tag bit 27 on the position before which the text may be cut later (the prompt's last token). Every PE copies its state of the application when that position comes by, before it uses it:
three rows of the convolutions, all slots of the ring's page (`csl/rscan.csl`, `csl/rsoftmax.csl`; bits 27 and 28 of `where` are those of the tag). Tag bit 28 on the first position after the cut copies it back. There is one snapshot; it can be gone back to any number of times, until the next one is made.
Verified on the CS-3 bit for bit against texts that never had the dropped answer: small closed loop, full-size region, whole wafer up to 200,000 positions ([results](results.md)).
The driver puts the bits into the first tag of a turn (`ctl[12]`), `host/engine.py` `checkpoint()` and `restore()` ask for them, and `framework/serve/session.py` knows no other position to go back to.
Cost: 6.5 KB in a cache PE of a looped region (10 KB are still free), 2.3 KB in its stream PEs, a few hundred cycles in the two marked positions.

## The old pool (full-attention layers)

Layers 5, 11, 17, 23 attend to every position. The ring serves them like a window layer: the newest EXT = 1,024 positions, with the relative-position bias. Behind the ring lie the lines of the *old pool*: all positions at distance >= EXT, without that bias. A region has at most one full-attention layer,
and it is the last attention block of the region (R2: layer 5, R5: 11, R8: 17 with three passes each, R13: 23). `csl/{ocache,oscan,osoftmax,oweights,ofill}.csl`, `gen/pool.py` (`old=(L, SP, CM, bits)`).

* **Place**: lines y = H + 2 + R .. H + 1 + R + L; production L = 162 (R5, R8) and 53 (R2, R13). Column roles and the four interleaved pages per line are those of the ring: page (r, c) = 4 r + c, PO = 4 L pages of SP slots per pass; position u is on page u mod PO, in slot u div PO of its pass.
* A position is written to the old pool in the step that makes it (and to the ring), so nothing moves later and going back needs no bookkeeping. Visible at step t: u <= t - EXT, the first n slots of a page: a prefix, no masks per slot.
* **Packet**, only in steps of the full-attention layer, on a colour of its own (ring lines: routers only). Ahead, from the head PEs and from softmax PE c = 0: `[page of t | pass << 12, slot | page, slot of t - EXT or 0xFFFF]` 2 words (`csl/ofill.csl`). Then the 40 words of protocol step 2, down the
  softmax columns the 5 factors of step 3. The head PE takes the packet into memory for this and sends it twice (about 60 cycles later into the ring).
  **For t < EXT the packet is sent as well**, because the position has to be stored; the pool's step ends with that, nothing comes back, and the band does not wait.
* **Chunks** of CM = 64 slots (with codes a multiple of 16: `gen/pool.py` refuses others). Cache PE: the scores of a chunk for all three heads at once, `T[h][m]` into the line, at most two chunks under way; then the values, `acc[h] += g[h] sum V w[h]`, for all three heads at once: what is unpacked serves three times. Softmax PE, one query head of a
  chunk after the other: `y = ((T_west + T_east) fk[j]) fq[h]`, weights as in the ring, l[h] summed over the chunks. Scores go before values, so both always have something to do. A page without a visible slot sends zeros into the tree and nothing else.
* **Sums**: 48 f32 (l: 3) through a two-level tree along the column. Its root, the first old line, sends them on into the **last ring line**, where they are the beginning of the ring's own chain up the column: ring PEs of that line add them in steps that `[where]` marks. So the band needs neither a
  colour nor a queue nor a rule for them. (The first specification brought them to the band PE, whose six input queues are all taken in these regions.)
* **Formats** (`csl/oscan.csl`): keys and values as **codes of 8 bits**, or f16 (compile parameter). Codes: one scale per slot, slice and kind: `s16 = max |x| 16 / 127` (f16), `code = x (16 / s16)` rounded to even, so x is about code s16 / 16 and a slot takes 36 bytes instead of 64. The page that owns a
  position makes them at the end of the step (470 cycles, nobody waits).
* **Arithmetic**: scores inside a slice and the values' sums over a chunk are made in f16 (one rounding per product and sum), everything across PEs and chunks in f32. `experiments/E1-numerics` cannot tell either of it from f32 sums of f16 numbers. Order, for a twin: dims 0, 8, 1, 9, .. 7, 15;  slots one after the other.
  Codes: `T = fma(T, 2^8 code, f16(2^-12 q))`, at the end `T = f16(T s16)`;  `w = f16(w s16)`, `part = fma(part, 2^8 code, w)`, `acc = fma(acc, part, g)` in f32. The weights carry 2^(-1 - k) and g 2^(k - 11) (f16: 2^(5 - k) and 2^(k - 5)), k the exponent of the chunk's sum: no f16 sum can overflow.
* **Layout**: K per chunk `[dim][slot]` (codes: dims p and p + 8 in a word), V `[slot][dim]` (codes: slots j and j + 8 in a word). The largest stride is CM (a descriptor's stride is an i8). The slots of a pass, SP, are a multiple of 16; a pass's last chunk may be shorter than CM.

## Colours, queues

| where | colours | |
|---|---|---|
| band line | 10, with a full-attention layer 11, with an old pool 12, plus the 2 of the link | packets 1, up 2, west 2, east 2, squares 2, rel 1, dyn 1 (regions with a full-attention layer), old packets 1 |
| ring | 15 (+ 1 that passes) | packets 1, up 2, scores 2 per page of a line, weights 1 per page |
| old pool | 17 | packets 1, tree 4 (one of them the ring's `up`), scores 8, weights 4 |

Three colours can be kept free on all of them (`gen/pool.py test_pool` reserves them, `gen/wafer.py` needs them). `band.dyn` and the old pool's are allocated last: regions with and without them have the same colours otherwise. A slice PE uses six input queues with a full-attention layer, all there are.

## Measured

Simulator, during development (the programs have changed a little since); from the first sum on its way to the band until the last of the 6 result words is at the mid PE. With time stamps on (about 15 cycles each; the closed loop has none). Every number comes from an exact run.

| step | R | S | old slots per page | cycles | run |
|---|---|---|---|---|---|
| window layer | 2 | 17 | | 2,204 | pool-s17 |
| window layer, **production ring** | 16 | 17 | | **2,388** | pool-prod |
| window layer | 2 | 4 | | 1,727 | pool-w2 |
| full layer with an old pool of 8 bits, 53 lines, chunks of 64 | 2 | 17 | 2 | 4,566 | pool-l53 |
| the same, 1 line | 2 | 3 | 396 | 28,414 | pool-tr |
| the same, 1 line | 2 | 3 | 1,001 | 64,176 | pool-t8 |
| the same, 2 lines, **production ring** | 16 | 17 | 185 | 16,470 | pool-h1 |

Where the 2,204 go (cycles after the first sum left): 60 sums in, 170 packet at the cache PEs, 520 factors at the softmax PE, 710 first scores there: the softmax PE is busy from here on, 1,070 / 1,380 / 1,710 weights of the three heads made, 1,760 last weights at the cache PEs, 1,990 last values made,
2,060 in the band PE, 2,204. R = 16: 184 more, the way down and up 14 more lines. So the length of a step is: first scores + 3 x about 330 (weights of one head) + 230 (values of one head) + ways.

Old pool with codes, a chunk of 64 slots, three heads: kernels 1,430 (scores) and 1,920 (values) cycles (`tests/micro/*oscan*`; f16 1,340 and 1,280), weights about 2,800 in the softmax PE (`*oweights*`), so the cache PEs set the pace; in the pool a chunk takes about 3,820, 60 cycles per slot. On the CS-3
(one full-size region with layers 10 and 11, 162 lines) the sums of the full layer come back after 29,000 cycles with 334 slots per page.

**Bytes** of the production program, the fullest PE of each kind (end of `.data.hi`, from the link check `tools/build.sh --link`; a PE has 49,152, and at least 512 are kept for its stack):

| program | bytes | |
|---|---|---|
| cache PE of the ring | 38,528 | tables 16,896, keys and values 6,528, their snapshot 6,528 |
| softmax PE of the ring | 9,776 | |
| band | 16,592 | |
| **cache PE of the old pool** | 48,560 | keys and values 36,864 (1 pass of 1,024 slots) or 36,288 (3 of 336); of the other 11.7 KB 3 are memcpy, 2.6 buffers of scores, weights and unpacked numbers, 1 the task table |
| softmax PE of the old pool | 17,760 | |

So the old pools of the production wafer hold **217,088 positions**: 53 lines x 4 x 1,024 (R2, R13), 162 x 4 x 336 = 217,728 (R5, R8). With f16 (592 slots in 1 pass, 192 in each of 3) it would be 124,416.

## Tests

`tests/test_pool.py` in the simulator against `ref/pool_engine.py`, bit for bit, one KV head with a line of feeders that play the mid PEs (`csl/feeder.csl`: all begin a step together; inputs are made there from a few stored ones, and the host reads check sums, because transfers are what a small simulation spends
its time on). `tests/make_pool.py` compares the twin, without a device, with `ref/model.py`: 1,300 positions, window layer, and full layer with ring and old pool:
largest error of a vector, as a part of its largest number, 4e-3 with the 16-bit formats (median 8e-4), 1.1e-2 with the old pool's 8-bit codes (the same median), 1.2e-4 with f32 in their place (the polynomial of 2^x).

| run | what | steps |
|---|---|---|
| pool-w2 | window layers, two per visit, closed-loop programs; 70 positions, ring of 32; back by 1, 5, 3 | 140 |
| pool-loop | window + full layer, 3 passes, waves of 2, ring of 24; back by 3, 5, 1 | 324 |
| pool-f | full layer, 3 passes, full ring of random contents, the stream line inside the KV head | 12 |
| pool-prod | R 16, S 17, window 1,024, full ring, from position 5,000 | 8 |
| pool-i8 | full layer with an old pool in 8 bits from position 0 over the window's end, back by 3, 20, 7, columns of different pace | 60 |
| pool-l8, pool-l8b | window + full layer, 3 passes, waves of 2, 8 bits, 48 slots in chunks of 32 + 16 and of 16 (closed-loop programs), random contents | 288 each |
| pool-s80 | 8 bits, 80 slots in chunks of 64 + 16, 76 visible, random contents | 12 |
| pool-h1 | R 16, S 17, window 1,024, old pool of 2 lines of 336 slots in 8 bits: positions 0 .. 3, 1,026 .. 1,028, 2,500 | 8 |
| pool-tau | window + full layer at positions 8,180 .. 8,203 and 262,126 .. 262,141 | 48 and 32 |
| pool-ob (f16, first kernels, as all below) | full layer with an old pool of 12 pages, chunks of 4: from position 0 over the window's end (20), pages without old slots; back over that border | 48 |
| pool-loopo | window + full layer, 3 passes, waves of 2, old pool; over the window's end and back | 216 |
| pool-o | old pool full of random contents, several chunks per page | 16 |
| pool-o1 | 576 slots per page, chunks of 64, 3 passes, random contents, 185 visible: 64 + 64 + 57 | 9 |

Micro tests of the kernels at production size: `rscan` (S 17, 64 pages, 6 applications, 2 tables), `rweights`, `oscan` (576 slots), `oweights`, `vexp2`. Strides: at most S = 17 in the ring (20 inside a packet), CM = 64 in the old pool.

## What cost time

* **A line's four pages share its links**: one stream runs at a quarter of a word per cycle. What looks like a slow receive is the link.
* **An explicit destination register with a descriptor as the first source**: the compiler loads the descriptor into the source register of the same number and overwrites what was kept there. No message; the values are wrong.
* **A kept register in an asynchronous operation works once**: afterwards it stands at the end of its vector. The first step was right, the second wrong.
* **`@unblock` at the end of a task comes too late**: the next task has been chosen by then. At the beginning of the task it costs nothing, because tasks are not interrupted.
* Descriptors are constants (one instruction) only if they are written out with the array's name; through a pointer or a function's argument they are built at run time (six instructions per operand): 771 -> 558 cycles for the same 25 operations.
* A PE has no integer division: `%` and `/` are calls. (A 16-bit product is one instruction.)
* **There are 16 descriptor registers of a kind for the whole program**, memcpy's and every microthread's included, and a move takes the same number on both sides. A kernel that keeps its operands in registers runs out of them inside the real PE, not in the test on one PE: load some for one thing and then for another (one cycle
  each for constants).
* **The reduction form `@fmaxh(&x, x, vector)`** gave a maximum that had missed an element; halving with vectors costs 25 cycles and is right.
* Scalars from memory between vector operations cost 4 to 5 cycles each (address, load, wait); as arguments of `@map` they cost one. Two f16 numbers in one u32 argument save a register: 33 cycles per 6 products.
