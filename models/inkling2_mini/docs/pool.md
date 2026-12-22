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
    fq[h] = min(1, CLIP / (|q_h| + 1e-6)) tau;  fk = min(1, CLIP / (|k| + 1e-6));  fv = rsqrt(mean v^2 + 1e-6)            over the head's 128 dims;  CLIP = sqrt(512);  tau = 1 (window layers)
    r_h = rel_h min(1, 8 / (|rel_h| + 1e-6)) tau
    score[h][u] = fq[h] fk(u) (q_h . k_u) / sqrt(128) + sum_i r_h[i] P[i][t - u]
    p = softmax over the visible positions and the sink logit;  o_h = sum_u p fv(u) v_u;   up: sigmoid(gate) o, the column's 4 dims of the three heads

tau(t) for full layers: 1 + 0.1 ln(max((t + 1) / 8192, 1)). It is 1 below position 8,192, so for every position of this release; `csl/bsoft.csl tau()` returns 1, the one place to change it.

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

**Numeric window.** |q . k| fq fk / sqrt(128) <= 45.3 tau, |B| is a few units: |y| <= 100 for every tau that the context allows. f32 has room for 2^-100 .. 2^111 (all slots and the sink) without a bias, because the exponent of a page's sum is taken out and put back by
multiplication: what leaves the range at the lower end becomes zero. Hidden slots weigh 2^-110. The sink is cut at 110 / log2 e. `csl/rweights.csl` has the numbers.

**Why nothing can lock.** Every PE does its sends and receives in one fixed order per step, the same for all PEs of a role. Blocking operations only wait for neighbours of the same slice or group that have the same to do at the same time, and the west phase of an exchange is over before the east phase
begins, so none of them needs a buffer. All other transfers run on microthreads; one that finds its receiver busy waits in the network on its own colour
and holds up nobody else. The first word of the next step (`where`) may find a ring PE that is still busy with its last send: it waits in the same way, and that PE needs nothing more from the band PEs that have gone on.

## The old pool (full-attention layers): not in this release

For contexts beyond 1,024 positions; the floorplan keeps room for it, the code below is a first version, tested in the simulator only, and it is **not part of the production program**.

Layers 5, 11, 17, 23 attend to every position. The ring serves them like a window layer: the newest EXT = 1,024 positions, with the relative-position bias. Behind the ring lie the lines of the *old pool*: all positions at distance >= EXT, without that bias. A region has at most one full-attention layer,
and it is the last attention block of the region (R2: layer 5, R5: 11, R8: 17 with three passes each, R13: 23). `csl/{ocache,oscan,osoftmax,oweights,ofill}.csl`, `gen/pool.py` (`old=(L, SP, CM)`).

* **Place**: lines y = H + 2 + R .. H + 1 + R + L; production L = 162 (R5, R8) and 53 (R2, R13). Column roles and the four interleaved pages per line are those of the ring: page (r, c) = 4 r + c, PO = 4 L pages of SP slots per pass; position u is on page u mod PO, in slot u div PO of its pass.
* A position is written to the old pool in the step that makes it (and to the ring), so nothing moves later and going back needs no bookkeeping. Visible at step t: u <= t - EXT, the first n slots of a page: a prefix, no masks per slot.
* **Packet**, only in steps of the full-attention layer, on a colour of its own (ring lines: routers only). Ahead, from the head PEs and from softmax PE c = 0: `[page of t | pass << 12, slot | page, slot of t - EXT or 0xFFFF]` 2 words (`csl/ofill.csl`). Then the 40 words of protocol step 2, down the
  softmax columns the 5 factors of step 3. The head PE takes the packet into memory for this and sends it twice (about 60 cycles later into the ring).
  **For t < EXT the packet is sent as well**, because the position has to be stored; the pool's step ends with that, nothing comes back, and the band does not wait.
* **Units** of one chunk (CM slots) and query head, chunks outside. Cache PE: scores `T[m]` into the line, at most three units under way; values `acc[h] += g sum V w`. Softmax PE: `y = ((T_west + T_east) fk[j]) fq[h]`, weights as in the ring, l[h] summed over the chunks. Scores go before values, so both always have
  something to do. A page without a visible slot sends zeros into the tree and nothing else.
* **Sums**: 48 f32 (l: 3) through a two-level tree along the column. Its root, the first old line, sends them on into the **last ring line**, where they are the beginning of the ring's own chain up the column: ring PEs of that line add them in steps that `[where]` marks. So the band needs neither a
  colour nor a queue nor a rule for them. (The first specification brought them to the band PE, whose six input queues are all taken in these regions.)
* **K lies per chunk** `[dim][slot CM]`, V `[slot][dim]`: the largest stride is CM (64). SP is a multiple of CM.
* Formats: keys and values f16. 8 bits as a compile parameter later (`experiments/E1-numerics` decides the codec).

## Colours, queues

| where | colours | |
|---|---|---|
| band line | 10, with a full-attention layer 11, with an old pool 12, plus the 2 of the link | packets 1, up 2, west 2, east 2, squares 2, rel 1, dyn 1 (regions with a full-attention layer), old packets 1 |
| ring | 15 (+ 1 that passes) | packets 1, up 2, scores 2 per page of a line, weights 1 per page |
| old pool | 17 | packets 1, tree 4 (one of them the ring's `up`), scores 8, weights 4 |

(The old pool's row: not in this release.) Three colours can be kept free on all of them (`gen/pool.py test_pool` reserves them, `gen/wafer.py` needs them). `band.dyn` and the old pool's are allocated last: regions with and without them have the same colours otherwise. A slice PE uses six input queues with a full-attention layer, all there are.

## Measured

Simulator, during development (the programs have changed a little since); from the first sum on its way to the band until the last of the 6 result words is at the mid PE. With time stamps on (about 15 cycles each; the closed loop has none). Every number comes from an exact run.

| step | R | S | old slots per page | cycles | run |
|---|---|---|---|---|---|
| window layer | 2 | 17 | | 2,204 | pool-s17 |
| window layer, **production ring** | 16 | 17 | | **2,388** | pool-prod |
| window layer | 2 | 4 | | 1,727 | pool-w2 |
| full layer with an old pool of one line, chunks of 64 | 2 | 17 | 14 | 4,030 | pool-tn |
| the same | 2 | 17 | 185 (120,000 positions, 162 lines) | 16,923 | pool-tn |

Where the 2,204 go (cycles after the first sum left): 60 sums in, 170 packet at the cache PEs, 520 factors at the softmax PE, 710 first scores there: the softmax PE is busy from here on, 1,070 / 1,380 / 1,710 weights of the three heads made, 1,760 last weights at the cache PEs, 1,990 last values made,
2,060 in the band PE, 2,204. R = 16: 184 more, the way down and up 14 more lines. So the length of a step is: first scores + 3 x about 330 (weights of one head) + 230 (values of one head) + ways.

Old pool, chunks of 64: kernels 662 (scores) and 695 (values) per chunk and head (`tests/micro/*oscan*`), weights about 920 in the softmax PE (`*oweights*`), so the cache PEs set the pace; in the pool a chunk and head take about 1,750: transfers on the microthreads slow the kernels down by 200, the rest is control.
A step takes about 0.95 cycles per product of scores and values. Longer contexts than one chunk per page: 5,200 cycles per 64 slots.

**Bytes** (end of `.data.hi`; a PE has 49,152, and some hundred are its stack), 6 applications, tables of 2 layers, S = 17, R = 16, 162 lines behind it have the same programs as 2:

| program | bytes | |
|---|---|---|
| cache PE of the ring | 32,192 | tables 16,896, keys and values 6,528 |
| softmax PE of the ring | 8,976 | |
| band, slice / softmax column | 15,632 / 12,688 | |
| cache PE of the old pool, 576 slots, chunks of 64 | 46,000; in the closed loop 45,536 | keys and values 36,864, so 8.7 KB are something else, 3 KB of them memcpy |
| .. chunks of 32 | closed loop 45,088 | 608 slots: 47,136 |
| softmax PE of the old pool | 14,080 | |

## Tests

`tests/test_pool.py` in the simulator against `ref/pool_engine.py`, bit for bit, one KV head with a line of feeders that play the mid PEs (`csl/feeder.csl`: all begin a step together; inputs are made there from a few stored ones, and the host reads check sums, because transfers are what a small simulation spends
its time on). `tests/make_pool.py` compares the twin, without a device, with `ref/model.py`: 1,300 positions, window layer, and full layer with ring and old pool: largest error 4e-3 of a vector's largest number with the 16-bit formats, 1.2e-4 with f32 in their place (the polynomial of 2^x).

| run | what | steps |
|---|---|---|
| pool-w2 | window layers, two per visit, closed-loop programs; 70 positions, ring of 32; back by 1, 5, 3 | 140 |
| pool-loop | window + full layer, 3 passes, waves of 2, ring of 24; back by 3, 5, 1 | 324 |
| pool-f | full layer, 3 passes, full ring of random contents, the stream line inside the KV head | 12 |
| pool-prod | R 16, S 17, window 1,024, full ring, from position 5,000 | 8 |
| pool-ob | full layer with an old pool of 12 pages, chunks of 4: from position 0 over the window's end (20), pages without old slots; back over that border | 48 |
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
* A PE has no integer multiplication and no division: `%`, `/` and products by odd constants are calls.
