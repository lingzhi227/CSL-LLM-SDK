# The vocabulary: token embedding, output head, token loop

248,077 real tokens (0 .. 248,076; the checkpoint's 248,320 rows are padded) x 2,048 hidden values, twice: embedding and head are two matrices. They live in two rectangles of PEs, each with its own bits per value
and its own shape. The driver and the lookup PEs sit beside the head. Generator and host side `gen/strip.py`, programs `csl/vocab/`, twin `ref/strip_engine.py`.

**sim** = measured in the simulator (SDK 2.10.1), **link** = sizes of linked programs at production width (`tools/strip_size.sh`), **model** = computed from those. On the CS-3 the vocabulary
has run as part of the whole model since wafer-hw-003, with the real weights; alone it has run in the simulator only ([results](results.md), sections 1 and 6).

## 1. Where it goes

From E1: head 8 bits, embedding 4 bits, a scale per token and 64 values. The places of design.md section 5: **A** below the n-gram table, x 645 .. 754, y 1072 .. 1169 (110 x 98 = 10,780 PEs), **B** slot (3,3) under its two
pools with the 9 spare rows, x 387 .. 515, y 459 .. 524 (129 x 66 = 8,514 PEs).

**It does not fit into A and B alone; with 20 rows of 129 PEs of the pool slot (4,7) it does**, and those rows are the head's (gen/engine.py keeps them free). That slot holds three pools of 36 rows, so 21 rows are left;
they lie between layer 39, which sends x, and A.

| Rectangle | PEs | What is in it | Bytes used of 49,152 (**link**) |
|---|---:|---|---:|
| **A**, 110 x 98 | 10,780 | head, first 201,432 tokens: 327 rows of 32 head PEs = 10,464, 96 roots, 109 pick PEs, gate; row y = 1072: driver, 64 lookup PEs, 4 hash PEs, 41 idle | head PE 48,144 at 616 tokens x 64 values: 1,008 left for the stack |
| **C**, slot (4,7), x 516 .. 644, y 1021 .. 1040 | 2,580 | head, the other tokens: 76 rows of 32 = 2,432, 128 roots, 19 pick PEs, 1 idle. 46,816 places, 171 more than needed | the same program |
| **B**, 128 of 129 columns x 61 rows | 7,808 | embedding: 60 rows of 128 PEs, 4,160 tokens x 16 values each, 128 roots | 46,896: 2,256 left |
| together | **21,168** | | |

What is missing without C (a row of 32 head PEs holds 616 tokens, 403 of them are needed):

| Head in | Rows of 32 | Tokens without a place |
|---|---:|---:|
| A alone | 327 | 46,645 (19 %): 76 rows of 32 |
| A and the 7 rows that the embedding leaves in B when its PEs are as full as they link (4,330 tokens, 59 rows) | 351 | 31,861 (13 %): 52 rows of 32 = 13 rows of 129 |
| A and 16 rows of B, if an embedding PE held 64 values instead of 16 (a scale per 64 values is stored once instead of four times: 1,265 tokens x 64, 50 rows; **model**, not built: the roots would have to exchange their values) | 387 | 9,685 (3.9 %): 16 rows of 32 = 4 rows of 129 |

Without any further place some tokens would have to get fewer bits: 8 bits for the first 134,288 (two thirds of A) and 5 bits for the other 113,789 (the rarer ones, the numbers follow the frequency roughly) in the last third of A and 7 rows
of B: 252,392 places (**model**: 888 tokens a PE at 5 bits; `Vocab` would need bits per part, now one assertion). Or the whole head at 6 bits in A alone: it links (768 tokens, 46,944 bytes) but takes 79,700 cycles.

**Shapes.** A pick column takes the sums of up to two blocks of 32 columns on either side. A is transposed, pieces along y: [64 | P | 32] = 97 rows and the row beside the n-gram table for the driver; x = 645 the roots, 109 columns
of tokens. C is [64 | P | 64] = 129 columns. An outer block's sums pass through the routers of the inner one.

**The embedding with a scale per 16 values** costs the wafer nothing, the PEs hold 16 values and a scale each in any case. On the real matrix the rounding error is 0.0713 of the rms instead of 0.0929 with a scale per 64
(`tools/pack_vocab.py`), 41 % less of its square. Both tables are written (`embed`, `embed16`). **`embed16` is the one loaded** (it costs no room); `embed` would have its scales stored four times. Its KL against the exact model: 0.023, against 0.027 with a scale per 64 (experiments/E1-precision).

Sizes and times of a head PE for other bits (**sim**: products and scales on one PE; all PEs work at the same time):

| Bits | Tokens x 64 values, batches | Bytes used (**link**) | Cycles |
|---:|---|---:|---:|
| **8** | 616, 4 | 48,144 | **32,700** |
| 6 | 768, 4 | 46,944 | 79,700 (six bits do not tile 16-bit words) |
| 5 | 768, 1 | 44,928 | 35,500 |
| 4 | 768, 1 | 36,896 | 38,300 |

| Bits of the embedding | Tokens a PE (16 values) | Bytes used (**link**) | Rows with the roots' |
|---:|---:|---:|---:|
| 3 | 5,300 | 47,600 | 48 |
| **4** | 4,160 | 46,896 | 61 |
| 5 | 3,600 | 48,416 | 70 |
| 8 | 2,400 | 48,544 | 105 |

**The head is the longest single step of a token**: 32,700 cycles against about 24,150 of a region. That is 3 % of a token without drafts, but results leave the head one after the other: of several drafts in a round the second and
later ones cost 32,700 cycles each. A lever that is not built: sums in f16 inside a PE (`@fmach`, 4 per cycle instead of 2). Tried on one PE at 4 bits: 26,100 instead of 38,300 cycles, error 0.3 % of a partial logit for x of
size 1 (**sim**). It needs a power of two for x per token: with the fixed 2^10 of the trial, x above 64 overflows and very small x are lost. The 8-bit codes' own error is 0.6 % of the weights, so for them the trial's 0.3 % would no longer be negligible.

## 2. Formats

A value is (u - 2^(B-1)) s: code u of B bits, s an f16 per token and piece of 64 (head) or 16 (embedding) hidden values, times a power of two 2^k of the whole matrix so that it is a normal f16. The codes are made for the
scale as it is stored. A code in the low 10 bits of an f16 is the subnormal number u 2^-24, exact on the CS-3 (measured by the Gemma engine): unpacking is masks and shifts only.

* **Head** (`csl/vocab/logits.csl`): tokens in NB batches of n; a hidden value of a batch is a contiguous run of words, no descriptor has a stride. 8 bits: two codes a word; 5: three; 4: four; 6: eight in three words.
  Codes that can be used where they stand (bits 9..5, 7..4) are not shifted; their tokens' sums are 32 or 16 times larger, the stored scale is that much smaller.
  acc = start + sum of u 2^-24 x over the 64 values, in order, one f32 rounding each; then times the scale. start = -2^(B-1) 2^-24 sum(x), made by the root PE, comes with x.
  The logits stay multiplied by 2^(k-24): the same for all, changes no maximum.
* **Embedding** (`csl/vocab/values.csl`): a record of 1 + B words per token: scale, 16 codes of B bits behind each other. The f32 value is exact.

## 3. Programs and the way of a token

| Role | PEs | Program | Bytes used / stack room (**link**) | Input queues, output queues | Own colours |
|---|---:|---|---:|---|---|
| head | 12,896 | `head.csl`, `logits.csl` | 48,144 / 1,008 | 2 (x, row sum), 1 | x line 1, chain 2 per block |
| head root | 224 | `hroot.csl` | 10,768 / 38,384 | 6 (bus, 4 lanes, chain), 2 | bus 1, chain 2 (64 of them take lanes: 32 from layer 39, 32 from M) |
| gate | 1 | `gate.csl` | 5,136 / 44,016 (two sources) | 2, 2 (bus, kinds to the driver) | kinds 1 |
| pick | 128 | `pick.csl`, `arm.csl` | 14,320 / 34,832 | at most 6 (1 .. 4 blocks, 2 or 3 neighbours), 1 | 6 in A, 4 in C |
| driver | 1 | `driver.csl`, `guess_*.csl` | 41,840 / 7,312 (with M) | results 2 (at most 5), kinds 1, answers 1; 2 | id, results |
| lookup | 64 | `lookup.csl` | 13,232 / 35,920 | 2, 1 | 3 |
| embedding | 7,680 | `embed.csl`, `values.csl` | 46,896 / 2,256 | 3 (id, column sum 2), 1 | 4 |
| embedding root | 128 | `eroot.csl` | 4,784 / 44,368 | 3, 2 | lanes to layer 0 and to M |

Every queue is bound once. At most 11 colours on a PE, the passing ones included. In C the colours 0, 2 .. 5, 16 and 17 are free on every PE (the links of the pools can pass), in B fourteen are.

1. **Token in.** The driver sends [token, tag], the tag's bits 19 .. 0 are the position, the others 0. One colour, one tree: to the hash PEs, to the roots' row of the embedding, up and down its columns.
2. **Embedding.** The PE of a column that holds the token gives its 16 values, the others zeros; the column's tree sum goes to its root; the root sends [16 x f32, tag], 17 words, to its stream PE of layer 0 on its own
   lane. The 128 lanes share one colour: nearer rows belong to columns nearer to the region, so they nest.
3. **x out of the last region.** Stream PE i sends 16 f16 (8 words) on lane i mod 4 to the root of piece i / 4 in the block beside the gate (in A).
4. **x to all blocks.** These 32 roots pass their pieces to the gate, the nearest one's first, each sending its own words and then those behind it straight through. The gate puts the 1,024 words on a bus along the roots' row
   and on to C; every root keeps its 32 words, makes the start value and sends both down its line.
5. **Logits.** Products and scales, four batches of 154 tokens; a chain per row of 32 head PEs sums the partial logits of a batch while the next one is made, and ends in a pick PE.
6. **Choice.** The pick PE folds neighbours and walks back down to the first of equal maxima; then a tournament along the pick column (inputs from 1, R and R^2 rows farther, R = 5) and the
   driver's choice among the columns' best. Everywhere: the larger logit, then the lower token.

## 4. Cycles of the whole way (**model**: the kernels above, the collectives' cost model for the CS-3)

x lanes 484 PEs 1,100; chain and bus 1,700, on to C 400; line 300; head PE 32,700; last batch's sum 600; choice in the pick PE and along the column 1,600; result and driver 700; id to the embedding 2,100; values and column
sum 800; lane to layer 0 900: **about 43,000 cycles between the last region and the first**, 4 % of a token; 10,000 without the products.

## 5. The token loop

`csl/vocab/driver.csl` (its header is the specification). The host writes a prompt (4,096 tokens at most at a time), launches `f_run`, polls `vcnt`, reads `vlog`; it is not in the loop. A turn ends at a stop token (248046, 248044), after
max_new tokens, when the context is full, or when no logit is a number; `vcnt[8]` says which. `vlog` is a ring of 2,048 tokens, about a second of decoding. So the host never allows more than 2,048 tokens beyond what it has
read: it raises `vctl[1]` while it reads (`host/service.py`), and when it is held up the turn ends there and goes on in another one, with the last token as its prompt. `f_init(1)` starts a new conversation at position 0. Going back to an earlier position (Gemma's `f_init(2)`, `(3)`) is not
there: the GDN states keep 8 versions only.

**Proposed tokens.** A queue behind the last certain token. They are fed like certain ones, at most `min(vctl[5], GMAX)` places ahead, GMAX = V - 1 = 7: the newest wrong position is then 6 behind the one that is fed
again, and the state version before that one still exists. Results come back in order; the first one that differs from its place's proposal takes back everything behind it (the results of what was already fed are ignored,
the right token goes in with the position of the wrong one).

**Who proposes** is a module of the driver (`src`); the driver's header says what it does: `init()`, `certain(token, position)` (every certain token as soon as it is known), `passed(token, q, ask, serial)` (the result of
position q - 1 has come back and the token at q is certain: every position once, in order), `want(serial, known, tail, q, proposed)` (what may follow the chain's end?), and `answer(token, number)` (M's answers); it calls
`propose(serial, token)`. Every end of the chain has a number; a proposal for an old end is dropped. Built: `guess_m.csl` (the drafting layer M), `guess_lookup.csl` (what followed the last three tokens the last time they
occurred) and `guess_none.csl`.

**The drafting layer M** (design.md section 6; `Vocab(source="draft")`). Messages to M go out on the tokens' colour, before tokens that wait. Tag: bits 19 .. 0 a position, bit 31 for M, bit 30 from M's own streams, bit 29 an answer is wanted.
* After every certain result of position q - 1, also in the prompt, M gets [token q, q - 1]: it so sees every certain position once, in order. The message for the last token of a turn goes out with the first token of the
  next turn, when the token behind it is known. With bit 29 if the token is the chain's end and nobody has been asked about that end yet (asking again while a question about it is under way would cost a pass).
* An answer is proposed; if there is room for one more, M gets [draft, bits 31, 30, 29, q - 1], q the draft's position: the message's position is always its token's less one. Room comes back with every certain token, so a chain
  goes on while its first tokens are checked (`vcnt[14]` counts that). The ends of the questions under way are kept in order (16 at most), across turns; an answer for an old end is dropped (`vcnt[12]`).
* The embedding roots send M's messages on a lane of their own (`colors["em"]`), all others on layer 0's: layer 0 never sees M's, and neither holds the other up.
* M's x (8 words per stream PE) goes to the roots of the other block beside the gate (`colors["xm"]`). The gate (`csl/vocab/gate.csl`) puts whole vectors on the bus: the one whose first word came first; after a vector the
  other source has the right of way. Before each vector it sends the driver one word, 0 main or 1 draft, on a colour of its own; the results come in that order. Nothing can interleave: the bus has one sender. No cycle of waiting:
  a vector that waits holds up only its own source; both sources send all of a vector once they have begun; the head needs nothing but the driver taking results, and the driver always takes them.
* On the wafer both sets of lanes nest only if M is mirrored against layers 0 and 39: the chain of slots does that (19 north-south hand-offs). `placed()` refuses the other orientation.
**Pace.** `vctl[6]` is the least number of cycles between two tokens. With 0 the driver feeds as fast as the fabric takes tokens: several of them then stand in front of layer 0, a certain token waits behind wrong ones, and the n-gram
rows of several tokens wait in the table's roots ([ngram.md](ngram.md)). It is a matter of speed only: no result depends on it.

**Tokens under way.** The driver feeds a token only while fewer than `FLIGHT` = 39 are under way (`gen/strip.py`): one for each region in front of the last layer. So every token it has sent finds a region to wait in, even
if layer 39 stands still, and what it sends M behind the tokens gets through.

**M's streams.** M keeps layer 39's streams in a ring of 8 places by position (design.md section 6) and gets the message for position p after p's result has come back. A hand-off whose place still holds a position that M has not
begun stays where it arrived, and M takes no other one: layer 39 waits, and behind it the chain (`csl/stream.csl`, `ring_take`). So M's cache gets the right streams at any pace, and while M is the slowest stage a prompt is read
at M's speed. It cannot lock up: M waits for the message of a position whose result the driver already has or gets without M's help, and that message stands behind at most `FLIGHT` tokens. In decode the ring is never
full: at most 7 drafts are under way behind the last certain position.

Until 21 December 2026 nothing held layer 39 up and the pace alone kept M near enough. At a pace of 36,000 cycles M fell more than 8 positions behind (wafer-hw-009); the streams it needed next had been
overwritten, it waited for them for ever, and with it the wafer: M stood at 2,167, its ring held 2,264 .. 2,271.

## 6. Interfaces

* **To the first region**: a lane per stream PE, 17 words [16 x f32, tag], colour `colors["e"]`; `ways["e"][i]` = corners from the column's root to stream PE i. The values are the same for all four streams.
* **To M**: the same 17 words of M's messages on `colors["em"]`, `ways["em"][i]` from the same root.
* **From the last region**: 8 words (16 x f16, the vector that the model's output matrix takes: after the final mixer) per stream PE, colour `colors["x"][i % 4]`; `ways["x"][i]` = corners to the root. No tag; results are counted.
* **From M**: the same, `colors["xm"]`, `ways["xm"]`, to the other block beside the gate. Both must put the same piece at the same place of the bus; the generator checks it.
* **To the hash PEs of the n-gram table**: the driver's [token, tag] on `colors["id"]`: `ways["id_taps"]` = PEs on its way that take it too, `ways["more"]` = further branches. A hash PE keeps the last tokens by position (a position may come
  again with another token), takes 2 words per token, position 0 starts a new context, and drops messages with bit 31. `ways["req"]` and `colors["req"]`: where their requests pass the driver's row; held free there.
* **The lanes are entirely the vocabulary's**: `placed()` gives their ways from end to end, through the regions' PEs, with the stream PE's ramp at either end; region programs draw no lane routes and only bind
  the colours as parameters: layer 0's stream PE i and M's take `colors["e"]` and `colors["em"]` (one colour for all of them, `c_embed`), layer 39's stream PE i sends on `colors["x"][i % 4]` and M's on `colors["xm"][i % 4]` (`c_head`).
  On region PEs a lane uses one colour (the four x colours take turns row by row), so those colours come from the ones that regions leave free (13, 16, 17, mostly 12). The lanes to layer 0 cross the rows of the pools in
  slot (3,3), the only way north out of B: there `e` must be one of the two colours a pool leaves free.
* **Colours from outside** (for gen/engine.py): `placed(a, colors=None)` (or `ways_only(a)`) gives `Vocab.groups`, {group: [PEs of every way]} of every stream that leaves a rectangle: ids, bus, e, em, x0 .. x3, xm0 .. xm3, res2.0, req.
  Each group needs one colour that is free on all its PEs outside the rectangles. `placed(a, colors=dict(id, e, em, x=[4], xm=[4], bus, res2=[1], req))` then holds these colours inside the rectangles exactly on the PEs the ways cross,
  and the pools' links (`links`, 4 and 5) on B and C, and gives out its own colours around them. `Vocab.body`, `header` and `foreign` are as they were.
* **Positions** are parameters: rectangles `At(x0, y0, mirror x, mirror y, transpose)`, ways by their corners. The generator refuses two streams of one colour on a PE, a way that ends where nobody reads, and a root that does not get four lanes of one group.
* `gen/strip.py --placed --nt 616 --nb 4 --bits 8 --ent 4160 --rows2 19` puts the production vocabulary into A, B and C, with M, checks every way and prints what it needs of others' PEs (routers only; the numbers are
  examples, gen/engine.py chooses them):

| Where | What | Colours |
|---|---|---|
| layer 39, slot (4,6), from its stream column to the east edge | x lanes along the rows | one per row (the four take turns row by row) |
| n-gram table, x 646 .. 677 | x lanes along rows 783 .. 911, then down to A | 4 |
| n-gram collector column x = 645 | ids, y 459 .. 1071; bus to C and result from C, y 1021 .. 1071 | 1; 2 |
| layer 1, slot (4,3), row 459 | ids | 1 |
| pools in slot (3,3); layer 10, slot (3,2) | embedding lanes: up the columns, then along the rows to the east | 1 |
| layer 0, slot (4,2), west half | embedding lanes along the rows | 1 |
| M, slot (4,5), from its stream column to the east edge | M's x lanes along the rows | one per row |
| n-gram table, x 678 .. 709 | M's x lanes along rows 654 .. 782, then down to A | 4 (may be those of layer 39's: they do not meet) |
| layer 3, slot (3,4); layer 4, slot (3,5); the spare rows; M's west half | lanes to M: down the columns from B, then along the rows to the east | 1 |

  It works for both orientations of layers 0 and 39. C needs its 20 rows free of pools; the pools' links pass through it.
* **Real weights**: `tools/pack_vocab.py` writes the tables (1.1 GB: `head`, `embed`, `embed16`; codes, f16 scales, a json each; least-squares scales as in `ref/quant.c`, then rounded to f16 and
  the codes made for them). `Table.load(dir, name)` reads them.
* **Host**: `gen/strip.Host.load(head, embed)` (two `ref/strip_engine.Table`), `barrier()` (reads back from every PE that was written: a launch overtakes uploads on the CS-3), `start_turn`, `counters`, `read_log`.

## 7. What has been checked

The tests and their results: [results](results.md) section 6, with the simulator's silence limit: the SDK's memcpy controller gives up when the host says nothing for some 20,000 to
40,000 simulated cycles, so a test in the simulator reads at least every 0.5 s (`tests/test_strip.py --poll`, the default).

## 8. How to run

From the repository root; `framework/tools/sim.py` runs a program on a node with the SDK (its docstring), the size check needs `cslc` of SDK 2.10.1:

```
python3 framework/tools/sim.py micro vocab_loop --node NODE --model models/qwen4 --size 3x1 --seconds 6000 --params NL:1,N:64,GMAX:7,LIMIT:400,STAGE:300,DELAY:6000,MDELAY:1500,SRC:2     # the token loop with a one-PE M, 12 turns
python3 framework/tools/sim.py micro vocab_loop --node NODE --model models/qwen4 --size 3x4 --seconds 6000 --params NL:4,N:128,GMAX:7,LIMIT:512,STAGE:300,DELAY:2600,MDELAY:0,SRC:1     # the same with the lookup PEs, 9 turns
python3 framework/tools/sim.py run strip-m --node NODE --seconds 9000 --build "models.qwen4.gen.strip --draft --shape 21 --side col --ids --nt 12 --nb 2 --bits 8 --rows 4 --ent 48 --delay 1500 --stage 300 --limit 100" --test "models/qwen4/tests/test_strip.py --new 12"     # the strip with M
python3 framework/tools/sim.py run strip --node NODE --seconds 12000 --build "models.qwen4.gen.strip --shape 21 --side col --transpose --flip --ids --bits 8 --nb 2 --nt 12 --rows 5 --ebits 4 --ent 48 --channels 4 --delay 1500 --stage 300 --limit 90" --test "models/qwen4/tests/test_strip.py --new 6 --threads 2"
sh models/qwen4/tools/strip_size.sh --nt 616 --nt2 616 --nb 4 --bits 8 --ent 4160 --ebits 4                   # every program class at production width, with M: bytes and stack room
python3 models/qwen4/gen/strip.py --placed --nt 616 --nb 4 --bits 8 --ent 4160 --ebits 4 --rows2 19            # the production places and what they need of others' PEs
```

**Real weights**: `tools/pack_vocab.py --model MODEL --out VOCAB --processes 6 --embed-piece 16` (4 minutes with 6 processes; 1.1 GB: `head` 8 bits, `embed16` 4 bits with a scale per 16
values, the one loaded, `embed` with a scale per 64).
