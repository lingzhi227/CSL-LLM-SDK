# Architecture

The engine is a spatial dataflow program. Every part of the model has its own processing elements (PEs) on the
wafer and keeps its weights there, so a token flows through the wafer from the embedding table, through the 64
layers, to the vocabulary head, and back to the table as the next input. No PE coordinates the others: each starts
its work when its data arrives. This page describes the program from the wafer map down to the PE roles, then the
closed token loop with speculative decoding, the KV cache, the conversation reset and the MTP region.

This page describes the release program, rc3. Cycle counts quoted for a block or a part were measured on the
earlier release rc2, which runs the same blocks; rc3's speeds are in [results](results.md). Cycles are the wafer's
clock, 749 MHz.

## 1. The wafer map

The CS-3's WSE-3 has a 762 x 1,172 fabric of PEs. Each PE has 48 KB of SRAM, a router with 24 colors (virtual
channels) and runs its own program. The SDK's host-transfer runtime (memcpy) takes the outer columns and rows and
colors 20-23, which leaves a program area of 755 x 1,170 PEs. The release program uses it like this (x to the
east, y to the south, program coordinates; the placement `v3p-final-b16-trim` of `gen/floorplan.py`):

```
x:   0                   347 349                  696 697          754
y=0  +-- KV strip (20 rows) --+ +-- KV strip ----------+ +--------------+
20   +---------------------+ +---------------------+ |  vocabulary  |
     |  region 0           | |  region 1           | |  head        |
     |  layers 0-15        | |  layers 16-31       | |              |
564  +---------------------+ +---------------------+ |  final norm, |
565  | KV |  MTP region, x 188-518, y 565-604 | KV  | |  lm_head,    |
608  +-------- middle strip (44 rows) -------------+ |  argmax; the |
609  +---------------------+ +---------------------+ |  corner at   |
     |  region 3           | |  region 2           | |  (725, 583)  |
     |  layers 48-63       | |  layers 32-47       | |              |
1153 +---------------------+ +---------------------+ |              |
1154 +-- KV strip (16 rows) --+ +-- KV strip ----------+ +--------------+ 1166
```

* **Four regions** of 348 x 545 PEs hold 16 consecutive layers each, placed in a snake: region 0 top left, 1 top
  right, 2 bottom right, 3 bottom left. Each hands its output to the next, and region 3 to the vocabulary head.
* **The vocabulary head** (58 x 1,167 PEs at x = 697) applies the final RMSNorm, multiplies by the BF16 lm_head
  (248,320 x 5,120, 2.54 GB) and takes the argmax. Its head row is in the middle (y = 583); its corner PE runs the
  token loop. It has two inputs: region 3's output and the MTP region's (section 11).
* **The MTP region** (331 x 40 PEs in the middle strip) runs the checkpoint's MTP layer, which drafts tokens for
  speculative decoding (sections 6 and 11).
* **The KV strips** above, between and below the region rows hold the far KV pools (section 7) and part of the
  embedding table.
* **The embedding table** has no block of its own: its packed rows live in the regions' compute cells and in spare
  PEs (section 5).

Weights take 25.8 GB in the regions (6.45 GB per region), 2.54 GB in the head, about 0.6 GB in the MTP region and
about 1.95 GB of packed embedding records. They are loaded once, at start-up.

The generators in `gen/` produce this program: `gen/mlp.py` one region, `gen/lmhead.py` the head, `gen/mtp.py` the
MTP region, `tools/embed_parts.py` the embedding plan and `gen/wafer.py` the whole wafer (four copies of the region,
the hand-offs, the head, the MTP region, the lanes between them and the embedding's routes); `tools/build_rc3.sh`
runs them with the release's options. Every PE program is a file in `csl/`; the generators give each PE its
program, its parameters and its routes.

## 2. A region: 16 layers

Qwen3.8 has 64 layers in a repeating pattern of three Gated DeltaNet (GDN) layers and one full-attention layer.
Each layer is a mixer block (GDN or attention) followed by an MLP block, each with an RMSNorm before it and a
residual add after it. A region holds 16 layers, so 32 blocks: 12 GDN, 4 attention and 16 MLP.

### Roles

| Role | Where | What it does |
|---|---|---|
| head | the head row (y = 272 of the region), one per cell column | owns 16 values of the residual stream h (bf16); the RMSNorm; quantizes the normalized input to FP8; sends it down its column; receives the column sums and adds the residual |
| cell | 320 columns x 544 rows | holds a tile of every weight matrix of the region's 16 layers (FP8 codes and their block scales); multiplies the tile by the vector it receives and passes its partial sums on |
| row end | the row-end column (x = 160) | receives a row's sums; does the block's elementwise work (SiLU x up for the MLP, links to the mixer bands); sends the result along its row |
| GDN band and state PEs | east of the row ends (x = 161 ...) | the GDN mixer: causal convolution, gates, the q/k normalization, and the recurrence on the 128 x 128 f32 state of each value head |
| attention band | x = 178 | the attention mixer's row ends: q/k RMSNorm, partial RoPE, the output gate, the FP8 quantizer of K and V |
| KV pages | the 9 columns east of the attention band | the paged KV cache: scores, softmax partials and value sums for the positions they hold (section 6) |

The head row and the row-end column sit in the middle of the region (`--centre`), which halves the depth of the
multicasts and reductions along them.

### A block in two phases

Every matrix-vector product is one phase in one of two orientations:

* **A**: each head multicasts its input block down its column; every cell multiplies its tile; the partial sums
  reduce along the rows to the row ends.
* **B**: each row end multicasts along its row; every cell multiplies; the partial sums reduce along the columns to
  the heads.

A block is an A phase, the row ends' elementwise work, then a B phase, so the hidden vector always comes back to
the heads and no transpose is ever needed. The routes are the same for all 32 blocks; only the tile shapes and the
packet lengths change, from per-layer tables in the cells. Per layer:

```
n = bf16(h * rsqrt(mean(h^2) + eps) * (1 + w_in))      heads: RMSNorm (f32 math, one bf16 rounding)
mixer: A (in-projections) -> GDN or attention at the bands -> B (out-projection)
h = bf16(h + bf16(mixer output))                        heads: residual
n = bf16(h * rsqrt(mean(h^2) + eps) * (1 + w_post))
MLP: A (gate, up) -> row ends: SiLU(gate) * up, quantize -> B (down)
h = bf16(h + bf16(MLP output))
```

The RMSNorm needs the sum of squares of all 5,120 values: a reduction along the head row and a broadcast back
(`csl/lib/headnorm.csl`). Activations are quantized to FP8 in groups of 128 values, as the checkpoint's FP8
recipe prescribes (`csl/lib/fp8.csl`).

**Measured cost** (full size, CS-3, short context): a GDN block about 10.7k cycles, an MLP block about 9.1k, an
attention block about 18.5k. A region's pass is about 345k cycles; the four regions, the hand-offs and the head make
1,414,886 cycles per token, 530 tok/s (rc2, one position per pass).

### Weights in the cells

A cell keeps its tiles of all 16 layers: 32 blocks of FP8 codes with their 128 x 128 block scales, repacked at load
time so that a 6-operation vector sequence decodes them into f16 operands without a table. The release uses
**memcpy-free cells**: the cells carry no host-transfer runtime (2,896 B more room each), and their weights stream
in through their column's head on the A multicast's color (`gen/mcfree.py`, `csl/lib/cellload.csl`), about 230 MB/s
per region.

## 3. Hand-offs between regions

After its 16th layer a region's heads send h (5,120 bf16 values, packed two per 32-bit word) to the next region's
heads over the fabric (`gen/handoff.py`, `csl/lib/handoff.csl`). A hand-off is a set of lanes: a lane merges the
words of a run of source heads into one stream, travels along a row or column that no other route needs, and peels
the words off at the sink heads. The next region starts its pass as soon as its words arrive. The last region hands
h to the vocabulary head the same way. A hand-off costs a few thousand cycles, about 0.3 % of a pass.

## 4. The vocabulary head

`gen/lmhead.py` builds the head: 57 columns x 1,166 rows of cells, each with 90 inputs x 213 rows of the BF16
lm_head (38 KB per cell), plus a head row, a row-end column and the corner.

1. The head row computes the final RMSNorm and multicasts the normalized vector down the columns.
2. Each cell computes its 213 partial dot products in f32.
3. The row ends reduce them, round the logits to bf16, and find their local maximum and its first index.
4. Two reductions along the row-end column find the global maximum and then the smallest index that has it, which
   is what `torch.argmax` returns for the first maximum.

The head takes about 22k cycles per token, 1.6 % of a pass.

## 5. The embedding table

The token embedding (248,320 x 5,120 bf16 values) is packed without loss into fixed 12-bit records, with raw rows
for the values a record cannot hold (`host/embed_pack12.py`), in 320 slices of 16 values, one per head of region 0.
The records live in about 512,000 holders: the memcpy-free compute cells of all four regions (488,035 cells; a
holder role beside the cell's blocks, `gen/mlp.py --embed-cells 603`, `csl/lib/embed_holder.csl`), whole PEs in
the KV strips and the regions' idle GDN rows. For each token the corner sends the id on a tree of routes to the
holders of its rows; each slice's holder sends its record up a lane to its head in region 0, which decodes it
(`csl/lib/embed_decode.csl`). A lookup takes about 5,500 cycles (median) to region 0's heads.

Which holder keeps which rows, and the routes, are a plan computed once by `tools/embed_parts.py` (about 20
minutes, part of `tools/build_rc3.sh`); its `spec.json` is one of the two build outputs the host reads at load,
when it packs every holder's table from the checkpoint. Design and measurements: [embedding](embedding.md) §10.

## 6. The closed token loop

The corner of the vocabulary head (`csl/lmhead/corner.csl`) runs the loop:

* At the start of a turn the host writes the turn's id, the number of prompt ids and passes, up to 4 EOS ids and
  the first 2,048 prompt ids into the corner's control array, and launches the program **once**.
* The corner sends the first prompt id to the embedding's holders on its own routes. Every pass then runs on its
  data: holders -> region 0 -> 1 -> 2 -> 3 -> head.
* After each argmax the corner logs [token, cycle counter] in a ring of 2,048 entries and sends the next input: the
  next prompt id while the prompt lasts, then the token it just made.
* It stops after the budget of passes or after a generated EOS id. No pass runs past the EOS, so the KV state ends
  exactly at the EOS position.

The host (`host/closed_loop.py`) reads the log every 2 ms and streams each token as it appears. A prompt longer
than the ring is written ahead in pieces while the wafer consumes it, and the budget is raised to match. Because
the wafer's own cycle counter stamps every token, the reported speeds are the wafer's, independent of the host.

**Turns.** A new turn id in the control array starts a new turn of the same conversation: the KV cache and the GDN
state carry on, and the turn's input starts with the token the last turn ended on (its EOS, made but not fed back).
So a reply prefills only the new message. `host/session.py` builds the multi-turn session on this.

**Speculative decoding.** The release program verifies drafts (`gen/wafer.py --verify 3`). Every token that enters
region 0 also starts a step of the MTP region, which drafts the token one position further (section 11). A pass
issues the certain token and up to 3 drafts one after the other, so the regions work on up to 4 positions at once;
the head compares each output with the next draft and keeps the run that agrees, plus one certain token. The
positions after the first disagreement are rolled back: the GDN layers keep versions of their state per position
(`gen/mlp.py --mtp-k 3`) and the attention's position tag rewinds (`--loop-tag`), so the next pass continues from
the last verified position. The tokens are exactly those of plain greedy decoding; only the tokens per pass change
(the client's "MTP: E" figure). The corner's log records every pass (the certain token, the drafts, how many were
accepted), and the host checks it against its own replay of the verdict (`host/closed_loop.py`,
`host/mtp_log.py`). A turn cannot be stopped mid-way in this mode: it runs to an EOS or its token budget.

## 7. The paged FP8 KV cache

Each region has 4 attention layers with 4 KV heads each. A KV group (one KV head, across the region's 4 attention
layers) keeps its cache in **pages**: one page is a row of 9 PEs, 8 cache PEs that hold a 32-dimension slice of
the 256-dimension head each, and one softmax PE. A group has 136 pages, one per row of its band, and each cache PE
holds **132 positions** for all 4 layers. Beyond its slot (136 pages, one per row of its band), every group has a
far sub-pool of 200-209 pages in the KV strips, which its band reaches over corridors through the slot's columns
(`gen/region_attn.py`, `tools/data/v3p-final-b16-trim-bands.json`): 336-345 pages, and 336 x 132 = **44,352
positions** in the smallest pools, the release's context.

* **Format.** K and V are stored as FP8 E4M3 codes with one power-of-two scale (E8M0) per position, head and
  32-dimension slice: 2 x (32 + 1) bytes per position and layer, 264 B per position on a cache PE. The decode back
  to f16 is exact. See [numerics](numerics-and-quality.md#2-the-fp8-kv-cache) for why and how it compares with the
  official bf16 cache.
* **Fill.** Positions fill the pages breadth first, so at context t each page holds about t / 136 positions and all
  pages work in parallel.
* **A step.** The band multicasts q to the group's pages and appends the new K and V to the page whose turn it is;
  every cache PE computes its scores; the softmax PEs and a reduction over all pages give the maximum and the sum;
  the cache PEs compute their part of the weighted value sum, which reduces back to the band. The numerics follow
  the reference's eager bf16 attention (scores in bf16, normalized probabilities rounded to bf16).
* **Cost.** Every pass reads all positions of the context, so the time per token grows linearly with the context
  (rc2: about 8,656 cycles more per token for every 136 positions). The speeds against context are in
  [results](results.md).

The pool's geometry, routes and cost model are in `gen/kv_pool.py`; the cache and softmax PEs are
`csl/attn/cache_kv.csl` and `csl/attn/softmax_kv.csl`.

## 8. The position tag and the conversation reset

The attention PEs need the position of every pass (for RoPE and for the KV fill). In the release program they take
it from a **position tag** rather than from counters of their own (`gen/mlp.py --pos-tag`, `gen/ptag.py`): the
head next to each region's centre keeps a control word that advances by one per pass and sends it through a relay
PE to the root of every KV group's band, and the band and the pool derive everything from it.

A new conversation (`WaferDevice.reset_conversation`) therefore needs no reload:

| State | Reset |
|---|---|
| attention positions, KV fill, RoPE | the host writes 0 into the tag's control word of every region (4 words) |
| stale K and V | none: slots past the fill are never read, and the new conversation overwrites them |
| GDN recurrent state and convolution history | zero uploads (151 MB of state, 8 MB of history); the band PEs read layer 0's state from their stores at a pass's first step, so they see the uploads |
| the turn | the next turn id |

On the CS-3 the reset takes about 1.2-1.3 s, almost all of it the GDN state upload, and a conversation run again after a
reset gives the same tokens, bit for bit, as its first run.

The previous build, rc1, latched the positions when the program was loaded, so a new conversation meant a reload
(about 15 minutes). The server still supports such builds (`--allow-reload`).

## 9. The host side

| Layer | Files | Role |
|---|---|---|
| checkpoint and packing | `host/checkpoint.py`, `gen/weights.py`, `host/region_uploads.py`, `host/lmhead_uploads.py`, `host/mtp_uploads.py`, `host/embed_pack12.py`, `gen/embed_cells.py` | read the safetensors as they are (numpy only) and pack every PE's words |
| device | `host/wafer_device.py` | load the program, upload the weights, start it, run passes or closed-loop turns, reset a conversation |
| loop protocol | `host/closed_loop.py`, `host/mtp_log.py` | a turn as a stream of (token, cycle counter) from the corner's log; long prompts; the stop; the verify passes and their replay |
| session | `host/session.py` | one program load, turns of one conversation, the context limit, stop, reset, idle hold and release; a stub with the same protocol on a model of the corner (`host/corner_model.py`) |
| service | `serve/` | chat template and tokenizer, the scheduler (requests to the one resident conversation), the OpenAI-compatible HTTP server, the client, the launcher |

The service is described in [running on ALCF](running-on-alcf.md).

## 10. How the pieces were verified

Each PE program was first tested at reduced size in the SDK's simulator against a numpy model of the engine's exact
operation order (`ref/`), then at full size on the CS-3 with the checkpoint's weights. In the development tree
these checks were bit-exact: a full region (32 blocks, 32 positions) against the engine emulator, the vocabulary
head (0 of 1.99 million logits different), the embedding table (0 of 81,920 words), and the KV pool. The whole
system is then checked against the official model's CPU reference, token by token
([numerics and quality](numerics-and-quality.md)).

## 11. The MTP region and its lanes

The checkpoint's MTP layer is one more transformer layer (full attention and an MLP) that predicts one token
further ahead from two inputs: the embedding of the token just issued (e) and the main model's normalized hidden
state at the position before it (g). Its output (y) goes through the shared vocabulary head with its own final norm
(`mtp.norm`), and the argmax is the draft. On the wafer it is a region of its own (`gen/mtp.py --NR 208 --loop
--wafer --kv-window`, `csl/mtp/`), 331 x 40 PEs at (188, 565) in the middle strip:

* a head row of 320 heads (x 189-508, 16 hidden values each) with the norm root at (509, 565), a row-end column
  (x 509) and the cells between them, which hold the layer's FP8 weights, as in a region;
* its KV pages (x 510-518): 4 KV groups of 8 pages with 208 positions each, so the layer attends to a window of the
  last 1,664 positions. The output does not depend on it (every draft is verified); the share of accepted drafts
  does.

Four lanes connect it (`gen/handoff.py`, `csl/lib/handoff.csl`, placed by `gen/wafer.py --mtp`):

| Lane | From -> to | Route |
|---|---|---|
| e | region 0's heads, after they decode the embedding row -> the MTP row ends | a chain along region 0's head row, then a lane that changes color once at a relay PE (348, 564) and enters the MTP region at its top |
| g | the vocabulary head's columns, after every vocabulary pass -> the MTP row ends | a chain along the vocabulary head row, then down x 697 and west along y 604 into the MTP region's bottom |
| y | the MTP heads -> the vocabulary head's second input | a chain along the MTP head row, then north to y 563, east to x 754 and into the head row's east end, peeled over its columns |
| tag | the corner -> the MTP norm root | one word per issued token (the token, the index of its g, a KV-only flag), on its own color |

**Two sources at the head.** With drafts in flight, region 3's outputs and the MTP's outputs reach the vocabulary
head's columns in an order set by timing. Each column head keeps one buffer per source. Only the head next to the
corner decides: it reports every arrival to the corner, and for every pass the corner multicasts a one-word
selection before the norm factor, so all heads process the same source in the same pass, with that source's gain.
No queue is ever rebound.

**The draft chain.** The corner knows each vocabulary pass's source because it selected it. An MTP output that
belongs to the current pass becomes the next draft and is issued at once, so it enters region 0 and starts the next
MTP step; the outputs of a pass that ended early are dropped by their pass id. During a prompt the MTP region only
fills its KV (its outputs are not needed).
