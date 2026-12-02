# Speculative decoding with the checkpoint's MTP layer (design note)

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have speculative decoding. rc3 builds it with 3 drafts per pass and the MTP region in the middle strip: see [architecture](architecture.md#11-the-mtp-region-and-its-lanes).

**Status.** Speculative decoding is not part of the rc2 release. Its code (the MTP region program, the versioned
GDN state, the head's verdict, the drafting loop on the host and the acceptance tools) is in the development tree,
not in this release; [future work](future-work.md#speculative-decoding-with-the-mtp-layer) summarizes where it
stands. One piece of the design **is** used by the release: the **position tag** (§4.2, §7.3, §7.4). The rc2
program carries it without drafts (`gen/mlp.py --pos-tag`), so that the attention PEs take every pass's position
from it and a new conversation is simply a pass at position 0
([architecture §8](architecture.md#8-the-position-tag-and-the-conversation-reset)). §7.3 and §7.4 describe that
mechanism and the published files that implement it.

## 1. The MTP layer

The checkpoint ships one multi-token-prediction layer (`mtp.safetensors`, 22 tensors; `mtp_num_hidden_layers = 1`,
no dedicated embeddings). Transformers ignores these weights; the reference for their use is vLLM's
`Qwen3_5MultiTokenPredictor`. A draft after position i:

```
e = pre_fc_norm_embedding(embed_tokens[x_{i+1}])   the main model's embedding table
g = pre_fc_norm_hidden(n_i)                         n_i = model.norm(h_i): the main model's final hidden, after its final norm
x = fc([e | g])                                     BF16 [5,120 x 10,240], e first, not quantized
y = decoder layer (full attention), RoPE position i the main attention layers' structure with its own KV cache;
                                                    FP8 W8A8 block-128 like the main layers
m = mtp.norm(y)                                     the MTP layer's own final norm, not model.norm
d = argmax(lm_head(m))                              the main model's lm_head, first index of the maximum
```

* The final norm is not shared: an on-wafer head needs a second norm gain (§4.6).
* **Chaining.** Depth j + 1 is fed (d_j, m_j) at position i + j: the MTP's own normed output is the next hidden
  ("self-fed"). vLLM feeds the main n_i again at depth 2; on the CPU that variant gave 0.68 against 0.87
  conditional acceptance at depth 2, so the engine self-feeds.
* **Checked against the official modules** (numpy in the reference's operation order, 48 positions of
  `sunny_morning`): the draft token is the same at all 48 positions; teacher-forced, the layer's output is
  bit-identical at 45 of 48 (the other three differ by 1-ulp roundings inside the attention core).

## 2. Acceptance (measured on the CPU)

The main model generated greedily in the engine emulator (`host/emu_device.py`, the engine's own numerics), and the
streamed loop of §4 was replayed on its tokens, with the drafts fed the engine's own final hidden states. E is the
number of tokens per verify pass (accepted drafts + 1) with k drafts per pass.

| Workload | Prompt + generated | Acceptance at depth 1 / 2 / 3 | E for k = 1 / 2 / 3 / 4 / 5 |
|---|---|---|---|
| sunny_morning | 28 + 39 | 0.82 / 0.50 / 0.50 | 1.81 / 2.29 / 2.57 / 2.69 / 2.69 |
| chat_lisbon (two-turn chat) | 90 + 29 | 0.83 / 0.45 / 0.33 | 1.81 / 2.25 / 2.55 / 2.64 / 2.40 |
| code_palindrome | 40 + 58 | 0.98 / 0.98 / 0.96 | 2.00 / 2.90 / 3.87 / 4.50 / 5.40 |
| list_planets | 36 + 160 (cap) | 0.91 / 0.82 / 0.81 | 1.92 / 2.67 / 3.08 / 3.20 / 3.37 |
| reasoning_change | 68 + 186 (cap) | 0.93 / 0.88 / 0.84 | 1.92 / 2.67 / 3.35 / 3.76 / 4.04 |
| **pooled, all five** (472 tokens) | | **0.92 / 0.82 / 0.82** | **1.91 / 2.63 / 3.17** / 3.43 / 3.63 |
| pooled, chat (the first two) | | 0.83 / 0.48 / 0.43 | **1.81 / 2.28 / 2.56** / 2.67 / 2.57 |

* Depth j's acceptance is conditional on depths 1 .. j − 1 being accepted.
* The MTP's own KV cache holds the chain's own hidden states (the `draft` policy). Rebuilding it from the main
  model's hidden states (`verified`) adds 0.08 tokens per pass pooled at k = 3 (3.25 against 3.17).
* The chats are short (68 tokens, 25 passes), so their E carries an error of roughly ±0.2.
* With the MTP layer in the engine's order and an FP8 KV cache (§6.4), pooled E at k = 3 is 3.128 instead of 3.171;
  with an f16 KV cache it is 3.171.

## 3. Speed (model)

All 32 blocks of a region run on the same heads, cells and row ends, so a region holds **one position at a time**,
for T_region ≈ 381k cycles (its blocks and its hand-off, with block costs measured before the release). The next
position enters region 0 only when the previous one has left. Drafts that are ready earlier wait, and a pass with
a accepted drafts costs T1 + a · T_region ("region pacing"). Modelled at 749 MHz and 4K context with the E of §2:

| Mode | Cycles per pass (pooled) | tok/s, pooled / chat |
|---|---:|---|
| one position per pass, no drafts | 1,545,578 | 485 |
| streamed verify, 3 drafts, region-paced | 2,372,286 | **1,001 / 896** |

* The draft's cost does not matter while it is below T_region.
* **k = 3 = regions − 1** is the natural depth: k = 1 / 2 / 3 / 4 / 5 give 756 / 909 / 1,001 / 1,020 / 1,003
  tok/s pooled. With k = 4 the fourth draft is still in region 0 when the first verdict arrives.
* The levers are T1 and E: tok/s ≈ E · f / (T1 · (1 + (E − 1) / 4)) for four equal regions. 1,800 tok/s with the
  measured E would need at most 6,522 cycles per block pooled, 5,814 on chat. Overlapping positions inside a
  region is analysed in [speed-path.md](speed-path.md) §3.
* The release's own pass, one position per pass, is 1,414,886 cycles at short context, 530 tok/s
  ([results](results.md#1-speed-against-context)).

## 4. Streamed verify on this engine

### 4.1 A pass

The MTP drafts a position's successors while the regions verify them, one position after another:

```
pass P starts: last verified position n, x_{n+1} known (the main argmax at n), its normed hidden n_n at the head

 MTP              : d_1 = MTP(x_{n+1}, n_n) @n   d_2 = MTP(d_1, m_1) @n+1   d_3 @n+2   [fill @n+3]
 region 0 entry   : x_{n+1} @n+1 | d_1 @n+2 | d_2 @n+3 | d_3 @n+4      (one position per region at a time)
 head verdicts    :       out(n+1) = x_{n+2} =? d_1   out(n+2) =? d_2   out(n+3) =? d_3   out(n+4) = bonus
 first mismatch at out(q) (or out(n+4)): emit x_{n+2} .. x_{q+1}; pass P+1 starts at q with x_{q+1}
```

* A pass yields a + 1 tokens for a accepted drafts. Positions after the first mismatch are **stale**: they are
  already in regions 1-3 and finish there, and the head drops their outputs.
* Every layer must therefore accept a position that is not the previous one + 1: the GDN state rolls back
  (§4.3) and the KV cache takes its slots from the position (§4.4). Both depend on the position tag (§4.2).
* The MTP is idle most of the pass. Prompt positions are certain: they stream through the regions without
  drafts (§4.8).

### 4.2 The position tag

Every position carries one 32-bit **tag** from the token loop to the head. As designed:
`[slot:4 | pass:8 | draft:1 | spare:2 | p:17]` (p < 131,072).

* **Created** by the head's corner when it issues a token into region 0: p = last verified position + 1 for the
  certain token, + j + 1 for draft j; pass = the current pass id; slot = the conversation.
* **Used by the layers:** only p. With rollback the next position is not t + 1, so the attention PEs' position
  counters give way to p, and the GDN PEs index their state versions and convolution rings with it. The PEs that
  need it: the attention band (RoPE angle, append slot), the cache and softmax PEs (append slot, mask, sweep
  length), the GDN q/k and v/z band PEs (convolution ring) and the GDN state PEs (version ring).
* **Used by the head:** the corner compares only positions of the current pass; a tag with an old pass id is
  stale and dropped. At most two pass ids are active at a time (the stale positions of pass P are ahead of every
  position of P + 1 on every FIFO), so 8 bits are plenty.

**As built.** The first design carried the tag with h and into the band PEs through the first A phase. The built
form routes it instead: one head per region sends it at the start of each pass, and the routers carry it to the
band PEs that need it (§7.3, §7.4). In the release (`gen/mlp.py --pos-tag`, no drafts) the tag is that head's
`ctl` word, advanced by one per pass: the word is the pass's position (the cache PEs read its bits 0..16), and the
host writes 0 there to start a new conversation.

### 4.3 GDN state versions and rollback

A state PE holds, per GDN layer, its columns of S (512 B per layer, 6,144 B for the region's 12 layers). Streamed
verify keeps a **ring of R = k + 1 versions** per layer:

* position p reads S from slot (p − 1) mod R, computes its output from it (from the old state, as without drafts)
  and writes the updated state to slot p mod R: out of place, with the same two roundings and another destination;
* p = 0 reads the zero state;
* **rollback is implicit**: after the last verified position q, the stale positions q+1 .. q+s (s ≤ k) wrote
  slots (q+1 .. q+s) mod R, which never hit q mod R while s ≤ R − 1. The next pass's position q + 1 reads slot
  q mod R = S_q and overwrites the stale slots in order. No copy, no message, no pass id.

The causal convolution (kernel 4) keeps the last 3 inputs per channel and layer at the q/k and v/z band PEs. It
becomes a ring of k + 3 inputs: position p reads p − 3 .. p − 1 and writes p, all mod (k + 3), so the stale inputs
q+1 .. q+k never overwrite q − 2 .. q. The gates and the gated norm have no state.

Memory: each extra version costs 6 KB per state PE, which allows k ≤ 4; the built rings are in §7.2. The emulator
models the ring: `host/emu_device.py` with `versions = R` keeps the GDN state after each of the last R positions.
On layers 0-3 with 14 verified positions and 8 stale ones, in the wafer's order, every verified position's h, the
final GDN states and the K/V slots equal the plain run's bit for bit.

### 4.4 KV rollback

Main attention and the MTP's own attention use the same rule: **slot = position**.

* Position p appends its K and V to slot p (on the page that holds p), then scores slots 0 .. p with the mask
  from p.
* Stale positions q+1 .. q+s wrote slots q+1 .. q+s. These slots are **dead, not invalidated**: no position ≤ q
  reads them, and the next pass's positions q+1, q+2, ... rewrite each slot before any read of it (on every FIFO,
  position p's append precedes its own scores).
* So nothing is cleared or copied. The requirements: the append precedes the scores on every cache PE; mask,
  page and sweep length come from p, never from a fill counter; a page allocated by a stale position stays
  allocated.

The same rule is why the release's conversation reset needs no clearing of the KV cache: slots past the new
conversation's fill are never read, and its positions overwrite them.

### 4.5 Where the MTP layer sits

It is built as its own small region program (§6), 331 x 40 PEs, for a rectangle in the middle strip of the
larger-context floorplan ([context-max.md](context-max.md) §11). The release program does not include it.

### 4.6 The head

The vocabulary head would take a second input (the MTP's y) beside region 3's h and treat one position at a time,
in arrival order, main positions first:

* a main position gets the gain 1 + model.norm; t = argmax. If the next position holds a draft d: t = d lets the
  pass go on, t ≠ d ends it; if all drafts were accepted, t is the bonus token and the pass ends. A pass end sends
  (t, n_p) to the MTP and t to the token loop;
* an MTP output for draft j gets the gain 1 + mtp.norm; d_j = argmax goes to the token loop and, with m_j, to
  the MTP for depth j + 1;
* stale main positions (old pass id) are dropped before the norm.

`host/vocab.py` has the host side of this (`Head.normed`, and a `norm_bits` override for mtp.norm).

### 4.7 How drafts reach region 0

The token loop serves certain tokens and drafts alike: the corner sends the token to the embedding table, whose row
goes to region 0's heads and to the MTP region's row ends (e). Region 0 holds one position at a time, so an
admitted position waits at its heads until the previous one has left; at most k drafts are admitted per pass.

### 4.8 Prefill

Prompt positions stream through the regions back to back, without drafts. The MTP still needs its KV for the
prompt's pairs (x_{i+1}, n_i): the design gives it a KV-only step (the norms, fc, input norm, k/v projections,
RoPE and append: about 15 % of a step), which is not built.

### 4.9 What the host does

Nothing per pass: it loads the weights once (including the MTP region's), starts a turn with the number of drafts
k (k = 0 turns drafting off) and reads the tokens.

### 4.10 Correctness: exactly the main model's greedy tokens

The emitted tokens are the main model's argmax at verified positions, computed exactly as without drafting: the
input at a verified position is the certain token or an accepted draft (the main argmax of the position before);
its GDN versions, convolution entries and KV slots were written by verified positions (§4.3, §4.4); the MTP never
feeds the main model; and every reduction order is fixed by the plan. So a run with k drafts emits the same ids and
the same logits as with k = 0, bit for bit, and the gate is unaffected. On the CPU the drafted loop gives the plain
loop's ids, with bit-identical outputs on 4 layers with several drafters, and on the full 64-layer model with the
engine-order MTP (§7.1).

## 5. State of the work items

| # | Item | State (development tree) |
|---|---|---|
| 1 | position tag (§4.2, §7.3) | built; bit-exact in the simulator and on the CS-3 with items 2 and 3; **used by the release without drafts** |
| 2 | GDN state versions and convolution rings (§4.3, §7.2) | built; bit-exact with rollbacks in the simulator and on the CS-3 |
| 3 | attention rollback (§4.4, §7.4) | built; bit-exact with rollbacks in the KV pool's simulator test and on the CS-3 (see §7.4 for one check not re-run) |
| 4 | region pipelining (region 0 starts the next position while regions 1-3 hold earlier ones) | not built |
| 5 | head: two norm gains, the verdict, the second input (§4.6, §7.5) | gains and verdict logic built and simulator-exact; the second input not built |
| 6 | token loop: draft admission (§4.7) | not built |
| 7 | MTP region program (§6) | built; bit-exact on the CS-3 as a standalone program; the KV-only prefill step not built |
| 8 | host reference: versioned emulator, streamed loop (§4.10, §7.1) | built; drafted = plain at 64 layers |
| 9, 10 | acceptance on longer workloads; k = 3 against k = 0 on the CS-3 | not done |

## 6. The MTP region program

A standalone region program for the MTP layer (`gen/mtp.py`, `csl/mtp/` and its numpy model `ref/mtp_engine.py`, in
the development tree, not in this release). It ran bit-exact on the CS-3 at production size with the checkpoint's
weights. The larger-context floorplan reserves its rectangle (`MTP_RECT` in `gen/floorplan.py`: heads at y 565,
KV pages at x 510 .. 518).

### 6.1 Geometry

A main-region-shaped program (head row, cell rows, row-end column) at about 1/13 of a region: 320 heads (16 hidden
values each, the main region's `csl/mlp/head.csl` with 3 blocks), 39 cell rows, the row-end column and one KV page
strip per KV group: 331 x 40 PEs (13,240).

* **Why this shape.** The weights decide it: 477 MB (fc BF16 105 MB, FP8 372 MB) over 12,480 cells, 38.2 KB each
  on average. With the memcpy runtime a cell has about 38.0 KB for weights, so it does not fit; **memcpy-free
  cells** ([context-max.md](context-max.md) §6) gain the room, and the fullest cell ends at 48,304 B (848 B of
  stack room).
* **Rows.** Row r of KV group g's 8 rows holds the group's q, k and v of dimension slice r (32 dimensions) and a
  gate slice; every row has whole MLP 128-groups and a range of fc inputs, placed so that every cell holds
  about the same bytes; rows 33-39 have no attention values.
* **KV pools.** `gen/kv_pool.py` unchanged (`csl/attn/cache_kv.csl`, `softmax_kv.csl`, FP8 or f16), 8 pages per
  group at 208 positions per page: the softmax PE's per-slot buffers cap a one-layer page at about 220. So the
  program holds 1,664 positions per group; beyond that the MTP layer would attend to a window of the last 1,664
  positions, which keeps the output exact (greedy verify) but whose effect on acceptance is not measured.

### 6.2 One step

Three blocks per draft: block 0, the fc, is a B phase (the row ends hold [e | g] after the two pre-fc norms, the
cells' column sums land x at the heads); block 1 is the attention layer (the main region's A and B phases, the
band work at the row ends, the paged pool); block 2 is the MLP.

### 6.3 The fc (BF16)

An exact BF16 GEMV in the cells, no weight split: the weights stay BF16, eight inputs at a time are widened to f32,
and products of two bf16 values are exact in f32, so the f32 sum in input order is exactly the GEMV of the BF16
values in that order. It costs about 70 cycles per fc input.

### 6.4 Engine order and acceptance

The program's numerics, operation by operation, differ from the reference numerics of §1 in summation orders and some
operation details (the band's Newton rsqrt, the device's cos / sin); the one large difference is the KV cache: with an
**f16** KV cache the layer's output is bit-identical to the reference at position 0 and at least 99.2 % equal at
positions 1-3; with **FP8** it differs by about 3 % (rel. L2) from position 0 on, because V enters the attention
output as E4M3. On the five workloads of §2 the first draft agrees with the reference's at 99.2 % (FP8) and 99.8 %
(f16) of the positions. FP8 costs 1.4 % of E in the draft policy (pooled k = 3: 3.128 against 3.171) and nothing in
the verified policy; f16 reproduces the reference's draft-policy E on every workload. Since the softmax PE caps a page
at about 208 positions in both formats, f16 costs no pages: **f16 is the recommended MTP KV format** (the program
builds either).

### 6.5 Verification

Every position is checked bit for bit against the program's numpy model: the heads' y and fc column sums, every row
end's normalized fc inputs, its block-1 sums and outputs, and its last SiLU group.

| Run | Shape | Weights, KV | Positions | Result |
|---|---|---|---|---|
| simulator | 19 x 10 | synthetic, FP8 | 0, 1 (KV carried) | bit-exact |
| CS-3 | 331 x 40 | checkpoint, f16 | 0 .. 5 of sunny_morning | bit-exact, every field |
| CS-3 | 331 x 40 | checkpoint, FP8 | 0 .. 5 of sunny_morning | bit-exact, every field |

An earlier FP8 run found the cells reading the block scales at a doubled offset; the fixed program is the one above.

### 6.6 Cycles per draft

On the CS-3: **161,794 cycles per draft with FP8 KV**, 160,165 with f16 (216 and 214 µs at 749 MHz), against the
~65k the budget had assumed. The largest stages (f16): the MLP's A phase 50,200 cycles, the fc 32,600, the MLP's
down projection 22,900, the attention A phase 17,000. The 478.8 MB of weights load in 10.1 s.

* Rows are balanced for memory, not time; a time-balanced assignment would cut about 25 % of blocks 0 and 2.
* The MTP cell has no room for a decoded tile, so a piece is decoded right before its multiply (about 2.3 cycles
  per FP8 weight, against about 1 in a main cell).
* Under region pacing (§3) a draft (160k + the head's ~21k) is below a region's pass, so it does not slow the
  streamed pass.

### 6.7 Integration needs

What the standalone program needs from the rest of the wafer program:

1. **Head program**: a pass option "start from x = 0" for block 0. Today the host writes x = 0 before each step.
2. **Inputs on the wafer**: e = embed[x_{t+1}] (from the token loop) and n_t or m_j (the head's normalized input) must
   reach the row ends' `x`, each row end its slice of [e | g]. In the standalone program the host writes them. A
   row-end-column multicast from the head side fits the scope of the row-end column's existing colors; the
   larger-context placement reserves the MTP's row-end column, x 509, for this route (`gen/floorplan.py`,
   [context-max.md](context-max.md) §11.3).
3. **Output**: y sits at the 320 heads, and the vocabulary head needs it, with mtp.norm as its second gain (§4.6):
   a hand-off like region 3 -> head lanes (`gen/handoff.py`). The larger-context placement reserves one color for
   it along rows 565 .. 584, x 519 .. 696.
4. **Position**: the row ends (RoPE) and pool PEs take the position from a host-written `ctl` word; in the loop it
   comes with the tag (§7.3, §7.4).
5. **KV pages**: a one-layer page holds about 220 positions, not the 544 a cache PE could hold, unless the softmax
   PE keeps chunk-sized buffers.
6. **Prefill**: the KV-only step (§4.8) is not built.
7. **Memcpy-free cells** need memcpy PEs east of them ([context-max.md](context-max.md) §6.1); in the planned
   rectangle the east neighbours are KV pages.

## 7. Integration into the engine

Items 1-3, 8 and part of 5 (§5) were built on a development branch, each simulator-exact at reduced size first and
then checked on the CS-3 at full size. The branch's region generator takes `--mtp-k K` (k drafts per pass); the
release's `gen/mlp.py` has only `--pos-tag`, the position tag without drafts (§7.3, §7.4). The comments of
`csl/mlp/head.csl` and `gen/ptag.py` still name the branch's option.

### 7.1 Host reference

The streamed-verify loop in the wafer's order runs on the emulator with versions (§4.3): it runs every pass's k + 1
positions before the verdicts, as the regions do, and rolls back on the first mismatch. Drafted against plain: on 4
layers with a cycling drafter (accepted lengths 0, 1, 2, 3, 0), the reference MTP and the engine-order MTP, the
same ids with bit-identical outputs and top-2 logits at every verified position; on the full 64-layer model with
the engine-order MTP, the same ids.

### 7.2 GDN state versions

* **State PE**: NV = k + 1 versions of its S columns, `S[layer][p mod NV]`. Position p's dot products read version
  (p − 1) mod NV in place (no copy); the update writes into version p mod NV; p = 0 zeroes its read version, so a
  new conversation starts from the zero state.
* **q/k and v/z band PEs**: the bf16 convolution input of every layer in a ring of NC = k + 3 rows, slot p mod NC;
  the window of the next position is loaded from the ring at the end of a pass (a rollback reloads it when the
  tag arrives).
* **Ring slots**: p mod N without a division; the slot follows the position (+1, or back by less than N after a
  rollback).

Bit-exact in the simulator (k = 3, passes with rollbacks and from position 0; k = 0 as a regression) and on the
CS-3 at full size (every pass's h, the verified passes equal to the plain run, the whole S versions and
convolution rings). At k = 3 the tightest program is the v/z band PE, with 640 B of stack room.

### 7.3 Position tag (routed)

The tag reaches the band PEs by routing (`gen/ptag.py`); cells and row ends carry nothing.

* **Source**: the head west of the region's corner PE (XR, YH), where the head row meets the row-end column (in the
  middle of the region with centre roots): x = XR − 1 on the head row (`csl/mlp/head.csl`, `ptag.send`). It sends one
  word at the start of each pass: its `ctl` word, which it then advances by one. The host writes `ctl` to start
  anywhere else: position 0 for a new conversation, a rollback in tests.
* **Route**: color A from that head through the corner (XR, YH) to the band-area PE (XB, YH), XB = XR + 1. That PE
  is the **relay** (`csl/gdn/tag_relay.csl`): it receives the word and sends it on, because no single color is
  free on both the head row and the whole band column. With drafts it re-sends the tag on color A2 north and
  south along the GDN band column to the v/z and q/k PEs (their state versions and convolution rings), and on
  color B to the attention area (§7.4); the route ends at the last receiver each way, so no wavelet leaves the
  region.
* **The release** (`--pos-tag`, no drafts): the GDN band keeps its state in place, so there is no band-column
  branch; the relay sends on B only, to the attention band roots. Apart from the relay it behaves as an idle
  band-area PE (it answers memcpy and unblocks every launch).
* **Colors**: A and B are held in the region's color registry before the GDN band area, the attention area and
  everything built on top of the region (hand-offs, KV pools) are planned, so those route around them; A2 is
  picked per PE after the GDN band area exists. `gen/ptag.py` prefers 12 for A, 9 for A2 and 13 for B, never uses
  a color the region holds for the wafer, and checks all three against every route of the finished plan.
* **GDN band PEs** (with drafts): a pass starts with a one-word receive of the tag, whose arrival arms the pass's
  first step; the v/z PE puts it in front of the token packet for the state PEs.
* **Cost**: the sending head needs about 30 B more; cells and row ends are unchanged.

A first form carried the tag in one more lane of block 0's A phase (heads -> cells -> row ends). It was bit-exact in
the simulator and on the CS-3, but it cost every cell 112 B, which the production cell does not have, so the routed
form replaced it. The routed tag is bit-exact in the simulator with k = 3 (17 passes with 7 stale ones; and passes
from position 0) and on the CS-3 together with items 2 and 3.

### 7.4 The tag in the attention area

With the tag, every attention step takes its position from it: the append slot, the mask, the sweep length and the
RoPE angle (§4.4). Without the tag the attention area keeps its counters, and its programs are the ones without
streamed verify, byte for byte.

* **Transport** (`gen/ptag.py`, `route_attn`): the relay sends the tag on color B east along the head row to the
  attention band column XA; routers carry it north and south to every KV group's band tree root
  (`gen/region_attn.py`, `AttnArea.tag_roots`), ending at the last root each way.
* **Band** (`csl/attn/region_band.csl`, `tg`): a root arms its first step of a pass only after the tag, and adds p
  into one more slot of the band tree (the last one; every other PE adds 0). Every band PE then reads p from the
  tree's totals. A RoPE row whose cos / sin were prepared for another position recomputes them. Each v row ends
  its packet with p, one word after the forward: `[v | k | q5 .. q0 | p]` (`gen/kv_pool.py`, `with_tag`). The
  counters still advance as before and predict the next pass's position.
* **Cache PEs** (`csl/attn/cache_kv.csl`, `TAG`): p comes from the packet (a u32 word, bits 0..16). When it is not
  the counters' position (a rollback, or a new conversation), the page's fill is re-derived from p
  (`csl/attn/kv_fill.csl`, `set`): every PE of a page computes the same fill, owner and slot whatever positions
  came before. Then, before any score, every cache PE sends its page's header on the row's reduction:
  s + 1024 · active + 2048 · child_active, where s is the page's filled slots; the sum over the 8 slice PEs is
  exact. Every PE takes part in every step: a sub-pool the position has not reached forwards the packet and ends
  its step on the header, and a parent takes a child sub-pool's total only when the child is reached at p.
* **Softmax PEs** (`csl/attn/softmax_kv.csl`, `TAG`): s and the flags come from the header, so they keep no fill
  of their own; a step their sub-pool does not take part in ends on the header.
* **Capacity**: unchanged; the release keeps 136 positions per cache PE, 18,496 per KV group.

**What the release gets from it.** The attention PEs derive the position, the RoPE angle and the KV fill from the
tag, so a new conversation is a pass at position 0 after the host writes 0 into the source head's `ctl` (one word
per region); the GDN state is reset by uploads
([architecture §8](architecture.md#8-the-position-tag-and-the-conversation-reset)). It costs nothing at short
context and 0.27 % at 16-18K positions ([results §1](results.md#1-speed-against-context)).

**Verification with drafts.** In the KV pool's simulator test (8 near and 16 far pages behind a corridor), schedules
with rollbacks across the far tier's first position and across the spread were bit-exact, and the verified steps equal
the plain run's. On the CS-3, a full-size region with far KV pages and k = 3 ran 17 passes with 7 stale ones around
the far tier's first position: every pass's h, the verified passes, the GDN versions and every attention band record
were bit-exact. That run's check of the appended K and V read the wrong page after the first rollback (a test bug,
fixed but not re-run); h is exact on every pass, which needs the cache right. A rollback pass's first attention layer
cost about 2,540 cycles more (the re-derived fill and the RoPE recompute).

### 7.5 The head: two gains and the verdict

The vocabulary head with two norm gains (model.norm and mtp.norm, selected per pass) is bit-exact in the simulator,
and the second gain is told apart (it changes 534 of 540 logits on its passes). The corner's verdict logic (issue,
emit, end of pass, stop on EOS or budget; stale outputs dropped) exists as a numpy reference and as a CSL program on
one PE, which agree action for action on three arrival orders of a 64-layer streamed run. The head's second input
and the verdict inside the corner program are not built.
