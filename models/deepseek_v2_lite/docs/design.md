# DeepSeek-V2-Lite on one WSE-3: design

Interfaces, budgets and numerics of the program in `program.json`. Numbers are marked **measured** (with the probe or run), **model** (`plan/cost_model.py`) or **estimate**.
Paths without a directory are in `models/deepseek_v2_lite/`. "GPT-OSS" means `models/gptoss20b`, whose skeleton this engine uses: the same roles of PEs, the same ring of
four regions, the same token loop.

## 1. Rules (each one answers a problem that really happened; see [lessons](lessons.md) and the SDK's [lessons](../../../docs/lessons.md))

1. Every queue is bound once, at load. No run-time rebinding, no run-time route changes. One exception does not exist.
2. An expert is an index into a cell's memory. Routes, lengths and order do not depend on the selection.
3. Layer, row, page and expert identity are run-time data. A compile parameter may depend only on a PE's role (ELF count = load time).
4. One program per role, one version of it.
5. No vector operation whose destination overlaps its own source except elementwise in place; no zero-stride destination (it accumulates in the simulator, not on CS-3).
   Maxima and sums over a vector are halving folds.
6. One task per asynchronous operation (a pending activation is a flag, not a count), and an explicit `ut_id` for each.
7. Counters that live across tokens are reset per token or compared by wrap-safe difference. Positions are u32 (163,840 does not fit 17 bits).
8. 16-bit values are sent as 32-bit words; every f32 operand is 32-bit aligned (`align(4)` or more).
9. An unexplained simulator FATAL blocks the hardware run. Bytes come from a link, cycles from a run, context from the floorplan.
10. Constants are computed and have one source. None is typed from memory.

## 2. Placement

The wafer has 755 x 1170 application PEs. Four regions, 2 x 2 as in GPT-OSS, hold 7, 7, 7 and 6 layers; each has its KV pool at the wafer's outer edge.

```
 one region: 353 x 411                          stream column x = XC = 176: hidden vector, 5 values per PE, 410 PEs
                                                 mid row y = YC = 205: 4 channels per expert and PE, 352 PEs
 rows 0 .. 410    cells 352 x 410                (XC, YC): router PE
 row 411          band row (353 PEs)
 rows 412 .. 583  KV pool: 377 columns x 172 rows = 4 page rows of 43; the pool is 24 columns wider than the region (12 on each side)
```

Why (model, plan/cost_model.py): the cells' memory decides. 15.7 G weights at 8 bits are about 30 KB in 577 k cells (352 x 410 x 4); 4 channels per column give 352 columns and
leave two regions side by side; 5 hidden values per row give 410 rows and leave 172 rows for the pool. Alternatives: 3 regions of 704 x 256 or 2 of 704 x 410 are faster above 32K
tokens and slower below, with half the prompt speed.

| Region | Blocks | Layers |
|---|---|---|
| 0 | `e` + 7 x `am` | 0 (dense MLP) .. 6 |
| 1 | 7 x `am` | 7 .. 13 |
| 2 | 7 x `am` | 14 .. 20 |
| 3 | 6 x `am` + `h` | 21 .. 26 |

Block letters: `a` attention, `m` mixture of experts (or the dense MLP of layer 0), `e` embedding, `h` vocabulary head. At most 16 blocks.

## 3. Numerics

| Value | Where | Format |
|---|---|---|
| expert matrices (gate, up, down) | cell | int8 codes; one f32 scale per expert and channel at the mid PEs (below) |
| attention matrices, fused (section 5) | cell | f16 2^k |
| router matrix, embedding, lm_head | stream PE, cells | f16 2^k |
| hidden vector | stream PE | f32 |
| input of a matrix product | fabric | x = f16(h * scale), not multiplied by the norm factor (largest value over five texts and all layers: 1,720; f16 ends at 65,504) |
| norm factor r | router PE -> mid, band PEs | f32, multiplies the sums ("folded norm"), |
| partial sums | fabric | f32 |
| queries, latents, rotary keys | pool | f16 |
| scores, values inside a cache PE | pool | f16 sums over a PE's 14 dims / a chunk of up to 16 slots, f32 from there on (E1: as good as f32 sums, below) |
| softmax weights | pool | f16; the normaliser is the sum of the rounded weights, so they add up to 1 exactly |
| activation * expert weight | fabric | f16 |

Yardstick and gate as for GPT-OSS: the exact model ("golden": the published formulas, f32 everywhere, the checkpoint's weights). The wafer's chain with its 8-bit weights is compared with golden;
the official BF16 chain's own distance is reported next to it (experiments/E1-numerics).

**E1** (5 texts, 1,738 generated positions, teacher forcing, against golden): share of positions with another first choice / mean KL:

| Chain | first choice differs | KL |
|---|---:|---:|
| official BF16 arithmetic, the checkpoint's weights | 1.21 % | 2.2e-3 |
| f32 arithmetic, int8 per channel | 1.50 % | 3.9e-3 |
| the wafer's arithmetic, int8 per channel | 1.55 % | 3.8e-3 |
| the same with f32 sums in the scan | 1.15 % | 3.8e-3 |
| f32 arithmetic, int8 with a power-of-two scale per cell and channel | 1.04 % | 1.7e-3 |
| f32 arithmetic, FP8 E4M3 with a scale per 128 x 128 (first text only) | 2.75 % | 1.4e-2 |

The wafer's arithmetic adds nothing to the distance that the 8-bit weights make. A scale per cell would halve that distance for about 10 % more weight memory and 200 cycles per block; weighing the
hidden dims by their activations did not help (4.4e-3).

**int8 per channel.** gate and up rows, down columns: code = round(w / s), s = largest magnitude of the channel / 127, over all 2,048 hidden dims. Measured on five layers: 41 dB signal to
error against 31.5 dB for FP8 E4M3 with a scale per 128 x 128 (the Qwen engine's format) and 44 dB for a power-of-two scale per cell. The scale belongs to the mid PE's side of both matrices, so it is
applied once: to the finished gate / up sums, and to the activation before the down products. Cells hold no scales and do no scaling.

## 4. Index maps

* stream PE i (0 .. 409): hidden 5 i .. 5 i + 4 (2,048 padded to 2,050 with zeros). Row i leaves out the mid row: y = i for i < 205, i + 1 else.
* mid PE j (0 .. 351): channels 4 j .. 4 j + 3 of every slice. x = j for j < 176, j + 1 else.
* A *slice* is an expert-sized (1,408 channels) piece of an MLP. A MoE layer has 66 slices: 0, 1 the shared experts' two halves, 2 + e the routed expert e. The dense MLP of layer 0 is padded from 10,944 to
  11,264 channels = 8 slices. Every MLP block works on 8 slices: 0 and 1 always, then the 6 of the router's choice in rank order. Layer 0 has router weights 0 and a constant bias, so
  its "choice" is ids 0 .. 5 (the lower id wins a tie) with weight 1/64 each; its routed slices' down scales are multiplied by 64. No program knows about the difference except for the layer's size in memory.

**Cell memory** (host symbol `w`, u16 words), layer after layer, MLP layers first, then attention layers, then `e` / `h` tables:

* MLP layer: `nsl` slices (66; 8 for the dense layer) of A words, then `nsl` slices of B words.
  * A slice, 20 words: word 4 c + q (c = input 0 .. 4, q = channel 0 .. 3): high byte = code of gate[q][c], low byte = code of up[q][c].
  * B slice, 10 words: word 5 p + o (p = 0, 1; o = hidden output 0 .. 4): high byte = code of down[o][channel 2 p], low byte = down[o][channel 2 p + 1].
* attention layer, 320 words f16: A tile [input 5][output 32], then B tile [input 32][output 5].
* `e`: [VC tokens][5] f16 2^k; `h`: [input 5][VC tokens] f16 2^k. Column j holds tokens j VC ..; VC = 291 (102,400 / 352), production may use 466 (Kimi's 163,840).

Bytes per cell: 3,960 per MoE layer, 640 per attention layer, 480 for the dense MLP, 10 VC for a table: at most 32.2 KB + table (region 1, 2: 32,200; region 0: 28,720 + 2,910; region 3: 27,600 + 2,910).

**Decoding.** A code in the high byte of an i16 is the value * 256: high bytes `and 0xFF00`, low bytes `shl 8`, then i16 -> f16 (exact: 7 bits). The factor 2^8 goes into the constants.

## 5. The blocks

### MLP block
```
stream PE   x = f16(h s);  partial = [sum h^2, R x] (1 + 64 f32);  send x (3 words: 5 f16, one 0) along the row
cell        slices 0, 1: decode, products -> rows 0 .. 15 of the 64 sums, while the router works
router PE   column reduce of the partials -> r = rsqrt(ss / 2048 + eps); z = (R x) r k + bias; top-6 ids; p = softmax over all 64, the 6 chosen ones, not renormalised
            -> ids (2 words) to the stream column as soon as they are known: they are chosen on the raw products R x (r and the scale are positive), before r exists;
               then one record [r, ids (2 words), p (6 f32)] to the mid row
stream PE   passes the ids on along its row
cell        the 6 selected slices: decode, products -> rows 16 .. 63;  column reduce of 64 f32
mid PE      g = sums r s_gate;  u = sums r s_up s_down 2^k;  a = silu(g) u p;  16 words (32 f16) down and up the column
cell        (B tiles decoded while the column reduce runs) 32 products of 5 rows; row reduce (5 f32)
stream PE   h += sums cb
```
* Order of the 64 sums (acc_a, f32): [e][n][q]: e = slice in the order above (0, 1 shared, 2 .. 7 by rank), n = 0 gate, 1 up, q = channel.
* Order of the 32 activations (B packet, f16): [n][p][e]: channel 2 p + n. The B tile [n][p][e][o] then comes out of the decode contiguously: n = 0 from the high bytes, n = 1 from the low bytes.
* ids words: byte 0 .. 3 of word 0 = ids of rank 0 .. 3, bytes 0, 1 of word 1 = rank 4, 5, bit 16 of word 1 = leave out the head (as in GPT-OSS's skip bit).
* silu(g) = g sigma(g): sigma from a 1,024-bin interpolated table over [-16, 16) (fixed point with saturation), times g itself, so large |g| need no special case.

### Attention block: MLA with the projections folded into the cells
Published formulas, per head h (scale = 192^-1/2 m^2 = 0.1147, m = 0.1 * 0.707 ln 40 + 1):

    q = W_q x (128 + 64);  [c', k'] = W_a x (512 + 64);  c = gamma * rmsnorm(c');  k_h = W_kb,h c;  v_h = W_vb,h c
    score_h(u) = scale (q_h,nope . k_h(u) + rot(q_h,pe) . rot(k'(u)));  o = W_o [sum_u softmax(score_h)(u) v_h(u)]_h

The wafer stores, per position, the latent n = rmsnorm(c') (512, f16) and the rotated shared key rot(k') (64, f16): 1,152 bytes per layer. All matrices that stand between the hidden vector and these
two are folded into the cells' A and B tiles (exact up to f16 rounding of the products):

    A (outputs of the column sums):  q~_h = diag(gamma) W_kb,h^T W_q,h,nope   16 x 512        score_h(u) = q~_h . n(u) + q_pe,h . k'(u)
                                     q_pe                                     16 x 64
                                     c' 512, k' 64
    B (from weighted latents):       M_h = W_o,h W_vb,h diag(gamma)           16 x 512        o = sum_h M_h (sum_u p_h(u) n(u))

That is 9,792 A outputs and 8,192 B inputs per layer: 32 of each per column. It costs about 1.2 GB more than the factored form and saves two matrix phases (about 1.8 k cycles per block, estimate).

**Groups of 8 columns.** Mid PEs j = 8 g + u, g = 0 .. 43 (22 groups on each side of XC), and the band PEs below them:

| g | what | u = 0 .. 6 | u = 7 |
|---|---|---|---|
| 0 .. 36 | latent slice g: dims 14 g .. 14 g + 13 (513 .. 517 do not exist: zeros) | q~ of dims 14 g + 2 u, + 1: [dim 2][head 16] = 32 sums | c' of the 14 dims (18 unused sums) |
| 37 .. 41 | rotary slice s = g - 37: pairs 7 s .. 7 s + 6 (pair i = dims 2 i, 2 i + 1; pairs 32 .. 34 do not exist) | q_pe of pair 7 s + u: [first, second][head 16] | k': [first of the 7 pairs, second of the 7 pairs] |
| 42 | control: passes the word `back` to the softmax row | | |
| 43 | spare | | |

B packet of mid PE (g, u), g < 37, u < 7: the 32 values sum_u p_h n[dim] / l_h in the order [dim 2][head 16]; all other mid PEs send zeros (their B tiles are zero).

The scale and log2 e are folded into the A constants, so a score comes out of the pool PEs as y = log2 of the weight.

Link mid -> band (34 words): [r, 32 sums, back]. Link band -> mid (16 words): 32 f16, the B packet.

## 6. The pool

**Page** = 43 PEs in a column: cache PE rows ρ = 0 .. 20, softmax PE ρ = 21, cache PE rows ρ = 22 .. 42. A cache PE holds one slice (14 dims) of the page's positions, all attention layers of the region. 377 pages side by side are a
*page row*, 4 page rows make the pool: 1,508 pages; 163,840 positions need up to 109 slots per page (28 bytes per slot and layer: 21.4 KB for 7 layers).

Row of slice g: latent and rotary slices 0 .. 41 -> ρ = g for g < 21, g + 1 for g >= 21; ρ = 21 is the softmax row (group 42's data).

| Step | Where | What |
|---|---|---|
| 1 | band row | r, rotation, f16; gather chain of the group: u = 7 -> 6 .. -> 0; u = 0 sends its own words first, so the packet is [q(u = 0) .. q(u = 6), c', sum of the squares of c', back]: 112 + 7 + 2 = 121 words |
| 2 | color V | trunk: from band PE (g, 0) straight south, tapped at the group's row in every page row (routers only) |
| 3 | color H | the PE at the tap sends the packet on along its row (to both sides and to itself) |
| 4 | owner page | stores c' (raw), k' in the newest slot |
| 5 | cache PE | S[j][h] = sum over its 14 dims of n[j][i] q[i][h]; page reduce to the softmax PE (two arms), chunk by chunk |
| 6 | softmax PE | y; k[h] = rne(max over the chunk's slots); p'[j][h] = f16(2^(y - k)); l[h] += 2^k sum p'; weights [k, r_c, p'] to the page's cache PEs |
| 7 | cache PE | a[i][h] += 2^k[h] sum over the chunk of n[j][i] p'[j][h] |
| 8 | row | row reduce of a (14 x 16 f32) and l (16 f32) to the group's root column |
| 9 | color T, up | chain over the active page rows to the band; router multicast to the group's 7 q PEs; l to all latent q PEs |
| 10 | band PE | o = a / l, f16, 16 words to the mid PE |

**The newest position's latent.** Pages keep normalised latents, but the newest one arrives raw: its RMS needs all 512 dims, which first meet in the owner page. So for the newest slot the page reduce carries three things:
the rotary part of the score in the slot's own place, the latent part S_c as 16 further values, and the sum of squares as one more. The softmax PE forms r_c = rsqrt(mean + eps) and y = S_pe + r_c S_c,
multiplies that slot's weights by r_c and sends r_c behind them; the cache PEs use the raw latent as the value in this step and replace it by f16(raw r_c) when their sums have left. From the next step on the slot
is like all others. No reduce over the band row is needed.

**No common scale is exchanged between pages.** GPT-OSS scaled by its sink; here the raw scores serve: a page's sums carry 2^k', k' = k + bias, cut to 0 .. KTOP = 108; k = the page's largest score in log2. The bias is
data, one value per layer and head (`nkb` in the softmax PEs; `host/score_bias.py`, `data/score_bias.json`), and drops out when the band divides a by l, so it does not change a result as long as the head's largest score
over all pages stays between about 24 - bias and 108 - bias, a window of 84 powers of two per head. Above it a weight is wrong but finite, and the band counts the step (`stats[4]`); NaN would stay in the cache for ever.
The band PEs record the smallest and the largest l of every layer and head (`seen`), so the ranges of real texts are measured on the wafer at full speed. The largest score grows with the context: 54 at 8,000 tokens, 64 at
32,000, 66 at 64,000, beyond f32 with one common bias of 48 at 130,000 (wafer-hw-003: garbage there). Exponents by multiplication, which would allow k' < 0 without any table, cost 340 cycles more per chunk
(probes/p4-chunk: 452 for 224 values, the integer add 130).

**Who takes part** depends on t only (`csl/fill.csl`): positions fill *segments*, each a rectangle of page rows x columns times a number of slots, near the centre first
(`plan/fill_plan.py`: the order that keeps a step cheapest, from measured costs per slot, column and page row; 23 segments, 164,372 positions). Page rows beyond the last active one take
the packet and wait; pages without a filled slot contribute zeros at once.

**Colors on a pool PE**: V, H, page scores 2, weights 1, row reduce 4, trunk up 2 (and the return color in page row 0). **Input queues** of the busiest PEs: H, scores, weights, row reduce 2, plus V at a tap or the trunk at a root
column (tap and root are different columns of the group) = 6.

**Host and wafer.** `f_init` (start, new conversation, remember, go back) changes positions on PEs that also work for the data path. A blocking launch returns before every PE has run it, and the next token's data
does not wait for memcpy commands: after every `f_init` the host reads one word back from all band and pool PEs before it starts a pass (the rotary key's PEs need 10,000 cycles; a pool PE that takes a packet with the old position stalls its page). Found in the simulator, where the host is
faster than on CS-3 (tests/test_pool.py `init`).

### 6b. What a step costs

**On CS-3** (region1-hw-001: a full region of 352 x 410 cells with its pool, layers 7 to 13, real weights, the pool programs before the scan kernels were rewritten). Bit-exact against the
emulator at t = 0, 1, 2, 1000, 1001, 1002 (hidden state, router, sums, packets, stored latents and keys); at the later positions only the time was taken, on a cache of made-up values. No band PE counted a sum near
the end of the f32 range. Cycles:

| Position | attention block | MLP block | region (7 + 7 blocks) | whole token, estimated: 27 layers + 11,100 for hand-offs, router and head | tok/s |
|---:|---:|---:|---:|---:|---:|
| 0 | 9,543 | 6,209 | 110,334 | 436,400 | 1,716 |
| 1,000 | 11,263 | 6,210 | 122,495 | 482,900 | 1,551 |
| 8,000 | 14,679 | 6,210 | 146,665 | 575,100 | 1,302 |
| 32,000 | 19,704 | 6,211 | 181,906 | 710,800 | 1,054 |
| 64,000 | 24,144 | 6,213 | 212,989 | 830,700 | 902 |
| 131,000 | 34,673 | 6,210 | 286,664 | 1,114,900 | 672 |
| 163,000 | 39,522 | 6,214 | 320,607 | 1,245,900 | 601 |

The MLP block is faster than the plan (7,647), the attention block slower in the middle (19,704 instead of 15,500 at 32,000). The last two columns are estimates made before the whole wafer ran; it measured 1,768 to 1,800 tokens/s at short contexts and 728 at 130,000 tokens (section 9), with the rewritten kernels.

**In the simulator**, 37 columns wide, the kernels after the rewrite (band PE in to band PE out):

| | cycles |
|---|---:|
| step with 1 to 2 slots on the fullest page, band PE in to band PE out | 3,130 |
| with 6 slots | 3,890 |
| with 38 slots | 12,680: about 253 per further slot |
| of these per slot and cache PE: scores 99, values 99 (14 operations of 16 elements each; 4 elements per cycle plus 3 cycles per operation) | |

### 6c. Resources of the production program

`framework/tools/mini_link.py` on the program of `program.json` (`tools/build.sh --link`): 505 program classes linked, every descriptor stride computed (0 problems).

| Program | classes | low end, bytes | room left for the stack |
|---|---:|---:|---:|
| router (region 0, with prompt and log buffers) | 4 | 44,640 | 4,512 |
| cache PE (7 layers, 109 slots) | 112 | 42,560 | 6,592 |
| cell (7 MLP and 7 attention layers: up to 32,200 B of weights) | 192 | 40,640 | 8,512 |
| mid PE | 10 | 30,352 | 18,800 |
| softmax PE | 22 | 21,488 | 27,664 |
| lookup, band, stream, idle | 167 | 13,184 or less | 35,968 or more |

## 7. Regions in a ring, the token loop, guesses, going back

As GPT-OSS (its docs/design.md sections 6b - 6d): hand-offs of 5 f32 per stream PE, the same closed loop, the lookup column's guesses and the word `back`. Differences: sizes; the lookup column (80 PEs,
163,840 tokens) stands in the first margin column east of region 0's cells, because the pool takes the full width; the number of guesses under way is run-time data (0: plain decoding). Hand-offs 0 -> 1 and 2 -> 3: 377 hops,
1 -> 2 over the seam: up to 1,027, token 3 -> 0: 411. `gen/wafer.py` verifies every path, `tests/check_wafer.py` the layout's text against them (523,695 routes).

## 8. Room for a related model

The programs leave room for Moonshot AI's Moonlight, a model of the same family; what would differ is data or a size, not a program: vocabulary 163,840 (VC 466), layer 0 of 11,264 channels, router bias vector, RoPE frequencies, eps and scales as data. The router's selection and weights are one function (`choose` in csl/router.csl).

## 9. The whole model on CS-3: speeds

walk-5d19299 (the program of wafer-hw-004: no time stamps, a softmax bias per layer and head from data/score_bias.json; built and compiled from the released repository), one request, greedy, clock 749 MHz. wafer-hw-005, the same program with the biases of its own calibration, measured the same plain speeds. A prompt token costs less than a generated one, because four tokens are under way in the ring.

| Prompt | tokens | plain, tok/s | cycles per token | with guesses, tok/s | guesses right | reading, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| a_chat_lisbon | 25 | 1,773 | 422,805 | 1,980 | 105 of 646 | 6,424 |
| a_chinese_history | 25 | 1,800 | 416,132 | 1,897 | 17 of 139 | 6,426 |
| a_code_lru | 31 | 1,768 | 423,159 | 2,310 | 261 of 1,000 | 6,577 |
| a_json_tool | 36 | 1,798 | 416,250 | 2,435 | 66 of 194 | 6,666 |
| a_math_trains | 80 | 1,789 | 419,950 | 2,394 | 67 of 228 | 6,954 |
| b_08000 | 8,000 | 1,550 | 483,131 | 1,866 | 51 of 314 | 6,513 |
| b_16000 | 16,000 | 1,419 | 528,029 | 1,723 | 79 of 449 | 6,139 |
| b_32000 | 32,000 | 1,231 | 608,551 | 1,704 | 144 of 538 | 5,640 |
| b_64000 | 64,000 | 992 | 755,047 | 1,115 | 70 of 625 | 4,842 |
| c_130000 | 130,000 | 728 | 1,028,858 | 811 | 26 of 264 | 3,887 |

Plain and guessed tokens are the same for every prompt. Gate against the exact model with the original weights: evidence/gate.json (all ten prompts and the 22 answers of
service-hw-001): 5,721 tokens, 5,588 equal, 113 ties, 20 fails; at 130,000 tokens 152 / 145 / 6 / 1.
With the 8-bit weights in the exact model as well: 2,996 tokens up to 64,000, 2,974 equal, 22 ties, 0 fails (12 with the original weights), so the rounding of the weights makes all of them.

## 10. Where the scan can still get faster

Cost per further 1,508 positions at long context: about 218 cycles per slot and layer (from 64,000 to 130,000 tokens), 99 for the scores, 99 for the values, the rest clearing, widening, exponents and loops
(probe p4-chunk). Attention is 11,500 cycles of a 17,600-cycle layer at 8,700 tokens.

| Change | Gain | Decision |
|---|---|---|
| chunks of 32 slots, scores with the vector over the slots (p3-unroll: 77 instead of 99), latents stored dims-major within a chunk | about 40 cycles per slot: 11 % at 130,000 tokens, 7 % at 64,000, 4 % at 32,000 | not built: changes the cache and softmax PEs, the emulator, and about 3 KB of buffers |
| the maxima over the slots in f16 or i16 instead of f32 in the softmax PE | about 250 cycles per step: 1 to 2 % at every length | not built |
| two regions side by side use both pools (half the slots per page) | about 28 % at 130,000, 14 % at 64,000, 5 % at 32,000, minus about 1,100 cycles per layer of longer rows | **rejected**, see below |
| exponents by multiplication (k' below 0 without a table) | none in speed; 340 cycles more per chunk | replaced by biases per head |

Why no shared pool: the steps of two regions would reach the cache PEs in different orders (a guess in one region, the next token in the other), and a reduce tree needs the same order on all its PEs. Two independent sets of
queues, colors and buffers per PE do not fit; an arbiter that grants the order costs a round trip of about 1,000 cycles per layer; and sharing only in some modes is not possible, because the place of a position in the pool
must not depend on the mode.
