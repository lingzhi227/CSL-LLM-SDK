# Token embedding on the wafer

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have the table in holders (sections 8-10). rc3 builds the memcpy-free cell holders of section 10: see [architecture](architecture.md#5-the-embedding-table).

The token embedding runs on the wafer. Its input is a token id (u32) at one PE; its output is the token's
embedding row, 5,120 bf16 values, at region 0's 320 heads, 8 words each, in the format a hand-off delivers
(`csl/lib/handoff.csl`). Every row is bit-exact. [Architecture §5](architecture.md#5-the-embedding-table) gives
the summary; this note gives the design and the measurements.

The note covers two designs:

* **§1–§7: the strip table, which the release (rc2) uses.** Whole PEs hold the rows, packed without loss, and
  each PE decodes the rows it holds.
  * One rectangle of **523 × 79 PEs** (41,317; 41,280 hold rows) in the south strip, x = 0 .. 522. Every
    geometry number is a parameter (§6).
  * Packing: sign/mantissa bytes plus a prefix code of the exponents in 2-bit digits, **11.0 bits per value**
    with the index. That is fewer whole PEs than a 12-bit format (−3.2k PEs) and BF16 (−17k).
  * CS-3 (run `embed-prod-hw-001`, the checkpoint's table): **0 of 81,920 words differ** over 32 lookups;
    **3,155 cycles** median from the token to the last value (2,772 .. 5,282), 65 % of it the decode; the
    1.77 GB table uploads in **8.2 s**. The cycles, with their breakdown (id broadcast, owner lookup, unpack,
    delivery), are in §4; the upload in §5.
* **§8–§10: embedding holders, not part of the rc2 release.** The table in fixed 12-bit records in spare
  words of PEs that run other programs, plus whole PEs where those run out; region 0's heads decode. This
  frees PEs for KV pages on the larger-context floorplans ([future work](future-work.md)). It was built and run
  bit-exact on the CS-3 on its own; its code is not published (§8).
  * §9, floorplan v3: 99,988 holders, of them 27,699 whole PEs (1.19 GB) and 72,289 PEs of other programs
    (0.73 GB). 0 of 81,920 words differ over 32 lookups; token → last of region 0's 320 heads: 6,548 cycles
    median.
  * §10, placement `v3p-final-b16`, with the memcpy-free region cells as holders: 582,434 holders; 0 of 81,920
    words differ; 5,512 cycles median.

| File | Contents |
|---|---|
| `gen/embed.py` | geometry (`strip_geometry`, `small_geometry`), the delivery trees, the T-flow color plan, routes, layout emission (test program or table body), `spec.json` (trees, interface), the latency model; the exponent code `EXP_LEVELS` |
| `csl/embed/table.csl` (development tree; rc3 keeps the table in the cells) | table PE: token → owner (decode, send), forwarder (one CE stage) or nothing |
| `host/embed_pack.py` | the packing (`pe_words`), the fill (`TableLayout`: token ranges, child tables), the reference decoder (`decode_row`), the upload blocks (`table_blocks`) |

The release generates the table's body with `python3 gen/embed.py --prod --body --out debug/emb/prod-rc`
([developer guide §3](developer-guide.md#3-generating-the-program)), and `gen/wafer.py` places it. The
standalone test program that `gen/embed.py` also writes (the table plus a test row with stand-ins for region
0's heads and for the token source) and its simulator / CS-3 test are a component test of the development tree
(not in this release); so are the survey tool of §2.3 and the size probe of §8. A reduced table runs in this
release's closed-loop simulator test ([developer guide §7](developer-guide.md#7-tests-without-hardware)).

## 1. What the program does

* The embedding `model.language_model.embed_tokens.weight` is BF16 [248,320 × 5,120], 2.54 GB.
* **Slices.** Slice s = channels 16s .. 16s + 15, the 16 values region 0's head s holds. Each slice has its own
  PEs; a PE holds the packed rows of one slice for a range of token ids.
* **Per token** (one pass, `framework/csl/lib/runctl.csl`): the token reaches every table PE on one multicast tree. In
  every slice exactly one PE owns it: that PE decodes its 16 values and sends 8 words (bf16 pairs, value 2w in
  the low half of word w, as `csl/lib/handoff.csl` packs h) to its parent. The PEs on the path from the owner
  to the slice's lane top each forward the 8 words once (one async fabin → fabout, armed when the token
  arrives, so it costs a CE pass of ~5 cycles on CS-3, not a task). The lane top sends them north to the
  receiver, region 0's head s.
* The other PEs do nothing for that token.

## 2. Placement and PE count

### 2.1 Options

Capacity of a table PE: 48 KB minus the memcpy runtime, the program and the stack. Measured links: the table
program ends at 48,704 B with 10,700 tab words (41.8 KB of packed rows and headers), leaving 448 B of stack.
`f_init` and the run-control credit (counter wrap) took that to 336 B on the strip (320 B in the rc1 wafer
program, 16 B fuller there). The program now keeps its own bytes few (noinline helpers, the token
received into the send buffer, the owner known from its record, a 32-bit pass counter): `framework/tools/mini_link.py`
gives **544 B** on the production strip, and 528 B in the closed-loop wafer of `tools/check_main.py` and in the
rc1 wafer program. The simulator lookup test (8 slices, 300 real rows, 32 lookups) is bit-exact with this
version; a lookup takes 16 cycles more (median 2,042 vs 2,026: the calls of the time stamps).

| Option | Bits per value | Table | PEs per slice | PEs | Context it costs (~36 KB per token) |
|---|---:|---:|---:|---:|---:|
| BF16, no decode | 16 | 2.54 GB | 182 | 58,240 | ~68k tokens |
| 12-bit (sign + 4-bit exponent offset + mantissa, escapes) | 12.0 | 1.91 GB | 139 | 44,480 | ~52k |
| **built: exponent prefix code, fixed first digit** | **11.0** (index included) | **1.75 GB** (1.77 GB of tab words) | **129** | **41,280** | **~48k** |
| floor: exponent entropy (2.58 bits) + 8, no index | 10.6 | 1.68 GB | ~123 | ~39.4k | |
| spare words of region programs (§2.3), not built | | ≤ 0.37 GB | | 0 whole PEs, holds ≤ 21 % | saves ≤ ~8.6k table PEs |
| the GDN area's idle PEs (§2.3), not built | | ≤ 0.44 GB | | 10.3k inside the regions | saves ~10.3k strip PEs |

The BF16 and 12-bit rows are computed with their own program sizes (BF16: no decoder, 43.9 KB of rows per PE;
12-bit: 43 KB), not built. Each 1 KB of code is 2.4 % of a table PE: the decoder is written for size (§4), and
1 PE per slice is 320 PEs.

### 2.2 The rectangle in the south strip

```
y = 1091 .. 1169 (79 rows), x = 0 .. 522:
  head columns  x = j (j < 160), j + 28 (j >= 160): slice j's 79 head-column PEs; its lane goes north
                in the same column to region 0's head j (§6)
  extras        x = 160 .. 187 (under the region's non-cell columns, 45 slices) and x = 348 .. 522
                (175 columns from the gap column east, 275 slices): 50 PEs per slice
  entry         (348, 1091): the token comes from the north, down the gap column x = 348
```

| Area | PEs | Use |
|---|---:|---|
| south strip, 697 × 79 | 55,063 | |
| embedding table, 523 × 79 | 41,317 | 41,280 rows + 37 spare |
| left in the strip: x = 523 .. 696, 174 × 79 | **13,746**, contiguous | room for the MTP layer (with the east strip's 174 spare PEs beside it: 13,920; [memory-budget.md](memory-budget.md) estimates 14,080); idle in the release |
| KV | 0 in the strip | the KV cache keeps the regions' attention areas |

The table cannot also leave the strip room for KV: with the built packing, table + MTP is 55k of the strip's
55k. The floorplan decides the trade (the geometry is a parameter, §6); §2.3 lists the other places that could
hold table rows.

### 2.3 Spare words and idle PEs inside the regions (measured, not built)

A survey of the production region (a development-tree tool, not in this release: `tools/data/wafer4-plan.json`,
every route of `gen/handoff.region_route_set`, the linked program sizes), per region:

| PEs | Count | Spare per PE (after 1 KB stack, a 2.6 KB lookup allowance (table.csl: 1.8 KB), 3 GDN state versions) | Spare per region | Free user colors per PE |
|---|---:|---:|---:|---|
| GDN state (`csl/gdn/region_state_ver.csl`) | 6,144 | 9.1 KB | 56 MB | 8–16 |
| row ends | 544 | 24.1 KB | 13 MB | 10–11 |
| heads | 320 | 30.2 KB | 9.7 MB | 10–13 |
| GDN band | 448 | 25.4 KB | 11.4 MB | |
| attention cache + softmax | 576 | 23–34 KB | 14 MB | 8–18 (the KV's own: excluded below) |
| region cells | 174,080 | 0 (784 B of stack) | 0 | 12–16 |
| idle PEs (route fillers, unused rows) | 7,019 | 40.9 KB (whole PEs) | 287 MB | GDN area: 16–18 |

* **Spare words** (non-cell programs, without the KV's cache and softmax PEs): ~0.37 GB for the 4 regions, 21 %
  of the packed table, in pieces of 9–30 KB.
* **Colors are not the obstacle.** Every non-cell PE has 8–18 user colors that no region route uses, and from
  every non-cell PE some color stays free along its whole column to the region edge (and along its row to the
  nearest head column). The memory budget's "the GDN area routes use all 20 colors"
  ([memory-budget.md](memory-budget.md)) holds for the union over the area, not per PE.
* **The GDN area's idle PEs** (~2,577 per region with 16–18 free colors, 10.3k in all) can hold whole table PEs:
  ~0.44 GB, a quarter of the table, with the lookup program as built. Their lanes would cross cells of the same
  and the other regions (12–16 free colors per cell).
* What either needs: the lookup code in five region programs (in the region generators), the token tree and
  the delivery paths planned against the region routes, for every holding PE; and for regions 1–3, paths
  through the other regions to region 0's heads. Not built for the strip table (§8–§10 build it).
* The lm_head cells have 4.8 KB of stack room each (44.3 KB linked): ~4 KB usable × 66,462 cells = 0.27 GB in
  4 KB pieces, in the cells' own program.

## 3. Numerics: the packed rows

Measured over the whole table (1.27G values): the nonzero magnitudes lie in [2^-34, 1) (exponents 93 .. 126),
7,528 values are zero, none subnormal. The exponent's entropy is 2.58 bits (2.584 per channel too: the channels
are alike), the mantissa's given the exponent 6.93 bits. No two rows are equal.

| Exponent | 120 | 119 | 121 | 118 | 117 | 116 | 122 | 115 | 114 | ≤ 113 | ≥ 123, 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| share | 31.1 % | 22.3 % | 19.7 % | 12.4 % | 6.4 % | 3.3 % | 1.7 % | 1.6 % | 0.8 % | 0.8 % | 0.003 % |

**Code** (`gen/embed.py` `EXP_LEVELS`): 2-bit digits; level l is l digits 3 and a digit 0 .. 2: level 0
{120, 119, 121}, 1 {118, 117, 116}, 2 {122, 115, 114}, 3 {113, 112, 111}, 4 {110, 109, 108}, 5 {107, 106, 105};
at level 5 the digit 3 escapes to the raw 8-bit exponent (4 digits). Mean 2.66 bits per exponent (binary
Huffman: 2.62; entropy 2.58).

**Row format** (one 16-value row of one slice, `host/embed_pack.py`):

| Part | Bits per row | Note |
|---|---:|---|
| sign + mantissa bytes | 128 | indexable: row r at word 8r |
| primary: every value's first digit | 32 | indexable: row r at word 2r. 73 % of the values are level 0 and decode from it alone |
| continuation: the other digits | 10.6 (mean) | one stream per PE, rows back to back |
| index | 4 + 1 | a 4-bit continuation length per row, a digit offset per 16 rows |
| raw rows | | rows whose continuation exceeds 14 digits (0.64 % of rows × slices): their 16 exponent bytes in a list, 15 filler digits in the stream |

With the raw rows' lists that is 176.5 bits per row, **11.03 bits per value**, 1.753 GB for the whole table
(measured over every row and slice of the checkpoint). bf16 = sign << 15 | exponent << 7 | mantissa: exact by
construction; `decode_row` (host) and `table.csl` (device) decode in the same order.

**Fill.** Each slice's PEs are filled in token order (head column top to bottom, then the extras) up to 10,700
words, so token 0 sits at the lane top and the ids grow away from it. Every slice needs 128 or 129 PEs; the
geometry gives 129.

## 4. Dataflow and cycles

### Trees, colors, routes

* **Head column** (79 PEs): trunk nodes every L = 8 rows (the first is the lane top); the 7 PEs below a trunk
  node send to it on their own colors M0 .. M6 (straight up; the members above pass them on); trunk node g
  sends to trunk node g − 1 on TR[g mod 2], through the members of segment g − 1.
* **Extras** (50 PEs): the same structure along a snake path (columns alternately down and up) through the
  extras area, rooted at the path's first PE. That root sends its 8 words along its row on a T color to the
  head-column PE of the same row (the relay), which forwards them up the trunk. T flows of one row that overlap
  get different T colors: **4 T colors**, ≤ 5 flows per row, the longest 522 hops.
* Slices are assigned to extras areas nearest first; inside an area, mirrored (the nearest head column gets the
  area's nearest columns), so the T flows of one side nest.
* **Token**: one color, one multicast tree: from the entry along row 1 both ways and down every column (in the
  standalone test also west along row 0 to the receivers, which time it).
* **15 colors** in all: TOK, LANE, M ×7, TR ×2, T ×4. 5 user colors stay free. Every link is walked from the
  sending RAMP to the receiving RAMP (`gen/embed.py` `verify`); no PE configures a color twice.

Per PE: 2 input queues (token, data: rebound per token with `<tile_config>`), 1 output queue (its parent color),
2 microthreads, 2 local tasks. A PE's child table (up to 2 token intervals per child, ≤ 9 children) is uploaded
in its header; the program only compares the token with ranges.

### Decode

`table.csl` `decode`: the continuation offset (the group's checkpoint plus up to 15 length codes), then one
loop over the 16 values: the first digit from the primary field, the continuation reader only for the 27 % of
values that need it. The loop is written for size: the first version (separate reader and level functions, a
pair-unrolled loop) was 1.6 KB larger, i.e. 3.4 % of a PE and one PE per slice more. Simulator trace
(simtracer): a CE instruction takes ~1.5 cycles and a taken branch 6.

### Cycles

**CS-3** (run `embed-prod-hw-001`: the production program with the checkpoint's table, 32 lookups, one per
f_run; TSC cycles at 749 MHz). "Token to last value" = from the token leaving the source to the 8th word at the
slowest of the 320 receivers. The receivers time it on their own clocks (the token reaches them along row 0);
the broadcast column is the token route's hop count × 2.33 (the CS-3 long-row figure), so its error goes into
"delivery".

| Lookups | Token to last value: median | min | max | broadcast | owner lookup | unpack (decode) | send | delivery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all 32 | **3,155** | 2,772 | 5,282 | 777 | 25 | 2,051 | 37 | 221 |
| owner in the head column (21) | 3,049 | 2,772 | 3,330 | 818 | 25 | 2,074 | 37 | 154 |
| owner in the extras (11) | 4,042 | 3,891 | 5,282 | 534 | 25 | 2,039 | 37 | 1,481 |

* The decode is **65 %** of a lookup. Over all 10,240 owner decodes: median 1,714, min 872 (raw rows: exponent
  bytes, no digits), max 3,382 (the vocabulary's last rows: many escapes).
* Delivery from the lane top: 49 cycles (1 hop + 8 words + the receive). Each trunk forward adds ~5 cycles
  besides its hops (head column, row 78: 10 forwards, 279 cycles). An extras owner adds its T flow: up to 522
  hops, ~1.2k cycles.
* Ids 0 .. ~152k (in the head columns) take ≤ 3.3k; the higher ids (extras) ≤ 5.3k. The fill puts the low ids,
  the frequent ones of a byte-level BPE vocabulary, nearest the lane tops.
* Model (`gen/embed.py` `model`, the CS-3 constants above): lane top 2.64k (measured 2.77k), head column's last
  PE 3.05k (measured ≤ 3.33k), extras' last 3.88k (measured 3.9–4.1k; 5.3k for the vocabulary's last ids, whose
  rows decode in 3.1k).

**In the token loop** (§6) the token route from the lm_head corner (961 hops) and the lanes on to region 0's
heads (818 hops) add ~4.1k at 2.33 cycles per hop: **~7.3k cycles median, ~9.4k worst** from the argmax to
region 0's last head (~10 µs at 749 MHz), 0.5 % of a 1.3M-cycle pass. This estimate assumed lanes of 818 hops,
from an earlier region placement; in the wafer program region 0 sits directly north of the table and the lanes
are 273 hops (§6).

**Simulator** (8 slices × (9 + 5) PEs, 280 real rows of 8 real slices, 32 lookups including both ends of the
vocabulary, 11 with raw slices and 7 with escapes): **0 of 2,048 words differ**; token to last value 2,022
median (1,828 .. 2,387); decode 1,700 median over all owners (904 .. 2,241), the same as on CS-3 (1,714). The
test reads the receivers first after each launch: a host D2H is relayed by the CEs of its row (memcpy
`f_send_data` / `f_push` tasks), and reading the table PEs while they decode added ~40 % to the decode in the
first runs.

## 5. Upload

The packed table is 41,317 PEs × 10,700 words = **1.768 GB, uploaded in 8.2 s** (216 MB/s; 79 H2D calls of one
table row, 22.4 MB each, 32-bit copy mode). The host packs it beforehand, before the runtime holds a system:
digit counts and fill 15 s, packing 62 s (numpy, on an ALCF node). The program load took ~4 min.

## 6. Integration: how it plugs into the token loop

### Interface (spec.json `interface`)

| | Where (table coordinates; south strip: wafer = table + (0, 1090)) | Color | Direction |
|---|---|---|---|
| table | rows 1 .. 79, x = 0 .. 522 | 15 colors inside (TOK 0, LANE 1, M 2–8, TR 9–10, T 11–14) | |
| token in | entry PE (348, 1) = wafer (348, 1091) | TOK = 0 | from the NORTH, one u32 per pass |
| 8 words out per slice | lane tops (x_j, 1), x_j = j or j + 28 | LANE = 1, or per slice (`plan(lane_of=...)`, `interface.lanes.color_of`) | to the NORTH, bf16 pairs (hand-off format) |

`python3 gen/embed.py --prod --body` also writes `body.csl`: the table alone (523 × 79, its first row is the
plan's row 1), position independent like a region layout, so a wafer generator can place it with
`gen/wafer.offset_coordinates` at any origin. The colors inside are free to choose (the plan takes the first
free ones of a registry); only TOK and LANE meet the outside.

Every geometry number is a parameter: `--rows` (strip height), `--heads` (the receivers' columns, slice order),
`--extras` (column runs for the other PEs of every slice; the last may be open-ended), `--xtok` (entry column),
`--NX`, `--NTAB`, `--L`. On floorplan v3 (the 79 spare rows between the region rows; [floorplan.md](floorplan.md))
the same rectangle moves to y = 545 .. 623, with the head columns of the regions above it.

### In the wafer program ([lmhead.md §7](lmhead.md))

`gen/wafer.py --embed DIR` places this table under the 4-region program with the head and closes the token loop:

* **Token route**: lm_head corner (725, 583) → entry (348, 1,091), on TOK = 0, 961 hops: north in the head to
  the gap row y = 545, west, then south down the gap column x = 348. The head is planned with color 0 reserved.
* **Lanes**: lane top (x_j, 1,091) → region 0's head (x_j, 818), 273 hops, planned by `gen/handoff.py`
  (`EmbedSource`) against every region route and hand-off. Each lane takes the first color free on its column,
  and the table sends each slice on its own lane's color (`plan(tok, lane_of=...)`). Color 1 cannot cross the
  region cells (their A.reduce chains route 0, 1, 2 and 19 on every cell row).
* **Placement**: region 0 is the bottom-left region, just north of the table (the column snake), so the lanes
  cross only region 0's south half.
* **Region 0's heads**: `csl/lib/handoff.csl` `recv` with `start` (m = 1, no forward); the pass starts on
  arrival.
* **Run control**: the table PEs follow `framework/csl/lib/runctl.csl` with NR = 1, R = 0 (one lookup per pass, one
  unblock per launch). The test row (receivers and source) is not part of `body.csl`.
* **Table program changes for the wafer**:
  * the tab symbol is `etab` (the GDN band has a `tab`);
  * `f_init` arms the first lookup and is exported;
  * `emit_parts(p, prog_dir, pre="EM_")` gives the body's declarations and statements for a wafer generator.

Not built for the strip table:

1. **MTP drafts** need the embedding of each drafted token at the MTP layer's heads: a second set of lane tops
   (or a multicast from the lane tops) toward the MTP block beside the table, and the token from the MTP's
   argmax into the same entry (the tree serves one token at a time; a pass id would tell region 0 from MTP
   lookups).
2. **Floorplan v3**: there the holders of §9 replace this table. The token goes to their roots, and the
   holders' records feed region 0's heads, which decode.

Uploads: 79 row rectangles of 523 PEs × 10,700 words (§5). `host/embed_pack.table_blocks` packs them from the
checkpoint's bf16 table, in ~100 s on the host.

## 7. Levers

| Lever | Effect | Cost |
|---|---|---|
| table PEs in the GDN area's idle PEs (§2.3) | −10.3k strip PEs (0.44 GB), ~12k tokens of KV | paths planned against the region routes; region generators place the table PEs |
| table rows in the region programs' spare words (§2.3) | up to 0.37 GB (~8.6k PEs) | lookup code in five region programs, scattered 9–30 KB pieces |
| binary Huffman instead of the 2-bit digit code | −0.04 bits per value (−0.4 %, ~170 PEs) | a slower, larger decoder |
| one checkpoint per 32 rows | −0.03 bits per value (~120 PEs) | up to 31 length codes per lookup |
| a faster decoder (pair table for two level-0 digits) | −30 % of the decode | +~0.5 KB of code = 1 PE per slice |
| entry nearer the far slices (two entries, or the token down the lm_head column into the strip's east end) | the broadcast's far corner | a second token route |

## 8. The table in spare words of PEs that run other programs (design)

**Not part of the rc2 release.** §8–§10 describe work that was built and tested on its own but is not in the
release program, and its code (the planners, the 12-bit packer, the decoder in region 0's heads, the whole-PE
holder program and the test programs) is not published. One piece is in this repository: the holder module
`csl/lib/embed_holder.csl`, because the region's cell program names it in a compile-time import
(`csl/mlp/cell.csl`, parameter `embed`). The release builds the cells without the role (`gen/mlp.py`
`embed_cells = 0`), so they import the stand-in `csl/lib/no_embed.csl` and the module is inactive. See
[future work](future-work.md).

The strip rectangle (§2) takes 41,280 whole PEs that a larger-context floorplan wants for KV pages (~39k
positions of context). The holders spread the table over PEs that already run a program, in chunks of a few KB.

* **What a holder costs.** A lookup without decode (token range check, child table, forward, send of fixed-size
  records) is **1.0 KB** of code, measured with a size probe (`table.csl` without the decoder: 5,120 B beyond
  the table vs 4,128 B for memcpy alone); the decoder of the 11-bit format adds 0.8 KB. So a holder with a few
  KB to give does not decode: it stores **fixed 12-bit records** (6 words per row and slice: sign, 4-bit
  exponent offset from a per-holder base, mantissa; escapes as raw rows in the holder's list) and sends the 6
  words. The decode happens once per slice where the lane ends: a vector decode of 16 values (~10 DSD ops,
  ~250 cycles) in region 0's head after its hand-off receive.
* **Where the bytes are** (4 regions and the lm_head; 1 KB of stack and the 1.0 KB holder code taken off):

  | Area | PEs | Per PE | Total |
  |---|---:|---:|---:|
  | non-cell region PEs: GDN state (after 3 state versions), row ends, heads, GDN band, qk, ba | 30.4k | 1.8–37 KB | 0.42 GB |
  | GDN-area idle PEs (whole) | 10.3k | 42.5 KB | 0.44 GB |
  | lm_head cells | 66.5k | 3.0 KB | 0.20 GB |
  | softmax PEs | 256 | 36 KB | 0.01 GB |
  | **subtotal without the cells** | | | **1.07 GB**, 56 % of the 1.91 GB 12-bit table |
  | memcpy-free region cells (weights over the fabric) | 696k | 3.0 − 1.0 = 2.0 KB | 1.39 GB |
  | **total** | | | **2.46 GB**: the 12-bit table fits, 0.55 GB to spare |

  The 1.0 KB of code is a third of a memcpy-free cell's 3.0 KB, so cells alone do not hold the table; cells
  plus the spare words do.
* **Which PE holds what.** Slice s goes first to holders in head s's own column, whose words go straight north
  or south to head s without crossing another lane. The rest of a slice comes from holders off the column, each
  linked by a T flow along its row to one relay in the column, as in the strip (§4). Inside a holder: one
  contiguous token range of one slice, filled in latency order, so the low, frequent ids are nearest the head.
* **The token** is broadcast on one color to every holder: color routing cannot address a PE. A non-owner
  spends one task (~40 cycles of its CE) per token: 0.003 % of a 1.3M-cycle pass of the program it shares the
  PE with.
* **Delivery**: per head column, segment trees as in the strip; the head receives on an input queue rebound per
  token, as `csl/lib/handoff.csl` does. Along a head column that takes 12 colors with L = 8, or 7 with L = 3 at
  the price of more forwards.
* **Model** (CS-3 constants of §4): ~5.8k cycles worst (~7.8 µs) from the vocabulary head's corner to the
  decoded values at region 0's heads, less than the strip table's in-loop estimate (§4): the holders sit on the
  way to the heads, and the slow scalar decode (1.7k) leaves the critical path.

## 9. Holders on floorplan v3 (built, not in the release)

The design of §8, built on floorplan v3 (`gen/floorplan.py`; [floorplan.md](floorplan.md),
[context-max.md](context-max.md)): the table lives in fixed 12-bit records in PEs that run other programs, and
the rest in whole PEs of the middle strip. Region 0's heads decode. The parts: a planner (the holder inventory
from each holder kind's spare words, trunks sized to each slice's need, T flows, token routes, colors against
every host route), the holder module `csl/lib/embed_holder.csl` (token → owner sends 8 words / forwarder moves
a child's 8 words with one fabin → fabout / nothing; 1 input queue, 1 output queue (+1 to re-send the token),
1 microthread, 1 task, no decoder: 1,136 B with its glue), a decoder module for region 0's heads (receive 8
words, decode a record into 8 words of bf16 pairs or copy a raw row), a whole-PE holder program, the 12-bit
packer with its reference decoder, and a simulator / CS-3 test. In the test program every holder runs the
whole-PE holder program at its place, as a stand-in for its host program.

### 9.1 Where the records are (v3, production plan)

Spare words per holder: 48 KB − the host program's linked end − 512 B stack − 1,152 B module, and − 18,432 B for
the 3 GDN state versions on state PEs.

| Source | Host program (end) | Spare per PE | Holders used / there | Bytes used / there |
|---|---|---:|---:|---:|
| GDN state PEs, x = 162..177, band rows 0..23 | region_state_ver.csl (18,000) | 11,056 B | 24,576 / 24,576 | 0.272 / 0.272 GB |
| GDN idle PEs, x = 162..168 idle rows + the band area's head row | idle.csl (4,656) → the whole-PE holder | 42,832 B | 4,544 / 4,544 | 0.195 / 0.195 GB |
| row ends x = 160 (and the norm root) | rowend.csl (21,408), normroot.csl (5,824) | 26,080 B | 2,170 / 2,180 | 0.057 / 0.057 GB |
| KV pages' softmax PEs: slot pages (x = 183) and GDN-row pages (x = 173) | v3 page softmax (assumed end 16,000) | 31,488 B | 2,601 / 2,816 | 0.082 / 0.089 GB |
| lm_head cells | lmhead cell.csl (44,304) | 3,184 B | 38,179 / 66,462 | 0.122 / 0.212 GB |
| lm_head heads, row ends | head.csl (12,640), rowend.csl (19,792) | 34,848, 27,696 B | 219 / 1,223 | 0.006 / 0.034 GB |
| **spare words, total** | | | **72,289** | **0.733 GB** |
| **whole PEs, middle strip** (697 × 40) | whole-PE holder | 42,976 B | **27,699 / 27,880** | 1.190 / 1.198 GB |
| **total** | | | 99,988 | 1.923 GB (table 1.907 GB + 3.8 MB raw rows + headers) |

* All 4 regions take part (regions 0 and 1 above the middle strip, 2 and 3 below): 18 columns each.
* Not used: region heads (no color along their columns), the GDN band column x = 161 and the attention band
  column x = 178 (2-3 free colors along them), the cells (until memcpy-free, §9.8), the KV cache PEs (KV), the
  strip pages' softmax PEs in the top and bottom strips (no way to region 0's heads).
* The lm_head columns are used to 58 %: each column half is one trunk (one slot), sized to what the slice at its
  attach PE still needs; the far ends stay empty.
* **27,699 whole PEs remain**, not the ~19.6k that the floorplan's table assumed ([context-max.md](context-max.md)):
  the reachable spare words are 0.73 GB, not ~1.1 GB (§9.7).

### 9.2 Records

* 12-bit codes `sign << 11 | (e − base) << 7 | mantissa` for exponents e in [base, base + 15], one base per
  holder (107 everywhere: 0.15 % of the checkpoint's 79.5M slice-rows are outside, at most 662 in one slice). A
  row of a slice is 6 words; a raw row (an exponent outside, e.g. a zero) costs 6 + 8.
* The owner sends `[6 words, base, 0xFFFFFFFF]` or the raw row's 8 words of bf16 pairs; the head tells them
  apart by word 7 and writes 8 words of bf16 pairs, the hand-off format. The record layout is in the header of
  `csl/lib/embed_holder.csl`.
* Host check: every row of every slice packs, decodes and compares bit for bit: **0 of 79,462,400 slice-rows
  differ** (1.923 GB packed in 106 s).

### 9.3 Trees, colors, tokens

Each slice has a home column (the 40 strip PEs under head s, a trunk/member chain with L = 4 to the lane top,
whose words go north through region 0's cells to the head, 273 hops) and snake runs in the extras areas (x =
160..187 and 348..696, nearest slices first), each with a T flow on the least loaded strip row. Each region
column (x = 160, 162..177, 183) is cut into k trunks hung off its first strip PEs, with k and L chosen from the
colors free along the column (n): 1 token + (L − 1) members + 2 trunk + (k − 1) farther links ≤ n (n = 9 at
x = 162..177: k = 3..4, L = 3; n = 6 at x = 160 and 183: k = 4..5, L = 1). Each lm_head column is two halves,
linked along a strip row. The token goes from the vocabulary head's argmax root west along the head row, along
the strip's spine and every strip column, and is re-sent up and down the region columns and east to the lm_head
roots: 198 token routes in all. Every link and route takes the first color free on every PE of its path,
against every host route; colors 0..18 are used, never 20..23. All 99,988 links are walked from the sender's
RAMP to its parent's.

### 9.4 Cycles and checks

**Simulator** (a mini build: two synthetic regions with the production's column kinds around a 6-row strip and
a 5 × 21 head; 19 × 38 PEs, 279 holders of all 9 kinds, 4 real slices, 120 real rows): **0 of 1,024 words
differ** over 32 lookups; every packed row decodes on the host. Decode at the head: **264 cycles** for a record
(unrolled; the loop took 729), 82 for a raw row.

**CS-3** (run `embed-holders-hw-002`: the v3 plan at full size, 755 × 1,170 PEs, the checkpoint's table):

| Check | Result |
|---|---|
| head words, 32 lookups × 320 heads × 8 | **0 of 81,920 differ** (21 of the 32 rows have raw slices, up to 60 of 320) |
| every packed row, decoded on the host | 0 of 79,462,400 slice-rows differ |
| every holder's tab read back after the run | 0 of 99,988 differ (1.92 GB in 20.3 s) |
| upload | 1.923 GB in **16.7 s** (299 rectangles); packing 64 s on an ALCF node |

Cycles, token → the last of region 0's 320 heads (decoded), per lookup: **median 6,548, min 2,942, max 7,376**
(≈ 8.7 µs at 749 MHz; the head-local part is measured, the token's travel to the head is its hop count × 2.33).

| Lookup class (owner of the slowest slice) | Lookups | Last head | Slowest owner's path to its head |
|---|---:|---:|---|
| home column (ids < 3k: tokens 0, 1, 449 .. 2,972) | 10 | 2,942 .. 2,952 | 273 hops (the lane), 0-1 forwards; token 743 hops |
| GDN idle / state trunk | 3 | 4,542 .. 5,048 | 746-863 hops, 5-8 forwards |
| lm_head trunk | 19 | 5,210 .. 7,376 | 1,281-1,624 hops, 81-160 forwards; token 320-613 hops |

* Per stage on CS-3: owner record copy 276-278 cycles (the token task, range check and the 6-word copy), owner
  send 34-36, head decode **231**.
* The plan's latency model (hops × 2.33 + forwards × 5 + 330) gives 5.6k median, 6.3k max for these ids: on
  CS-3 a forward costs ~10 cycles, not 5.
* The strip table took 3,155 median / 5,282 max (§4): the holders are faster for frequent (low) ids and ~2k
  slower for the rest, from the deep lm_head trunks (levers in §9.7).

### 9.5 What each host program adds (the include files)

Every holder adds, in its program:

```
const eh = @import_module("../lib/embed_holder.csl", .{ .NTAB = <words>, .tok_c = <token color>,
  .tok_fwd = <re-sends?>, .tok_out_c = <color>, .up_c = <link color>, .stamp = false,
  .res = .{ .iq = I, .oq = O, .oq_tok = O2, .ut = U, .t_step = T1, .t_pass = T2 } });
task embed_pass() void { }                         // or the host's own count of embedding passes
comptime { @bind_local_task(embed_pass, @get_local_task_id(T2)); }
// once, at the program's first f_run or start task:  eh.start();
```

and its layout declares `@export_name("etab", [*]u32, true)` and `@export_name("erec", [*]u32, true)`; the
routes (from the planner's `spec.json`: the PE's link color up, the colors its children's links end on, the
token color in and, for re-senders, out) are laid out by the generator. Per host program:

| Host program | Free resources (union of its variants) | The module takes | Fits |
|---|---|---|---|
| GDN state PE (region_state_ver.csl, state blocks) | iq 6, 7; oq 4..7; ut 7; tasks 18+ | iq 6, oq 4, ut 7, tasks 18, 19 | yes |
| GDN state root column (x = 170) and norm root | no input queue (iq 2..7 used) | — | **no**: 1,536 PEs, 17 MB in the plan; the state program must free one queue |
| row end (rowend.csl) | linked rows: no input queue, no microthread | — | **no** as is: 2,166 PEs, 57 MB in the plan; unlinked rows leave iq 4, 5 and ut 5 |
| GDN idle PE | idle.csl: everything | the whole-PE holder replaces idle.csl | yes |
| KV page softmax PE | v3's page softmax program (not built) | 1 iq, 1 oq, 1 ut, 2 tasks, 31 KB | to be reserved |
| lm_head cell (lmhead cell.csl) | iq 5..7; oq 3..7; ut 4..7; tasks 11+ | iq 5, oq 3 (+4 at roots), ut 4, tasks 11, 12 | yes |
| lm_head head, row end | iq 6, 7 / 7; ut 6, 7 / 5..7 | one of each | yes |
| whole strip PE | — | the whole-PE holder | yes |
| region 0's head | iq 0, 2..7 and ut 2..7 used | the head's decoder module: 1 iq, 1 ut, 1 task | yes, as a receiving head's hand-off does (`csl/lib/handoff.csl`): the norm-factor multicast's input queue (idle from the head's last norm to its next pass start; region 0's merge-chain sends rebind it to their merge color at the last norm, so the head binds it back to 13 after its send, as `arm_recv` does) and the A multicast's microthread; the decode takes the place of `received(dst)`, and the pass starts when the decode is done |
| the vocabulary head's argmax root (corner) | oq 5..7, ut 7 | one 1-word send of the token on 9 west along the head row | yes |

The two "no" rows hold 74 MB of the plan: until those programs free a queue, the plan without them needs ~1.7k
more whole PEs (the planner drops a kind by giving it 0 spare words).

### 9.6 Lessons from building it

* **Two async operations that activate the same local task can collapse into one run** (a pending activation is
  a flag, not a count). The first module re-sent the token and sent the record on two microthreads, both
  activating one "done" task, and counted completions; when both finished before the task ran, it ran once and
  the PE never re-armed (CS-3 run `embed-holders-hw-001` stalled at its first lookups, after the upload; a
  forwarder micro-benchmark stalls the same way in the simulator). The module now runs a token's steps one
  after the other on one microthread, each started by the last.
* **A shared input queue can only be rebound when it is empty**: the simulator stops with "Attempt to remap
  input queue 2 from C0 to C3, but the input queue is not empty" when the next token is already queued. The
  token loop never has more than one token on its way; the test reads the heads after every launch (their command fence)
  before the next one.
* The simulator (simfab) runs ~0.8M tile-cycles/s per thread: a 47 × 284 reduced wafer of the real small region
  (13.3k PEs) does ~100 cycles/s, so the simulator build is the 19 × 38 mini build.

### 9.7 The whole PEs that remain, and levers

27,699 whole PEs hold 1.19 GB; the spare words reached hold 0.73 GB. The floorplan's table (~19.6k whole PEs)
counted 1.07 GB of spare words plus 0.29 GB of all v3 pools' softmax PEs. The difference: heads, the GDN band
column and the attention band column have only 2-3 free colors along them (0.09 GB); the lm_head columns are
used to 58 % (one trunk per column half, and only the slices whose runs end at the strip's east columns reach
them: 0.12 GB unused); the strip pages' softmax PEs have no path to region 0's heads. Levers, largest first:
memcpy-free cells (§9.8: ~7k whole PEs left); two trunks per lm_head column half (+~0.05 GB, ~1.2k PEs); the
lm_head columns' far halves through a second attach row; the GDN band column with an L = 1 chain on its 2-3
colors (+0.03 GB). Latency levers: the owner's 277 cycles (send the 6 record words straight from the tab, then
[base, marker] from a constant pair, as two chained sends); fewer forwards on the lm_head trunks; shorter T flows
for the far west slices (up to 560 hops).

### 9.8 Later: memcpy-free cells as holders (specified; built in §10)

* With memcpy-free cells ([context-max.md §6.4](context-max.md)) every cell has ~2.77 KB more; the module without
  memcpy glue is ~1.0 KB, so ~1.7 KB of records (~70 rows of one slice) per cell: 0.30 GB per region.
* Colors: along a cell column only 9 (the weight load's, idle after the load) and 13 are free. A holder column
  needs 3: the token outward and an L = 1 chain inward on two alternating colors. Two ways: (a) the token rides
  the column's own multicast (A.mcast) as one extra word at the start of a pass, sent by the head; the chain
  alternates 9 (its routes reset at run time after the load, rx single direction) and 13; (b) one color with two
  switch positions (token outward, then flipped inward).
* Which columns: regions 1 and 2's cell columns end at the middle strip (trunks hung off strip PEs, as the
  region columns now); region 3's cell columns lie under region 0's head columns, so each joins its home column
  at (x_s, 604) directly; region 0's own cells cannot (13 is the lane in the south arm, and the head can take 13
  from one side only).
* With regions 1..3: ~0.9 GB, which leaves ~7k whole PEs; with the MTP layer's blocks in region 3, ~0.6 GB.
* Program changes: `csl/mlp/cell.csl` imports the module (1 iq, 1 oq, 1 ut, 2 tasks, free in the cell after
  memcpy goes) and calls `start()` when its load is done; `gen/mlp.py` lays out the chain routes and the token
  word; the host appends the records to the cells' load stream after the weights (the stream grows by the
  records' words).

## 10. Memcpy-free cell holders on v3p-final-b16 (built, not in the release)

The table on the placement `v3p-final-b16` (`gen/floorplan.py`, [context-max.md §11.7](context-max.md)): in the
memcpy-free region cells, in the spare words of §9 and in the placement's embedding rectangles. Region 0's heads
decode, as in §9.

**The cell role.** `csl/mlp/cell.csl` with `embed.on` runs `csl/lib/embed_holder.csl` on memcpy's queues 0 / 1
and the seventh microthread, with one local task. Its tab arrives after the weights on the load stream
(`host/region_uploads.cell_streams(holder=)`), and it starts when the load is done. With `rt_cfg` the holder's
colors come from its tab (one program for every holder cell); an empty tab leaves the holder inert (it never
binds its queues). Room: the fullest memcpy-free cell ends at 45,472 B; the role adds 1,408 B (the module and
its glue, measured on the cell ELF) plus its tab; 432 tab words (1,728 B) leave 544 B of stack in the fullest
cell. Every cell of a column takes the same rounds of the load stream, so one tab size serves all. The role runs
beside the cell's blocks on its own queues and microthread: a lookup happens before region 0's pass, while the
other regions' cells wait for their input.

**The placement.** Slice s's home is region 0's whole column x_s (both arms, 544 cells); the lane top is the cell
next to the head, one hop on 13 into it. The other holders (every other cell quadrant of the four regions, groups
of non-cell holder columns, the gap column, the strip rectangles) form areas; a slice takes a run of an area,
nearest areas first, linked by a T flow to its home. Per column the holders form a two-level tree, so the deepest
owner is 36-42 forwards away instead of 160 (§9.4). The west slices cross the middle strip's KV bands with one
link per column, on colors that the far KV pools leave free there (12 and 16 in the second plan below;
[kv-pages.md §8](kv-pages.md)).

| Plan (V = 248,320, 320 slices, 432-word cell tabs) | `v3pb16-432`: every holder kind (the CS-3 run) | `v3pb16-int`: cells, whole PEs, GDN idle PEs, gap column |
|---|---:|---:|
| holders | 582,434 | 657,428 |
| memcpy-free cells | 542,017 of 696,320 (0.937 GB) | 637,684 (1.102 GB) |
| whole PEs: the embedding rectangles | 6,931 of 8,724 (0.298 GB) | 8,657 (0.372 GB) |
| whole PEs: the gap column (x 348) | - | 1,081 of 1,106 (0.046 GB) |
| GDN idle PEs | 8,659 (0.371 GB) | 10,006 (0.429 GB) |
| state / row-end / softmax spare words | 21,081 / 2,143 / 1,603 PEs (0.339 GB) | - |
| bytes | 1.945 GB | 1.949 GB |
| deepest owner | 1,491 hops, 36 forwards | 1,516 hops, 43 forwards |
| model, last head of a slice (hops × 2.33 + forwards × 12) | max 6,075, median 4,481 | max 5,992, median 4,408 |

The second plan uses only holders that need no change to a host program besides the cell role.

**Results.** In the simulator, a memcpy-free region of 16 × 8 cells and 4 layers with the role and a lookup
overlay (16 cell holders on one row, 96 real rows of slice 0, 12 lookups): the region's pass is unchanged and
bit-exact against the region order (256 values, 0 differ, 5,113 cycles per block), and **0 of 96 lookup words
differ**. On the CS-3 (run `embed-cells-hw-002`: the `v3pb16-432` plan at full size, 755 × 1,170 PEs, every
holder as the whole-PE holder program with its colors in its tab, the checkpoint's table):

| Check | Result |
|---|---|
| head words, 32 lookups × 320 heads × 8 | **0 of 81,920 differ** (21 of the 32 rows have raw slices, up to 60 of 320) |
| every packed row, decoded on the host | 0 of 79,462,400 slice-rows differ |
| every holder's tab read back after the run | 0 of 582,434 differ (1.945 GB in 16.7 s) |
| upload | 1.945 GB in **11.2 s** (162 rectangles); packing 83 s on an ALCF node |

Cycles, token → the last of region 0's 320 heads (decoded), per lookup: **median 5,512, min 3,012, max 6,205**
(§9.4's v3 holders: 6,548 / 2,942 / 7,376). Per stage: owner record copy 290 cycles, owner send 35, head decode
231. The plan's model gives max 6,075; measured 6,205. The deep lm_head trunks of §9 are gone (≤ 45 forwards
instead of 160), which takes ~1.2k cycles off the slow lookups; what remains is the distance: an owner in regions
2 and 3 is 1.2-1.5k hops from region 0's heads.

**Program load.** The CS-3 program load grows with the number of distinct PE images (code × parameters ×
routes) in the artifact (a 900 s watchdog stopped two earlier runs of this plan before the runtime came up):

| Artifact | ELFs | Size | Load (job running → runtime up) |
|---|---:|---:|---:|
| §9.4 v3 holders (`embed-holders-hw-002`) | 4,498 | 94 MB | ~5.5 min |
| the full 4-region system with memcpy-free cells (`wafer4lkvmcf-sunny-hw-001`) | 5,143 | 109 MB | ~8 min |
| this standalone plan (`embed-cells-hw-002`) | 17,724 | 201 MB | **18.4 min** |

The holders share one program per tab size (their colors come from their tabs), so the variety is the routes:
every holder's links and token tree differ from its neighbours'. On the wafer the embedding routes land on region
cells whose own routes repeat per column class, so the wafer program's ELF count (and its load) would grow by a
similar amount. A lever, built and bit-exact in the simulator but not at full size: the PEs with the module set
their routes at run time from the tab (`tile_config.color_config`, their colors held in teardown until then),
which leaves in the images only the routes of the other PEs that a link or a token tree passes. In the
integration plan the module PEs have 18.7k route sets but only 1.9k color sets.
