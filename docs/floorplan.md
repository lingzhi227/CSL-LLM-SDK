# Wafer floorplan (design note)

> **rc3.** This note was written for the previous release, rc2: where it says "the release", it means rc2, which did not have floorplan v3 and the MTP layer. rc3 builds floorplan v3 with the MTP region: see [architecture](architecture.md#1-the-wafer-map).

**Status.** The release uses the as-built floorplan: four regions in a 2 x 2 snake by columns, the vocabulary head
east of them and the embedding table south ([architecture §1](architecture.md#1-the-wafer-map)); §1 summarizes it.
The larger-context floorplan v3, with KV strips between the region rows, is an unreleased design
([context-max.md](context-max.md) §2, §11). `gen/floorplan.py` holds v3 and its placements; it is published because
`gen/wafer.py` imports its rectangle helpers, and the release program uses none of its floorplans. The rest of this
note is the first-pass floorplan analysis that led to the as-built layout, with its estimates marked as such.

## 1. The release's floorplan

On the 755 x 1,170 program area (memcpy takes the outer columns and rows):

| Component | Rectangle (x, y, w, h) | Notes |
|---|---|---|
| region 1 (layers 16-31) | (0, 0, 348, 545) | |
| region 2 (layers 32-47) | (349, 0, 348, 545) | |
| region 0 (layers 0-15) | (0, 546, 348, 545) | just north of the embedding table |
| region 3 (layers 48-63) | (349, 546, 348, 545) | next to the vocabulary head |
| vocabulary head | (697, 0, 58, 1167) | final norm, lm_head, argmax and the loop's corner |
| embedding table | (0, 1091, 523, 79) | its lanes reach region 0's heads through region 0's south half |

* **The snake runs by columns** from the region above the table: 0 -> 1 north, 1 -> 2 east, 2 -> 3 south, and
  region 3 -> the head east. Every hand-off crosses one shared edge, and the last one crosses no other region
  (`gen/wafer.py --embed`).
* One idle column (x 348) and one idle row (y 545) separate the regions; every other PE is idle.
* `gen/floorplan.py`'s `v2` floorplan is the earlier layout of the same regions, with the snake by rows from the
  top-left region and the 79 spare rows below the regions. The release puts the embedding table in those rows.

## 2. What must be resident

| Data | First-pass estimate | As built |
|---|---|---|
| 64 layers, FP8 | 25.0 GB in the cells of 4 regions | 25.8 GB, 6.45 GB per region |
| vocabulary head (248,320 x 5,120 BF16) | 2.54 GB | 2.54 GB in the east strip |
| token embedding (same shape, one row read per token) | 2.54 GB | 1.77 GB, packed losslessly ([architecture §5](architecture.md#5-the-embedding-table)) |
| MTP layer | 0.6 GB | not in the release ([mtp.md](mtp.md)) |
| KV cache, 16 attention layers | 64 KB per position in bf16 | FP8 with a power-of-two scale per 32 dimensions, 18,496 positions ([architecture §7](architecture.md#7-the-paged-fp8-kv-cache)) |
| GDN recurrent state | 0.15 GB | 151 MB, in the state PEs |

## 3. Fitting it: cell memory was the binding constraint

The first pass did not fit. Next to the regions, the strips left over could not hold the vocabulary head, the
embedding and the MTP layer at once, and a cell holding its tiles of all 16 layers came out above 48 KB once a 4 KB
stack allowance was counted. The whole-wafer accounting gave about 45.8 GB against 43.9 GB. The weights (25 GB) did
not break it; the per-PE overhead did (runtime, code, buffers and stack, about 14 KB per PE).

What closed the gap:

* **The cell stack is below 512 B**, not 4 KB: with the cell's data filling all but 512 B, a reduced region still
  ran bit-exact in the simulator. That is 3.5 KB per PE, about 3.1 GB on the wafer, and with decode scratch in
  chunks it brought the accounting to about 42.0 GB of 43.9 GB. (The release's link check keeps at least 512 B of
  stack on every program; [developer guide §4](developer-guide.md#4-the-link-check).)
* **A compact region**: no helper column, and the KV cache in the 9 columns east of each region's attention band,
  which made a region 348 x 545.
* **The vocabulary head as one rectangle** in the east strip, the embedding packed losslessly into its own strip
  below the regions, and the KV cache in FP8.
* Later, **memcpy-free cells**, which give every cell 2,896 B more ([context-max.md](context-max.md) §6).

## 4. The context target

The first plan aimed at 128K positions (the official serving maximum is 131,072), with FP8 KV, position counters of
at least 17 bits, and RoPE angles computed in the reference's f32 order so that long-context positions round as the
reference does. 128K does not fit next to an on-wafer vocabulary head ([memory-budget.md](memory-budget.md) §1). The
release holds 18,496 positions with every KV page beside its attention band; the larger-context designs reach about
44K ([context-max.md](context-max.md), [future work](future-work.md#longer-context-about-44k-positions)).

## 5. Floorplan v3 (not in this release)

v3 moves the spare rows into three strips of KV pages, above, between and below the region rows (20 / 40 / 20 rows,
or 20 / 44 / 16 in `v3-b16`), keeps the head in the east strip, gives the MTP layer a rectangle in the middle strip,
and places the embedding records in spare words of other PEs. Its production target is the placement
`v3p-final-b16` (`gen/floorplan.py`, `PRODUCTION`): 44,352 positions. See [context-max.md](context-max.md) §2 and
§11.
