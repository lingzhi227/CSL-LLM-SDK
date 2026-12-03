# On-fabric hand-off of h between regions

One f_run launch drives a pass through all regions of a wafer program: region r's heads send
their final h to region r + 1's heads over the fabric, and those heads start their pass when it
arrives. The host writes h into region 0's heads and reads it from the last region's heads.
This replaces the host-mediated test configuration ([host.md](host.md): ~2.4 ms of host latency
per region per position), which stays available as the default mode of gen/wafer.py. The
overview is [architecture, section 3](architecture.md#3-hand-offs-between-regions).

```
python3 gen/mlp.py --W 16 --H 34 --gdn gmgm --out DIR
python3 gen/wafer.py --region DIR --cols 2 --rows 2 --out WDIR --handoff [--lanes K] [--ring] --compile
cs_python tests/test_region_gdn.py --plan WDIR/plan.json --passes 3     # bit-exact vs the chained reference
```

| File | Role |
|---|---|
| `gen/handoff.py` | plans the lanes of every hand-off, places and walks the routes, checks them against every region route (GDN state blocks included), emits the heads' roles and the route loops |
| `gen/wafer.py --handoff` | snake placement, every-launch run control, the plan in the layout and in plan.json (`wafer.handoff`) |
| `csl/lib/handoff.csl` | head side: pack / send / forward, receive / forward / keep / unpack, input-queue rebinding |
| `csl/mlp/head.csl` | start on arrival, hand h on at the pass end, hand-off stats |
| `framework/csl/lib/runctl.csl` | launch turns: gated (host-mediated) or every launch (hand-off) |
| `host/wafer_device.py` | `wafer_pass` (h2d region 0, one launch, d2h last region); `arm()` uploads the hand-off counts |
| `gen/mlp.py` | hand-off colors, head queues / tasks (`ho_res`), the `RG` / `ho_role` hooks |
| `gen/handoff.py HeadTarget`, `gen/wafer.py --head` | the last region -> vocabulary head hand-off (§Last region -> vocabulary head) |

## Placement

Regions are placed in a snake, in layer order: row k // cols, left to right in even rows and
right to left in odd rows (2 x 2: 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left), with
GAP = 1 idle column / row between them. Every hand-off crosses one region edge: 0 -> 1 east,
1 -> 2 south, 2 -> 3 west. With `--embed` (the closed token loop, as in the release) the snake
runs by columns instead (§Embedding table -> region 0).

## Lanes

A hand-off is a set of lanes. A lane moves the packed h (16 * P bf16 values = W8 = 8 * P words
per head) of m source heads c_0 .. c_{m-1} to m sink heads e_0 .. e_{m-1}, c_k's words to e_k:

```
merge chain  c_0 -> c_1 -> .. -> c_{m-1}    c_k sends its own W8 words, then forwards the
                                             k * W8 words from c_{k-1} ("own first")
travel       c_{m-1} ~~~~~~~~~~> e_0         routers only; stream = [c_{m-1}, .., c_1, c_0]
peel chain   e_0 -> e_1 -> .. -> e_{m-1}     e_k forwards the first (m-1-k) * W8 words, keeps
                                             the last W8 (= c_k's); its pass starts then
```

Own-first merging lets every head inject at once; forward-first-then-keep peeling delivers
e_{m-1}'s words first and e_0's last. A forwarding stage (async fabin -> fabout through the CE)
costs ~15 cycles on CS-3, more than a head's 8 words take on a link (9 cycles), so a chain is
latency bound at ~15 cycles per head (measured below): the lever is the number of lanes.

Plans (gen/handoff.py `plan_handoff`):

* **vertical** (stacked regions): one lane per head column, m = 1, straight down / up the
  column through cells, the gap row and the next region's cells (320 disjoint columns).
* **horizontal**: each run of heads (edge roots: the whole head row; centre roots: each half
  of it) is cut into K contiguous lanes (`--lanes K`, default 3), all chained in the hand-off's
  direction. The head-row hops go first (colors `handoff.row`, alternating); then every travel
  hop takes the first route that fits of: along the head row, then 1, 2, .. rows above / below
  it (west half above first), each with the first color that no region route and no placed
  hand-off route uses on any of its PEs and whose links no placed hop uses. So no directed link
  carries two lanes (`stats.shared_links = 0`), and lanes that must cross use two colors.

Full size (320 x 544 centre region, 16 x gm, 2 x 2): K = 3 gives 6 lanes of 53-54 heads per
horizontal hand-off, travel <= 293 hops, depth <= 3 rows, colors {7, 8, 12, 16, 17}.
Static plans for other K (`plan_handoff`, estimate 15 cycles per head + 2.33 per travel hop +
150): K = 2: 80 heads / 264 hops, ~1.97k cycles; K = 3: ~1.64k; K = 4: depth 25, ~1.57k;
K = 6: ~1.42k; K = 8: no room. A single row would move 2,560 words (5,120 unpacked) through
the one link at the region edge and chain 320 heads (~5k cycles).

## Last region -> vocabulary head (`gen/wafer.py --head`)

With `--head DIR` (a gen/lmhead.py build), one more hand-off moves the last region's final h to the
vocabulary head ([lmhead.md](lmhead.md) §7). Its sinks are different:
* The head's 57 column heads hold K = 90 values each (the last one 80), not 16.
* They sit east of the regions (x = 697–754 at full size, head row y = 583), not on a region's head
  row.

`gen/handoff.py HeadTarget` plans it after every region hand-off, so the region hand-offs are the
same as without it.

**Lanes.**
* A lane covers lane_units × lcm(16, K) values of h: whole source heads and whole head columns. At
  K = 90 that is 720 values, i.e. 45 source heads to 8 columns. Full size has 8 lanes: 7 of
  45 → 8, and one of 5 → 1 (the 80-value column).
* The merge chain runs from the lane's **highest** source head down to its lowest (the exit), so the
  stream leaves the exit as h in ascending order (own-first merging reverses the chain order).
* Each head column keeps one contiguous run of words:
  * the entry e_0 is the lane's highest column;
  * e_k forwards the words of the lower columns first (run-time count = Σ kept words of the columns
    after it, in the head's `wt` after its norm gain);
  * then it keeps its own K/2 words (fewer in the last column).
* The head's receive role is csl/lib/handoff.csl unchanged (W8 = the kept words; `received()`
  unpacks them), on an input queue of its own.
* The source side is the region heads' normal send role (`ho.send`, merge counts).

**Travel.** The planner tries these rows, in order:
* rows near the source head row (y = 818 ± d at full size; each candidate has a vertical leg at both
  ends);
* then the free rows below the regions (y ≥ 1091).

Each candidate gets the first color that is free on every PE of the path (region routes, head routes,
placed hand-offs) and whose links no hop uses yet. gen/wafer.py passes every row no region occupies
as the free rows, nearest first. At full size with the row snake, 7 lanes run through region 2 on
colors 9, 12, 13, 16 and 17:
* default placement: rows 811–813 and 843–846, with the 5-head lane on row 1,091; travel 746–1,192 hops;
* `--floorplan v3` (region rows at y = 20 and 605; [floorplan.md](floorplan.md)): rows 870–872 and
  902–905, with the 5-head lane on row 1,150; travel 805–1,251 hops.

**Order.** The lanes are placed west to east. If one finds no route, all of them are placed again,
east to west. Each later lane then starts at a head that no earlier lane's travel crosses, and it nests
outside the earlier ones. The column snake of the closed loop (`--embed`) needs this on the
paged-KV region: there, region 3's heads take the 2 → 3 lanes on V, and a first lane on L along the head
row leaves the later exits no free color. The row-snake wafers (default placement and v3) plan west
to east, so their output is unchanged.

**Shared links.** The head lanes' merge hops run west along region 3's head row, where the 2 → 3 peel
hops also run west. So 307 directed links carry two hops (`stats.shared_links`). They carry them at
different times: the 2 → 3 hand-off ends before region 3's pass starts, and the merge starts after it
ends. `max_link_words` adds both.

**Estimate** with the fit below (12.3 cycles per head of a lane, 2.33 per hop, 177 fixed), plus the
peel of 8 columns: ~0.55k + ~2.2k (940 hops) + ~0.2k + ~0.2k ≈ **3.1k cycles** for the longest lane.
That is ~0.25 % of a P = 1 pass. Shorter travel (rows with a free color closer to y = 583) and more
lanes are the levers.

Measured on CS-3 (last pass of sunny_morning, full size, row snake; [lmhead.md](lmhead.md) §7):
* entry head, same PE (first word → own words in): 814–866 cycles on the 45-head lanes, 190 on the
  5-head lane;
* sync tail (last head-column start − last region-3 send start): 893 (default placement, run
  `wafer4h-sunny-hw-002`) and 930 (`--floorplan v3`, run `wafer4h-v3-sunny-hw-002`). These are
  cross-PE between PEs 350–750 columns apart, so they are biased by the launch skew;
* the whole pass, region 0 f_run → token: 1,397,838 and 1,401,347 cycles.

The region hand-offs of those passes have sync tails E 697, S 2,459, W 2,338 (default placement) and
E 698, S 2,647, W 2,364 (v3).

## Embedding table -> region 0 (`gen/wafer.py --embed`, the closed token loop)

With `--embed DIR` (a gen/embed.py build), gen/handoff.py `EmbedSource` plans two more routes, last,
so the region hand-offs and the head lanes are the same as without them ([lmhead.md](lmhead.md) §7,
item 5; [embedding.md](embedding.md)):
* **Lanes**: one straight lane per region-0 head column, from the table's lane top (it sends NORTH)
  to region 0's head; m = 1, as for a vertical hand-off. Region 0's heads get the receive role with
  `start` (their pass starts on arrival). Each lane takes the first of V, L and the rest that is free
  on every PE of its column. Links may be shared, since the lanes run at a pass's start and the
  hand-offs later. The table then sends each slice on its lane's color.
* **Token route**: the head's corner → the table's entry (into it from the NORTH), on TOK (fixed by
  the caller). It is the shortest polyline over rows and columns no region occupies on which TOK is
  free.

The snake runs by columns with `--embed` (region 0 bottom-left, just north of the table): 0 → 1 north,
1 → 2 east, 2 → 3 south, 3 → head east. With the row snake, the lanes would cross region 3's 2 → 3
travel rows and the head lanes, and one column had no free color. Full size: 320 lanes on L = 16
(273 hops each), and a 961-hop token route (see [lmhead.md](lmhead.md) §7 for the run).

## Colors, queues, microthreads

| Use | Colors (gen/mlp.py) | Where |
|---|---|---|
| head-row hops (merge, peel, along-row travel) | `handoff.row` = 7, 8 (scope head row), else the first free color | heads, norm root, band area row YH, gap |
| off-row travel | `handoff` L = 16 preferred, else the first free color on the path | cells, row end, band area rows, gap |
| vertical hand-off | `handoff` V = 17 preferred | head columns: cells, gap row |

`handoff` (2 colors) is reserved on every region PE outside the GDN band (the band allocates on
its own and may use them: at 16 x 136 centre it takes 16), `handoff.row` is a head-row scoped
allocation (the GDN band never routes on row YH). The attention region must keep `handoff` free
as well, or gen/handoff.py falls back to other free colors (it checks every PE of every route).

Heads use all six input queues (B.reduce 2, norm 1-2, norm factor 1, quantization chain and
scale 2) except at group / segment ends. The hand-off therefore borrows the **norm factor
multicast's input queue** (exact norm) and rebinds it at run time
(`<tile_config>.input_queue_config.encode_input_queue`, the SDK's queue-reuse mechanism) while
that collective is idle; heads with a free queue get their own. Causality keeps the rebinding
safe: upstream hand-off data can arrive only after every head's last norm of the pass (a
residual of the last block needs every head's A packet, which needs its norm factor), so a
sending head binds the queue to the merge-input color at its last norm; a receiving head binds
it to the arrival color when it re-arms and restores it when its words are in, before its pass
starts (the next norm factor needs this head's own norm partial). Two output queues of their
own (`ho.send`, `ho.fwd`); the A multicast's microthread (idle whenever a hand-off runs); four
local tasks.

Counts (words to forward) differ per head, so they are run-time values, uploaded by
`WaferDevice.arm()` before f_init into the heads' `weights` symbol (heads hold no weights; a
new exported symbol would grow every PE program, ~4-12 B of memcpy code, and the cells are at
their memory limit): heads with equal colors share one program (a comptime count would make
every head its own ELF).

## Run control

`framework/csl/lib/runctl.csl` stays the one owner of the unblock protocol (one cmd-stream unblock per
launch on every PE, whichever of pass end and launch comes second). Its parameters are launch
turns: gated mode (default) NR = regions, R = region; hand-off mode NR = 1, R = 0 on every PE
(gen/wafer.py keeps the region layout's `const NR: u16 = 1; const R: u16 = 0;` and loops the
regions with `RG`). In hand-off mode:

* region 0's heads start on f_run; the heads of region r > 0 start when their words are in
  (`ho_received`); every other PE starts on its data, as in a single region;
* a sending head ends its pass (re-arm, then cmd-stream unblock) only when its part of the send
  is done, so the next h2d into x can never overtake a send; a receiving head arms its next
  receive at its pass end;
* the host's d2h from the last region's heads therefore waits for the whole wafer pass.

Ring test (`--ring`): the last region also hands h back to region 0, whose heads only time the
arrival (role `start = false`: x / y untouched, the next pass waits for that receive, which
shares the input queue and microthread with the pass). Region 0's heads then see a whole wafer
pass on their own TSC.

## Measurements

Head stats `ST_HO = 8 + L` (TSC of the head itself): +0 f_run arrived, +1 first word of the
stream at the lane entry, +2 own words in (= pass start of a receiving head), +3 send start
(= last residual), +4 send done. A PE's TSC is enabled at its f_init, so TSCs of different PEs
differ by the launch's arrival skew: one hand-off's cross-PE time (sync_tail = last sink in -
last source send start) is biased (+-~75 cycles east / west, ~+300 / -300 cycles south / north
at 16 x 136), but the biases cancel around a ring. The ring's same-PE total (region 0's heads:
send start -> ring arrival, minus the receiving regions' passes, arrival -> send start) matches
the sum of the four sync_tails within 1%.

Simulator (SDK 2.10.1): 2 x 1 of 16 x 34 gmgm, one 16-head lane, 2 passes:
bit-exact (every region's final h at both passes, region 0's intermediates, GDN state);
hand-off 0 -> 1 sync_tail 307 cycles (span 367). 3.99M simulated cycles in 3.7 h, almost all of
it the uploads (~1.7M wavelets per region through one memcpy channel) before f_init.

CS-3 (tests/test_region_gdn.py, 3 passes unless noted; every run bit-exact against the chained
reference: every region's final h at every pass, region 0's block intermediates, GDN state):

| Wafer | Lanes | Hand-offs (cycles; sync_tail unless ring) |
|---|---|---|
| 2 x 2 of 16 x 34 gmgm (edge) | 2 of 8 heads, travel 32 | E 291, S (36 hops) 341, W 447 |
| same | 1 of 16 heads, travel 20 (head row) | E 321, S 307, W 486 |
| 2 x 1 of 16 x 34, `--ring` | 2 of 8 heads, travel 32 (E and W on one head row: other colors) | ring: E + W 685 (same-PE) = 249 + 416 |
| 2 x 2 of 16 x 136 gmgm (centre) | 4 of 4 heads, travel 38 | E 275, S (138 hops) 785, W 431 |
| same, `--ring` | same + N | ring (same-PE): 4 hand-offs 1,550 = E 236 + S 749 + W 394 + N 159 (1,538) |
| 2 x 1 of 128 x 34 (edge), 2 passes | 1 of 128 heads, travel 20 | E 1,479 |
| same | 4 of 32 heads, travel 124 | E 523 |
| same, `--ring` | 1 of 128 heads | ring: E + W 3,594 (same-PE) |
| same, `--ring` | 2 of 64 heads, travel 88 | ring: E + W 2,326 (same-PE) |
| 2 x 1 of 320 x 34 (edge, the full 320 heads), `--ring`, 2 passes | 3 of 106-107 heads, travel 239 / 285 | ring: E + W 4,133 (same-PE) |
| 2 x 2 of 16 x 34, host-mediated (regression) | - | bit-exact |

Unbiased per hand-off (ring halves; E/W and S/N biases cancel): horizontal 315 cycles
(4 heads per lane, 38-hop travel), 342 (8 heads, 32 hops), 1,163 (64 heads, 88 hops), 1,797 (128 heads, 20 hops),
2,066 (107 heads, 239 / 285 hops);
vertical 454 (138 hops).
Fit (on the 4- and 128-head points; model vs measured: 64 heads 1,169 / 1,163, 107 heads 2,100 / 2,066):
T_horizontal ~ 12.3 * m + 2.33 * travel hops + 177, T_vertical ~ 2.33 * hops + 132
(chain stage ~12 cycles per head: the CE forward; 2.33 cycles per hop: the CS-3 long-row
figure of the hardware probes).

Full size, projected with the fit (2 x 2 of 320 x 544 centre, K = 3: m = 54, travel <= 293):
horizontal ~1.52k cycles, vertical (546 hops) ~1.40k cycles: ~4.4k cycles = ~6 us of hand-offs
per token for the 2 x 2 wafer (host-mediated: ~2.4 ms per region). K = 2: ~1.78k, K = 1: ~2.57k
horizontal.

Memory (`framework/tools/elf_inventory.py`, 48 KB application SRAM): the hand-off adds nothing to non-head
programs (the counts ride in the heads' `weights` symbol) and ~1.5 KB to a head with roles
(16 x 34 region with 32 blocks, 2 x 2 hand-off wafer: heads end at 16,656 B, 32.5 KB free).
Full size (320 x 544 centre, 16 x gm, `--fabric 762,1172`): the region links and every program
keeps >= 800 B of stack (cells end at 48,352 B, region_vz 47,632, heads 15,392 B with the stub
role). The 2 x 2 full-size hand-off wafer (K = 3: 6 lanes of 53-54 heads per horizontal
hand-off, travel <= 293 hops, 181k hand-off routes, no shared links, 677 x 1091 PEs) compiles
in 75 min and fits: 240 head programs end at <= 16,720 B (32.4 KB free), every other program
as in the region (>= 800 B of stack).

Fixed costs at the receiving lane entry (~120-140 cycles: probe word, forward -> keep, input
queue restore, unpack, three task activations) and at the sender (pack + send, ~60) dominate
small lanes; the chain stage dominates large ones.

Two speed-ups are not built: a two-level merge (segment chains into leaders, ~2 sqrt(m) stages,
like B.reduce's tree) would make the 54-head lanes bandwidth bound (~430 words at 1.125 cycles)
and take the horizontal hand-off to ~1.1k; skipping pack / unpack for vertical hand-offs (16
words instead of 8, no unpack) would save ~60 cycles there.
