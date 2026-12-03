# Collectives: multicast, chain and two-level tree reduction

The line latencies of §4–§6 were measured in the SDK 2.10.1 simulator (`--arch=wse3`),
and every test sum is exact against numpy. The CS-3 numbers of §6–§7 are projections
from the constants of separate hardware probes (hop and chain-stage latency). §8, §10
and §11 add CS-3 measurements of the MLP region built on these collectives, and
§9–§14 record how the region grew from the MLP slice to GDN and attention layers.

| File | Contents |
|---|---|
| `gen/collectives.py` | route and parameter generators, `ColorRegistry`, `PEResources`, static verifier, cost model |
| `framework/csl/lib/collectives.csl` | PE side: multicast `send`/`arm`, reduction `start`, completion task |

The test driver, its PE programs (`coll_test_pe.csl`, `phase_pe.csl`), the simulator
drivers and the fit script `fit_costs.py` are component tests of the development tree
(not in this release).

## 1. Structure

A phase works on a region of W×H PEs. Every collective is one 1-D pattern
(a `LineCollective`) repeated on every row (axis `x`) or every column (axis `y`).
Its routes depend only on the offset along that axis.

**Multicast** (one color). The root has `rx=RAMP` and sends `tx` toward one or both
ends. Every other PE has `rx` = the side facing the root and `tx={RAMP, onward}`,
except the last PE, which has `tx=RAMP`. Routers copy the stream, and the CE only
runs one async `@mov32` receive. A centre root has `tx={NORTH, SOUTH}` and still
uses one color, because each PE receives from only one direction.

**Chain reduction** (two colors, checkerboard). Let u be the distance from the root.
PE u sends on `seg[u%2]` and receives on `seg[(u+1)%2]`. Each PE runs one
`@fadds(out_fabric, y, in_fabric)` (receive-add-forward). The farthest PE runs
`@fmovs(out, y)`, and the root runs `@fadds(y, y, in)`.

**Two-level tree** with segment length S (four colors). Leaders sit at
u = 0, S, 2S, …, and the root is leader 0.

```
 far end                                                          root (row end / column head)
 u=11 10   9   8 | 7   6   5   4 | 3   2   1   0          S = 4
  s → s → s → L2 | s → s → s → L1 | s → s → s → R        seg colors: chains inside a segment
              L2 ═══════════════ L1 ═══════════════ R     lead colors: leader chain; non-leaders
                                                          pass it through their routers (rx=up, tx=down)
```

A leader first runs phase 1, `y += seg_in`, to collect its segment's sum. It then
runs phase 2, `out = y + lead_in`, which is one receive-add-forward stage of the
leader chain. The segment chains all run in parallel. The leader chain pays one CE
stage per leader plus S wire hops. The far segment may be shorter than S.

**Two-armed root** (`root=` inside the line). Each arm is its own chain or tree,
with its leaders at u = 1, 1+S, …. The root takes one stream per arm: phase 1 adds
the low arm and phase 2 adds the high arm. The second arm uses swapped color parity,
so the root receives the two arms on different colors.

`verify(coll)` walks the generated routes wavelet by wavelet. It checks that every
stream lands on exactly one CE that expects that color, and that the root adds every
PE's vector exactly once (multicast: every PE receives exactly once). It passes for
all lines with N ≤ 40, every S, and edge, centre and off-centre roots (7,156 configurations).

## 2. API

### Generator (`gen/collectives.py`, plain python, no numpy)

```python
reg, res = ColorRegistry(), PEResources()            # one registry per program; one PEResources per PE program
R = Region(x0, y0, 320, 544)
a_mc = column_multicast(R, reg, 9, "A.mcast")                 # (a) head = top row
a_mc_c = centre_column_multicast(R, reg, 9, "A.mcast_c")      # (b) head = middle row
a_rd = row_reduce(R, reg, 64, segment="auto", name="A.reduce")      # (c) to the east column; None = chain
b_mc = row_multicast(R, reg, 17, "B.mcast")                   # (e) from the east column, westward
b_rd = column_reduce(R, reg, 16, segment="auto", name="B.reduce")   # (d) to the head row; root=H//2 = centre
for c in (a_mc, a_rd, b_mc, b_rd):
    verify(c)
c.pe(x, y).routes      # {color: Route(rx, tx)} for that PE
c.pe(x, y).cfg         # struct for collectives.csl (csl_struct(...) renders it)
c.info                 # segment, leaders, predicted cycles
row_reduce(..., root=160, root_owns=False)   # two-armed root; a root with no partial of its own
row_reduce(..., skip=[XH]), row_multicast(..., skip=[XH])   # pass-through PEs inside the line (role "pass")
reduction_feeds(c)     # reduce graph {receiver: {"acc": sender, "fwd": sender}} (used by ref/ for exact order)
csl_routes_loop(c)     # layout code: one loop over the orthogonal axis (W or H blocks of a few lines)
csl_color_configs(x, y, merge_routes(...))   # explicit per-PE lines; merge_routes rejects a color used twice
multicast_resources(res, "A.mcast"), reduce_resources(res, "A.reduce")   # queue/ut/task structs
best_segment(N, n, model, centre=False), segment_closed_form(N, model), SIM, CS3   # cost model
```

`ColorRegistry.alloc(name, count, switchable=False)` hands out colors 0–19 by name.
Colors 20–23 belong to memcpy. Static-route collectives take the non-switch-capable
colors (10, 11, 14, 15, 18, 19) first and leave the switch-capable ones (0–9, 12, 13,
16, 17) for generators that need switches. Asking for a name twice, or asking for more
colors than are free, raises an error. `PEResources` hands out input and output queues
2–7, microthreads 2–7 and local task IDs 8–23, 25 and 26 by name. Memcpy owns queues
0–1 and tasks 24, 27, 28 and 30. Task 29 is teardown.

### PE side (`framework/csl/lib/collectives.csl`)

Import one instance per collective the PE takes part in. Either use a relative path
(`@import_module("../lib/collectives.csl", ...)`, as `csl/mlp/` does), or compile with
`--import-path=<this repository>/csl/lib` (plus `CSL_IMPORT_PATH=<same>` for the container)
and import `<collectives>`:

```csl
param a_rd; param a_rd_res;                              // from the generator
const ard = @import_module("<collectives>", .{ .cfg = a_rd, .res = a_rd_res });
task a_rd_done() void { ... }                            // this PE's part is done
comptime { @bind_local_task(a_rd_done, @get_local_task_id(a_rd_res.done)); }
...
ard.start(&partials);      // reduce: begin this PE's part of y[0..n)
amc.arm(&block);           // multicast receiver: one async receive of n words
amc.send(&block);          // multicast root
```

* `cfg` is per PE. Multicast: `.n`, `.send`, `.recv`, `.c`. Reduce: `.n`,
  `.acc/.c_acc` (phase-1 input), `.fwd/.c_fwd` (phase-2 input), `.out/.c_out`, and an
  optional `.own` (root only; `false` = the root holds no partial and moves its first
  input into y). Fields of the other kind are never analysed.
* `res` is per PE program. Multicast: `.iq .oq .ut .done`. Reduce:
  `.iq_acc .iq_fwd .oq .ut .done .step`. The module binds every queue it uses to its
  color, with `@initialize_queue` on input and output queues. It also binds its
  internal `step` task. The caller binds `done`.
* Completion: `res.done` is activated when this PE's part is complete. For the
  multicast root, that means the last word has been sent. For a receiver, all words
  are in the buffer. For a reduce non-root, its contribution has been forwarded and
  y can be reused. For the reduce root, y holds the sum. The cmd-stream fence stays
  with the caller: call `unblock_cmd_stream()` only after `done`.
* Data that arrives before `start`/`arm` waits in the queue and back-pressures the
  line. Nothing is lost, but the wait adds to the latency.
* WSE-3 allows only one `fabin` operand per DSD op, which is why a leader needs
  two phases (checked: `cslc` rejects `@fadds(out, in1, in2)`).

## 3. Colors, queues and tasks

| Collective | Colors | Per-PE queues / ut / tasks |
|---|---|---|
| multicast (edge or centre root) | 1 | receiver: 1 iq; root: 1 oq; 1 ut; `done` |
| chain reduce | 2 | ≤ 1 iq (`fwd`) + 1 oq; 1 ut; `done` |
| tree reduce | 4 (2 segment + 2 leader) | leaders/root: 2 iq (`acc`, `fwd`); 1 oq; 1 ut; `done`, `step` |

Production allocation for 320×544 (`python3 gen/collectives.py`):
A.mcast 10, A.reduce seg 11/14 and lead 15/18, B.mcast 19, B.reduce seg 0/1 and
lead 2/3. That is 10 colors, and 4–9, 12, 13, 16 and 17 stay free. With both
orientations resident, a PE uses **all six user input queues** (2–7), four output
queues, four microthreads and six local tasks (checked by the 2-D test `phase10x14`, §4). Other kernels
need input queues too, so they have to share queues by runtime rebinding or by
reusing these colors through switch positions. This is the tightest resource.

**Scoped colors.** A color is router state, so users whose routes live on disjoint PE
sets can share it. `ColorRegistry.alloc(name, n, scope=Scope(name, rects))` reuses a
color only when every other holder's scope is disjoint from this one; an unscoped
allocation owns its colors on every PE. The guarantee rests on three checks:
* The registry checks that scopes are disjoint.
* `verify()` keeps every stream of a line on that line.
* The generator checks each applied line against its scope with
  `Scope.contains_region`. `gen/mlp.py` also builds the whole route map and rejects
  any PE with a color configured twice.

The MLP region uses these scopes:

| scope | collectives |
|---|---|
| cell columns, x ≠ XR | A.mcast, B.reduce |
| cell rows, y ≠ YH | A.reduce, B.mcast |
| head row | RMSNorm allreduce, head quantization chain |
| row-end column | row-end quantization chain |
| row-end + helper columns, y ≠ YH (`--split`) | row end ↔ helper link (§11) |

The head row reuses the cell-row colors and the row-end column reuses the cell-column
colors. With trees everywhere the region needs **13 colors** instead of 21 (chain: 11).

## 4. Measurement method

* Each test layout holds 10–11 parallel *lanes*. A lane is one 1×N row or N×1
  column running one configuration. All lanes run at the same time and never
  interact, because they are disjoint lines.
* Reduce lanes: on `f_reduce`, the root arms its own part, stamps t0 and multicasts
  one "go" wavelet down the lane on a test color. Each PE starts its part when the
  go arrives. The root's TSC gives `raw = done − t0`. The go broadcast's own latency
  to the far PE comes from a separate go/echo round trip (`f_go`):
  `go = (RTT − far-PE turnaround)/2`. The turnaround is measured on the far PE's own
  TSC. The reported number is **cycles = raw − go**, which is the time from the
  last PE's start (the far end) to the root holding the sum.
* Per-PE TSCs carry offsets of up to ~20 cycles, so cross-PE TSC differences are
  only a cross-check. For example, the "one-way" go measured across PEs was 72
  cycles on rows and 53 on columns, while the round trips were identical. The
  metric above uses only same-PE differences.
* Multicast lanes: on `f_mcast`, receivers zero their buffer and arm. The root
  fills its block, stamps t0 and streams it. The far PE acks before it runs its
  test-only word check. **ack** = root-measured cycles to the ack. **delivery** =
  ack − far turnaround − the one-way return latency (measured on the same layout's
  go/echo).
* There are no host barriers between launches. A whole-rectangle d2h costs tens of
  thousands of simulated cycles on tall layouts, and barriers made `col544`
  impractical. Instead, the root waits `6000 + 10·(W+H)` cycles after its own
  launch before t0. That is longer than the launch skew across the layout (the
  TSC offsets show about 2 cycles per PE) plus the fill loop. A PE whose go arrives
  before its own launch holds it, starts late and counts a *late start*. Every
  reported test has zero late starts.
* Values: y[i] = (((37x + 101y + 11i) & 1023) − 512)/4. Every partial sum is a
  multiple of 1/4 with magnitude below 2^17, so every f32 sum is exact in any order.
  The root's vector must equal the float64 numpy sum bit for bit. Multicast words
  are a known pattern; every receiver checks all its words, and the host re-reads
  the far PE's words. Every lane runs twice, and both runs give identical cycles.

The tests (development tree): the smoke tests are `row12`/`col12`, the lane layouts
give the tables of §5, and `phase10x14` runs one A phase plus one B phase in 2-D with
all four collectives on every PE.

## 5. Measured latencies (simulator, cycles)

Reductions: time from the far end's start to the root holding the sum. Edge root.
The tree is listed at S*/2, S* and 2·S*. Every sum is exact.

| line | N | n | chain | tree: S → cycles | tree vs chain |
|---|---:|---:|---:|---|---:|
| row | 32 | 16 | 336 | 7 → 200 | 1.67× |
| row | 32 | 64 | 384 | 3 → 326, **7 → 298**, 14 → 348 | 1.29× |
| row | 32 | 256 | 576 | 6 → 688 | 0.84× (chain wins) |
| row | 160 | 16 | 1,488 | 15 → 540 | 2.75× |
| row | 160 | 64 | 1,536 | 7 → 694, **15 → 638**, 30 → 728 | 2.41× |
| row | 160 | 256 | 1,728 | 15 → 1,022 | 1.69× |
| row | 320 | 16 | 2,928 | 18 → 938 | 3.12× |
| row | **320** | **64** | **2,976** | 9 → 1,100, **18 → 1,034**, 36 → 1,098 | **2.88×** |
| row | 320 | 256 | 3,168 | 18 → 1,418 | 2.23× |
| column | 64 | 16 | 624 | 5 → 320, **11 → 306**, 22 → 362 | 2.03× |
| column | 64 | 64 | 672 | 11 → 404 | 1.66× |
| column | 272 | 16 | 2,496 | 10 → 882, **20 → 802**, 40 → 890 | 3.11× |
| column | 272 | 64 | 2,544 | 20 → 898 | 2.83× |
| column | **544** | **16** | **4,944** | 12 → 1,556, **25 → 1,448**, 50 → 1,546 | **3.41×** |
| column | 544 | 64 | 4,992 | 25 → 1,546 | 3.23× |
| column, centre root | 64 / 272 / 544 | 16 | — | 7 → 246 / 14 → 530 / **20 → 848** | 544: 1.71× vs edge tree |

Multicast: **delivery** is the time from the root's first send to the far PE holding
all words. **ack** is the root-measured round trip to the far PE's acknowledgement,
which is the requested "time to the last PE's acknowledgement".

| line | far distance | 9 words: delivery / ack | 17 words: delivery / ack |
|---|---:|---:|---:|
| row from east end, 32 / 160 / 320 | 31 / 159 / 319 | 110 / 233, 366 / 745, 686 / 1,385 | 120 / 220, 376 / 732, 696 / 1,372 |
| column from head, 64 / 272 | 63 / 271 | 174 / 361, 590 / 1,193 | 184 / 348, 600 / 1,180 |
| **column from head, 544** | 543 | 1,134 / 2,281 | **1,144 / 2,268** |
| column from centre, 64 / 272 / 544 | 32 / 136 / 272 | 112, 320, 592 | 122, 330, 602 |

At the far PE, the ack's send happens 10 cycles after its receive completes for
17 words, and 33 cycles after for 9 words. This is reproducible, measured on that
PE's own TSC and subtracted. The cause was not investigated.

## 6. Fitted cost formula

Least-squares fit over all 63 lanes (`fit_costs.py`, development tree). The worst error is 5.1% and
most lanes are within 2%. These constants are `gen/collectives.py` `SIM`:

```
single wavelet, one way   go(D)        = 27.5 + 2.0·D
chain                     chain(N, n)  = 40.5 + 9.0·(N−1) + 1.0·n          (stage 9.0 = 2.0 hop + 7.0 CE)
two-level tree            tree(N, n, S) = exact leader recursion (CostModel.tree), ≈
                                         52 + 9.0·(S−1) + (⌈N/S⌉−1)·(7.0 + 2.0·S) + 2.0·n
                          optimum      S* = √(N · lead / (stage − hop)) = √(N · 7.0/7.0) = √N
                                       tree*(N, n) ≈ 2.0·N + 14·√N + 2·n + 36
centre root (2 arms)      CostModel.centre: two arms of N/2, + one leader stage + n
multicast                 mcast(D, w)  = 37.3 + 2.0·D + 1.25·w
```

The tree pays the vector length twice, once in the segment phase and once on the
leader chain. For long vectors on short lines the chain therefore wins (row32,
n=256). `best_segment` handles that case and returns N. The optimum is flat: S*/2 and
2·S* cost 5–8% more.

**CS-3 projection** (`CS3`): hop 2.33 (long-row average) and chain stage 12.35. The
stage comes from the hardware chain probe, whose per-PE slope is 14.69 = go hop 2.33
+ stage. Leader CE part 10.0, streams 1.125 cycles/element, multicast 1.41
cycles/word; the fixed parts are the simulator's. The simulator models the chain
stage about 3.3 cycles too cheap (9.0 vs 12.35). The leader stage and the fixed parts
have not been measured on hardware.

## 7. Recommendations for 320×544

| piece | sim | CS-3 projection | choice |
|---|---:|---:|---|
| A row reduce n=64 to the east end | chain 2,976 → **tree 1,028** | 4,052 → **1,247** | tree, S = 18 (= √320) |
| A row reduce n=64 to a mid-row root | tree 719 | 868 | S = 15 |
| B column reduce n=16 to the head | chain 4,944 → **tree 1,447** | 6,765 → **1,760** | tree, S = 25 (≈ √544) |
| B column reduce n=16 to a mid-column root | tree 851 | 1,040 | S = 20 (CS-3: 23) |
| A column multicast 9 words, head / centre | 1,135 / 593 | 1,315 / 684 | centre if the layout allows |
| B row multicast 17 words, east end / mid-row | 697 / 379 | 804 / 434 | |

1. **Use the two-level tree for every reduction**, with S = round(√N_arm), the line
   length per arm. Use `best_segment` when n is large compared with N. The tree gives
   3.4× at 544 and 2.9× at 320.
2. **Put the roots in the middle** (head row at y = 272, row ends at x = 160):
   * The A phase (column multicast, then row reduce of the last row) drops from
     2,163 to 1,312 cycles (CS-3 2,562 → 1,552).
   * The B phase drops from 2,144 to 1,230 (CS-3 2,564 → 1,474).
   * That is about 40% per phase. The generator and library support it with no
     extra colors. Two-armed roots take one stream per arm, and the second arm uses
     swapped color parity.
3. The budget is still tight. With centre roots, one phase is about 1.5k CS-3 cycles
   of communication before compute, so 64 layers × 5 phases ≈ 480k cycles per pass.
   That exceeds the original design target of 375k cycles per token (2,000 tok/s),
   which would also need MTP verification and overlapping consecutive phases. What
   remains is mostly wire (2–2.33 cycles/hop). Further cuts need shorter lines
   (smaller regions), not better trees.
4. Cheaper refinements, not built:
   * A chunked leader that overlaps its two phases, saving up to n cycles per tree.
   * A three-level tree: about 3·∛N·7 instead of 2·√N·7, which saves ~100 cycles
     at N=544 and needs 2 more colors.
5. **Resources.** Both orientations resident take all six user input queues, 10
   colors, 4 microthreads and 6 tasks per PE. Plan other kernels' fabric inputs
   around this: share colors through switch positions, or rebind queues at runtime.
6. The projection was later checked on the CS-3: a full-size MLP block with trees
   and centre roots (two-armed roots included) took 7,329 cycles against a predicted
   7.7k (§8).

## 8. Integration: the MLP slice (`csl/mlp/`, `gen/mlp.py`)

`gen/mlp.py` generates the slice layout from these generators: A.mcast (head → column,
9 words), A.reduce (64 gate/up partials → row end), B.mcast (row end → row, 17 words)
and B.reduce (16 down partials → head). Heads and row ends hold no partials, so both
reductions use `root_owns=False` (cfg `.own = false`: the root moves its first input
instead of adding). The 128-group max chains and scale multicasts stay custom: single
words with a max combine, sharing 3 colors between the head row and the row-end
column. The layout is O(W+H), with per-axis cfg arrays, route classes per offset and
loops: 199 lines and 47 KB at 320×544. The cells' tile kernels are unchanged. The
decode-ahead now runs in the reduction completion tasks, because a tree leader's
second phase is a task on the main thread. `ref/mlp_slice.engine_order` evaluates the
generated reduction graph in f32 (`line_sum`). The test checks the bf16 output and
block 0's f32 row and column sums bit for bit. The sums matter: bf16 hides the
order, with 60–70% of the f32 gate/up sums differing between chain and tree.

Simulator, `--iters 3`, steady cycles per block. Every run is exact at all three checks.

| W×H | chain, edge roots | tree, edge roots (S_A, S_B) | chain, centre roots | tree, centre roots |
|---|---:|---:|---:|---:|
| 16×8 | 5,022 | 5,060.5 (4, 3) | — | 5,109.5 (3, 2) |
| 32×16 | 5,300 | 5,175 (7, 6) | 5,165.5 | 5,187.5 (4, 3) |

At these sizes a block is ~4.5k cycles of compute and quantization. That part is
4,490–4,560 in all seven runs, once the modelled collectives are subtracted. Trees
only pay off on long lines. Full-size prediction = 4.53k (simulator) or 4.69k (CS-3,
×5,215/5,035 from the hardware 16×8 run) + the collectives model:

| 320×544 | collectives sim / CS-3 | block sim / CS-3 |
|---|---:|---:|
| chain, edge roots (the layout then running on CS-3) | 9,772 / 12,966 | ≈ 14.3k / 17.7k |
| tree, edge roots (S 18, 29) | 4,324 / 5,140 | ≈ 8.9k / 9.8k |
| tree, centre roots (S 15, 20) | 2,541 / 3,028 | ≈ 7.1k / 7.7k |

CS-3, 320×544, one block: chain 17,373 cycles (predicted 17.7k);
tree with centre roots 7,329 (predicted 7.7k, so the model is 5% high).

## 9. The multi-layer MLP region (the slice extended; same files)

The slice is now a region running L ≤ 16 blocks of Qwen3_5DecoderLayer's MLP half
(post_attention_layernorm, MLP, residual). Block b uses layer b.

* **Heads** (`head.csl`) own the residual stream h (bf16) and the norm gains 1 + w_l.
  Per block they run:
  1. RMSNorm: `n = bf16((h·r)·(1+w_l))`, with r from a head-row allreduce
     (`csl/lib/headnorm.csl`: halving-tree sum of squares, tree reduce to the norm
     root, f32 division, Newton rsqrt, broadcast).
  2. The 128-group max chain and quantize.
  3. The A multicast.
  4. After B: `h = bf16(h + bf16(sums))`.
* The group's last head now uses its scale locally instead of receiving it back. With
  the norm tree's segments of 8 aligned to the groups, every head then needs at most
  6 input queues. Queue IDs are assigned per head by role, and `gen/mlp.py` asserts
  the limit per PE.
* **Cells** (`cell.csl`) hold L layers: 768 words each, at `weights[l·768]`, plus 3
  block scales per layer. The decode-ahead decodes layer b's down tile after the A
  part and layer b+1's gate/up tile after the B part. Only the decode source DSD is
  built at run time.
* **Row ends** (`rowend.csl`): the same work every layer. The group colors and roles
  now come from `gen/mlp.py`.
* **Norm root** (`normroot.csl`): the idle corner (XR, YH) in both geometries, holding
  no values.
* Colors: 13 with trees, scoped as in §3. The whole-layout route check covers
  1,359,211 routes at 320×544 with no PE holding a color twice.
* `ref/mlp_slice.region_order` evaluates everything in device order. The slice test
  (development tree, not in this release) checks four things bit for bit: the final h
  after L blocks, block 0's n, its row sums and its column sums. Its inputs have
  distinct weights and gains per layer.

Simulator, steady cycles per block (norm + MLP). All runs are exact at all four checks.

| W×H | L | chain, edge | tree, edge | tree, centre |
|---|---:|---:|---:|---:|
| 16×8 | 4 / 3 | 5,604 | 5,635 (L=4) | 5,675 (L=3) |
| 32×16 | 3 | — | 5,814.5 | 5,763 |
| 32×16 | 4 | 5,892 | — | 5,759 |

The norm adds about 350 cycles of compute per block. The non-collective part is now
4.80–4.95k, up from 4.53k. The norm allreduce at the small sizes takes 380–480
cycles, from norm start to the factor being known.

Prediction for 320×544, L=16 = 4.88k (simulator) or 5.05k (CS-3) + the collectives
model, which now includes norm.reduce and norm.bcast:

| configuration | simulator | CS-3 model | CS-3, ×0.951 (calibrated on the slice) | of which norm allreduce (CS-3) |
|---|---:|---:|---:|---:|
| tree, centre roots (S 15, 20, norm 8) | ≈ 8.3k | ≈ 9.2k | ≈ 8.7k | 1.1k |
| tree, edge roots | ≈ 10.9k | ≈ 12.2k | ≈ 11.6k | 2.1k |

The full-size centre-root layout (215 lines, 80 KB) compiles on the 762×1172 fabric
in 1,535 s on a loaded machine. Cells use 36,784 bytes of application SRAM, so
the 4 KB stack still fits in 48 KB. (The ELFs also carry a 16-byte `.xds`
configuration section at 0xFA80, which `framework/tools/elf_inventory.py` accounts for.)

## 10. Pipelined multi-position verify and the folded RMSNorm (`--positions P`, `--fold`)

P positions (1–4, a compile-time constant) go through every block in the job order
j = b·P + p. Every stream is FIFO and every stage takes jobs in that order, so nothing
carries tags. A PE re-arms its receive when it has finished the previous job, and
early data waits in the queues.

* **Heads**: P residual vectors h_p. There are three in-order stages:
  * N: the norm allreduce.
  * Q: A input, 128-group chain, quantize, A send.
  * R: residual.

  A stage starts job j once h_p is ready (job j−P's residual is done) and it has
  finished job j−1. The A input and the packet are double-buffered, and sends go out
  one at a time. Run-time position/block indices are counters (the CE has no divide),
  and vecmath calls dispatch to comptime offsets.
* **Cells**: P accumulators per side. The decoded tile of a layer serves all P
  positions (one decode per layer and pass). The first packet of block b+1 is not
  received until block b's last reduction on that side has left the cell and the
  next layer's tile is decoded; the packet waits in the queue meanwhile.
* **Row ends**: strictly in order. A job whose sums arrive while the previous job is
  still in its group chain or quantize step waits. Its sums are already in the
  buffer, because the A receive is re-armed right after SiLU. Packets are
  double-buffered.
* **Norm root (corner)**: L·P normalizations. It keeps at most two factors outstanding
  and sends them in order (`csl/lib/headnorm.csl`).
* **Folded RMSNorm** (`fold`, [region.md](region.md), "Folded variant"):
  * Heads quantize a = h·(1+w) (f32) with its own group scales and send at once.
  * The sum-of-squares allreduce runs beside the A phase.
  * The corner sends r = rsqrt(mean + eps) down the row-end column (`norm.r`, a scoped
    color on that column).
  * Row ends compute sums·r (64 f32 products) before SiLU. `ref/mlp_slice.region_order`
    defines this order.

  The exact path stays selectable, and the release uses it. At 320×544 the folded
  layout needs 12 colors.

Numerics of the folded path on the test's random weights, one MLP block (16×8):
* Against an unquantized float64 MLP the error is 3.8% folded vs 4.3% exact.
* The two paths differ from each other by 3.8%.

This agrees with the CPU study in [region.md](region.md): folding does not add error
beyond the FP8 activation quantization.

Simulator results, L=4, trees, centre roots, steady cycles per block (the period
between block ends; blocks overlap in the pipeline). All 16 runs are bit-exact for
every position: final h, block 0's A input, row sums and column sums against
`region_order` per position.

| W×H | path | P=1 | P=2 | P=3 | P=4 | per position at P=4 |
|---|---|---:|---:|---:|---:|---:|
| 16×8 | exact | 6,031 | 7,014 | 8,418 | 10,752 | 2,688 |
| 16×8 | folded | 5,743 | 6,557 | 8,193 | 11,195 | 2,799 |
| 32×16 | exact | 6,118 | 7,067 | 8,552 | 10,694 | 2,673 |
| 32×16 | folded | 5,819 | 6,659 | 8,272 | 11,091 | 2,773 |

Marginal cost per added position (32×16, exact): +949, +1,485, +2,142.
* Up to P=3, a block costs about P=1's latency plus ~0.95k per extra position.
* At P=4 the row end is the binding stage: P × 2.67k equals the measured period. That
  2.67k is SiLU 1.74k + quantize 0.61k busy, plus ×1.14 of in-order overhead.
* Folding saves ~300 cycles at P=1 at these sizes, where the norm allreduce is short.
  On CS-3 at full size the exact path spends 1,449 (head norm) + 558 (norm→quantize)
  cycles per block.
* At P=4 folding costs ~400 cycles, because the bottleneck row end also does the 64
  products and waits for r.

**Full size** (320×544, L=16, P=4, folded, centre roots):
* Compiles on the 762×1172 fabric in 1,909 s (loaded machine); the layout is 225
  lines, 80 KB, 12 colors.
* The route check covers 1,358,557 routes.
* Cells use 38,878 B of SRAM (+2.1 KB for the P accumulators), so the 4 KB stack
  fits in 48 KB.

**Predicted CS-3 per block** = max(T1 + a·(P−1), P·R):
* T1 is the P=1 block. Exact: 8,997 measured (region-full-hw-001). Folded: 8,997 −
  1,449 + ~170 ≈ 7.7k.
* R is the row-end period: CS-3 SiLU + quantize (2,226) × the simulator's overhead
  factor.
* a is the simulator's ratio a/R applied to that R.
* The model is ~6% low at P=3 in the simulator.

| path | P=1 | P=2 | P=3 | P=4 | per position at P=4 |
|---|---:|---:|---:|---:|---:|
| exact | 9.0k (measured) | ≈ 9.9k | ≈ 10.8k | ≈ 11.7k | 2.9k |
| folded | ≈ 7.7k | ≈ 8.5k | ≈ 9.3k | ≈ 10.5k | 2.6k |

**What would cut the row ends most:** split each row end's 32 values over two columns
of row-end PEs. The row end keeps the A root and forwards half of the 64 sums one hop
to a helper PE. Each PE runs SiLU and quantize on 16 values, and the 128-group chain
spans 8 half row ends. The helper returns its 8 packed words, and the row end sends
the full 17-word B packet. Cells are unchanged: they have no free input queue for a
second A root or a second B packet.
* This halves the 2.2k busy time per position, cutting R to ~1.3k on CS-3.
* SiLU and quantize are also on every block's latency path, so T1 drops by ~1.1k.
* Predicted folded P=4 block on CS-3: ≈ max(6.6 + 3·0.45, 4·1.3) ≈ 8.0k instead of
  10.5k.

After the split, the next binding stage is the cell: 0.71k + 0.38k of tile work per
position, plus the reduction stages.

## 11. Split row ends (`--split`)

Each row end's 32 values are shared with a helper PE one hop east, in a new helper column
XH = XR + 1. The helper's program, `csl/mlp/rowhelp.csl`, is in the development tree and
not in this release; the release does not use `--split`. Cells, the A sums and the B packet
do not change.
Per job, still strictly in order:

1. The row end is still the A-reduce root. It takes the 64 sums (folded path: ·r first).
   It sends [gate 16..31 | up 16..31] to the helper (32 words on `L.down`), keeps
   [gate 0..15 | up 0..15], re-arms the A receive, then runs SiLU·up on its 16 values.
2. The helper runs SiLU·up on its 16 values (the same table, host-loaded) and sends
   max|p| back (`L.up`).
3. The row end feeds max(own, helper) into the existing 4-row-end chain. That gives the
   128-group max over 8 half row ends, with no new chain colors. The scale returns as
   before.
4. The row end sends the scale to the helper and quantizes packet words 1–8. The helper
   quantizes its 16 values and returns 8 packed words, which land directly in words
   9–16 of the packet slot. The row end then sends the 17-word B packet.

The exact and folded paths both work, for any P = 1..4. `ref/` is unchanged, because
SiLU·mul and the group max are elementwise and split cleanly.

**Ordering and deadlock.** Each link direction is FIFO and carries words in job order:
* down: 32 sums, then the scale;
* up: the max, then 8 words.

The helper arms its scale receive before it sends its max. It re-arms the sums receive in
the same task that sends its 8 words. The row end sends job j+1's sums (a sync 32-word
send) only after it has received all 8 words of job j, so that send waits at most for
that re-arm. Nothing waits in a cycle, and no new cross-row dependency appears: the
helpers of different rows never talk to each other.

**Geometry and colors.**
* The rectangle is (W+2) × (H+1). (XH, YH) runs `idle.csl`.
* With centre roots the helper column sits inside the cell rows' A.reduce/B.mcast lines
  and the head row's norm line. `skip=[XH]` (`expand_skips` in `gen/collectives.py`)
  builds each line over its participants and makes the helper a pass-through. Its router
  forwards the crossing colors: 2 on a cell row, 1 (folded) or 2 (exact) at (XH, YH).
* With edge roots the helper lies beyond the row lines.
* `L.down` and `L.up` are scoped to the row-end and helper columns (y ≠ YH). The registry
  reuses colors held in other scopes (18 and 4 folded, 15 and 18 exact), so the region
  still needs 12 colors (folded) or 13 (exact).

**Simulator results** (L=4, trees, centre roots; steady cycles per block, with the §10
unsplit value in brackets). Every run is bit-exact for every position: final h,
block 0's A input, row sums and column sums against `region_order`.

| W×H | path | P=1 | P=2 | P=3 | P=4 | per position at P=4 |
|---|---|---:|---:|---:|---:|---:|
| 16×8 | exact | 5,457 (6,031) | 6,491 (7,014) | 7,870 (8,418) | 8,521 (10,752) | 2,130 (2,688) |
| 16×8 | folded | 5,163 (5,743) | 6,174 (6,557) | 7,161 (8,193) | 8,945 (11,195) | 2,236 (2,799) |
| 32×16 | exact | 5,548 (6,118) | — | — | 8,643 (10,694) | 2,161 (2,673) |
| 32×16 | folded | 5,239 (5,819) | — | — | 8,894 (11,091) | 2,223 (2,773) |

32×16 P=2 and P=3 were not rerun with the split (machine time).
Edge roots at 16×8 with P=4 are also exact: 8,341 (exact) and 8,869 (folded). The
unsplit 16×8 runs (P=4 folded, P=1 exact) were rerun with the new `rowend.csl`
(`link.split = false`). Both are bit-exact and give the same cycles as before (6,031 and
11,195).

Row-end stage times (sim, any P):

| stage | split row end | helper | unsplit row end |
|---|---:|---:|---:|
| sums → SiLU done | 1,123 (16 values + 32-word send + copies) | 1,018 | 1,737 |
| scale → packet ready | 613 (includes the wait for the helper's words) | 482 | 610 |

SiLU·up and quantize do not halve. Each call has a fixed cost: the table SiLU is about
300 + 45 per value, because the lookup is scalar, and quantize is about 350 + 8 per
value. The split therefore cuts the row end's busy time per job from ~2.35k to ~1.74k.
The rest of the per-job period at P=4 (~0.4k) is the in-order wait for the 4-row-end
max chain and scale.

**Resources (320×544, folded, centre roots).**

| PE | input queues | output queues | microthreads | router colors | SRAM (4 KB stack fits in 48 KB) |
|---|---|---|---|---|---|
| row end | 6 of 6: A acc, A fwd, norm.r, L.up, EQ max, EQ scale | 4: B, L.down, EQ max, EQ scale | 6 of 6 | 9 | 20,054 B (+0.8 KB) |
| helper | 1: L.down | 1: L.up | 1 | 4: L.down, L.up + 2 pass-through (2 with edge roots) | 16,158 B (SiLU table 7.75 KB) |
| (XH, YH) | — | — | — | 1–2 pass-through | 4,270 B (idle) |

On the exact path the row end needs 5 input queues, because norm.r is absent. The full
layout compiles on 762×1172 in 1,103 s. It is 241 lines (82 KB) and uses 12 colors.
The route check covers 1,362,700 routes on 175,490 PEs. Cells (38,878 B) and heads
(14,970 B) are unchanged. With `--split` off the generator reproduces §10.

**Can the helper host the second half of the GDN/attention row-end roles?** In budget,
yes. The constraints are about how data reaches it.
* **Free budget.** The helper has 5 input queues, 5 output queues, 5 microthreads, and
  17 local task IDs free. Its router has 16 free colors (18 with edge roots), and its
  column has no vertical routes yet. About 28 KB of SRAM is free.
  * The busiest band roles fit beside the link: GDN v/z needs 4 queues in production
    (`go` is test-only), attention q needs ≤ 5.
  * The SiLU table is already resident. The GDN gate table (15.5 KB) would also fit.
* **The row end is full.** With fold and split, the row end uses all 6 input queues and
  all 6 microthreads. Any further role it takes needs queue rebinding ([attn-band.md](attn-band.md)
  §7.2). Moving work to the helper is the cheaper relief.
  * Example: the EQ chain could run on the helper column. The row end would send its max
    down the link and get the scale back, which frees 2 input queues, 2 output queues
    and 2 microthreads at the row end.
* **Inputs arrive only through the row end.** The A sums land at the row end (cells
  stay unchanged), so the helper's half must be work on values the row end forwards.
  * Elementwise work splits cleanly: conv + SiLU of 16 channels, gates, RoPE if the
    split keeps the (d, d+32) pairs together, and quantize.
  * Per-row reductions (norm sums of squares, 3-field q/k partials) cost one more up
    word: the helper returns its partial and the row end adds it before its band
    chain.
* **Shared link.** The link can serve all layer types. Each direction is an in-order
  FIFO, and every layer knows its comptime word counts, so the same 2 colors and 1+1
  queues per side serve MLP, GDN and attention layers with no tags.
* **Band column collectives.** The kq multicast, gather chains and band tree would
  either stay on the row-end column or be duplicated on the helper column, using its
  free colors.
* **East paths.** Links from the row ends east to the state or cache columns cross the
  helper column: one more pass-through color each on its router. The helper sits next
  to the state rows, so it could instead be the GDN feeder itself.

**CS-3 prediction.**

Calibration from the CS-3 runs of §10 (folded, P=4):
* 16×8: 10,919 per block, against 11,195 in the simulator.
* Full size: 11,130 per block (2,783 per position), against 11,091 in the simulator at
  32×16.

The row-end-bound period therefore carries over from the simulator almost unchanged.
CS-3 stage times are within 5% of the simulator's: SiLU 1,649 against 1,737, and
row-end quantize 619 against 610.

| | P=1 | P=4 | per position at P=4 |
|---|---:|---:|---:|
| 16×8, folded, split | ≈ 5.0k | ≈ 8.7k (sim × 0.975) | ≈ 2.2k |
| 320×544, folded, split | ≈ 6.9k | ≈ 9.9k (± 0.3k) | ≈ 2.5k |

* **Full-size P=1.** The unsplit folded P=1 block is ≈ 7.5k. That is 8,997 (exact,
  region-full-hw-001), minus the head norm (1,449), minus the norm→quantize saving
  (558 → 265), plus the r products. The split removes another 0.58k, the same at every
  simulated size.
* **Full-size P=4** = max(T1 + 3a, 4R):
  * a ≈ 1.0k is the per-position latency increment (simulator, split, P=2 and P=3).
  * R ≈ 2.22k is the split row-end period (32×16, folded, P=4).

  Both terms are now close. At full size the latency path T1 + 3a ≈ 9.9k binds,
  where the row end bound 4R would give 8.9k. That is why the full-size gain (−11%)
  is smaller than the simulator's −20% at 16×8 and 32×16, where T1 is ~2k shorter
  (shorter collectives).

**Remaining levers (not built).**
* **At full size**, the latency path binds: T1 plus about 1.0k per extra position.
  The per-position part matches the cells' tile work (0.71k + 0.38k), and T1 carries
  ~3k of collectives.
* **For the row ends** (they bind again at small sizes, or once T1 shrinks):
  * Overlap job j+1's SiLU with job j's group chain by double-buffering p at the row end
    and the helper. That is up to ~0.4k of the ~2.2k per job.
  * A vector SiLU instead of the scalar table loop.
* **Row-end queues.** Moving the EQ chain onto the helper column frees 2 input queues
  and 2 microthreads at the row end. This comes before the row end takes any GDN or
  attention roles.

## 12. GDN + MLP region, milestone 1 (`--gdn gm`, simulator)

One Qwen3_5DecoderLayer runs on one region at small scale: W=16 (hidden 256), H=34 (one GDN
key-head band), P=1. Block 0 is input_layernorm, the GDN mixer and the residual. Block 1 is
post_attention_layernorm, the MLP and the residual.

```
python3 gen/mlp.py --W 16 --H 34 --gdn gm --compile --out DIR
cs_python tests/test_region_gdn.py --plan DIR/plan.json
```

**Layout** (edge roots, exact RMSNorm):
* x 0..15 are cells and x = 16 is the region row end, as before.
* x = 17 is the **band column**: the GDN band row roles of [gdn-band.md](gdn-band.md).
  * `csl/gdn/region_{vz,qk,ba}.csl` are copies of the GDN component test's row-end
    programs with three changes: the go word is replaced by the step's sums from the row
    end, f_run arms the first step, and v/z returns its packet.
  * Row 33 of the band is idle.
* x = 18..33 hold the three P=128 state blocks (the GDN component's state program,
  unchanged; [gdn-state.md](gdn-state.md)).
* Band and row end talk over the split link `L.down`/`L.up`. Band colors use their own
  registry, with the link colors reserved, and live only on x ≥ 17.

**Per layer** (row end, `link.mask` bit l):
* **GDN layer.** The row end sends its first n sums to the band PE: 32 on v/z and q/k rows,
  6 on the b/a row. On a v/z row it receives [scale, 8 packed words] and sends the packet
  [scale, 16 operands, 16 zeros]. Other rows send zeros with scale 1.
* **MLP layer.** As before on rows 0..31 (8 whole 128-groups). Rows 32–33 send zeros.

The cells do not change: a GDN layer is just weights.
* The in-projection is the 'gate' half of the A tile (32 outputs per row, 'up' = 0).
* The out-projection is the B tile with inputs 16..31 zero.
* Cost: the GDN layer pays MLP tile shapes.

**Reference.** `ref/region_gdn.py` composes the pieces:
* `ref.mlp_slice` provides the norm, the A/B phases (with per-cell block scales), SiLU and
  the 128-group quantization.
* `ref.gdn.band_engine` provides one band step on the A sums.

**Result** (seed 5): **bit-exact** at every checked stage:
* block 0's A input at the heads and the in-projection row sums at all 34 row ends;
* the band's 384 FP8 out-projection operands and 24 scales;
* block 0's column sums;
* the final h.

Cycles:
* **MLP block: 6,166.**
* **GDN band stage: 3,623** from the sums at the band PEs to the quantized o_n, the band
  test's 3,639.
* The heads' **GDN block measures 284,613**, but that is f_run launch skew across the 1,190
  PEs: the state and band PEs start much later than the heads. The band test avoids this
  with f_init + a host barrier.
* **Estimate ≈ 7.2k** for the GDN block: 6.2k − the MLP row-end stage (~2.65k) + the band
  stage (3.6k) + the link (~0.1k).
* MLP-only regression after the row-end change: 16×8 P=4 folded split is still exact, at
  8,960 (was 8,945).

**Queues and colors per role:**
* Region row end: 5 of 6 input queues (A acc, A fwd, L.up, EQ max, EQ scale), 4 output
  queues, 6 microthreads (one is the unused norm.r receive's). The folded norm would make it
  6 of 6.
* Band PEs:
  * v/z: 5 of 6 input queues (link, kq, scal, norm_bcast, gather), 2 output queues, 5
    microthreads.
  * q/k: 3 input queues. b/a: 2.
* State PEs: as in the band design.
* Colors: the region needs 13 (exact). The band needs 14, minus the go color, on x ≥ 17.
  The link's 2 colors (4, 5) are shared and reserved in both registries.
* The GDN v/z role and the MLP row-end role do not fit on one PE: 4 band inputs + A root (2)
  + EQ (2) = 8 input queues, 9 with the folded norm. Hence the band column next to the row
  end (the helper column).

**Limits of this milestone** (§13 and §14 remove them):
1. One band only. 16 bands means repeating the band and its state blocks every 34 rows.
   This is mechanical, but the band lines are explicit per PE (~3k lines per band) and
   should become loop classes.
2. Edge roots only. With centre roots the band column and the 16 state columns sit inside
   the cell rows. They would be skipped pass-throughs (as with `--split`), with the band and
   region colors allocated jointly, not in two registries.
3. Exact norm only (no `--fold` with the GDN path yet).
4. Padded tile shapes. GDN layers pay the MLP's 16×64 / 32×16 tiles, and the 10 non-v/z
   rows' B tiles are zeros. Real shapes (16×32 in, 16×16 out) need run-time tile lengths
   in the cell.
5. The band programs hold one layer's state (S, conv history). Twelve GDN layers per
   region need per-layer state, about 6 KB per state PE.

## 13. Toward the production GDN region

**Run control (all region and band programs).**
* Each program has `f_init`, which arms its first job or step and unblocks the cmd stream,
  and `f_run`, which starts the heads.
* `tests/test_region_gdn.py` launches f_init, then runs a host barrier: one word read from
  every working PE (region, band column, state blocks). Then it launches f_run.
* The launch reaches PEs one by one, so a PE can finish its work before its f_run arrives.
  Whichever comes last (end of work, or f_run) unblocks the cmd stream.
* f_run alone still works, because it arms first. The MLP tests are unchanged.
* The heads stamp the end of every block in `stats[8 + b]`.

**Per-layer GDN state.** In `csl/gdn/region_{vz,qk,ba,state}.csl`, step t is GDN layer t
(P=1):
* The host symbols hold every layer's data: S and the norm weight (state PEs), conv weights
  and history (v/z, q/k), and [A_log, dt_bias] (b/a).
* `swap_layer` moves a layer into and out of the working buffers at the step boundary. That
  happens after the step's update and well before the next GDN layer, so it is off the
  path.
* Per layer and PE: state 516 B; v/z 512 B; q/k 1 KB; b/a 24 B.

**Bands.** H must be a multiple of 34 (16 bands at 544 rows).
* The layout emits band 0's column, state blocks and fillers once, inside
  `for (@range(u16, NB)) |kb|`, with y + 34·kb. The 320×544 layout is 3,250 lines.
* The band registry reserves every region color that is routed on the band area. With edge
  roots that is only the link.
* A single registry is not possible with gen/gdn.py's StateBlock as it is: it allocates
  unscoped colors, which would need 27 colors (region 13 + band column 6 + state 8). The
  two registries with reserved shared colors amount to scoped allocation.

**Folded norm with GDN** (`--fold --gdn ...`). The row end scales the 64 sums by r before it
forwards the band's share, so the band gets r-scaled in-projection sums. The row end then
uses 6 of 6 input queues: A acc/fwd, norm.r, L.up, EQ max, EQ scale.

**Centre roots** (`--gdn ... --centre`, generator and compile only). The band area (band
column + 16 state columns) sits right of the row end, inside the cell rows.
* The cell-row lines and the head-row norm line skip all 17 columns, using `skip=` pass
  routes.
* Cells east of it move by 17 columns.
* Bands split into two runs around the head row (H/2 must be a multiple of 34).
* The band registry reserves the region colors crossing the band area. At 320×544 those
  are 1 and 3, plus the link.
* 16×136 compiles, but was not simulated: with its 4,658 PEs and the simulator's launch
  skew, a run would take too long.

**Full size, edge roots, exact norm, 8 GDN + 8 MLP blocks** (`--gdn gm×8`, 762×1172):
* Compiles in 708 s. The layout is 3,250 lines; the route check covers 1,372,057 routes on
  184,210 PEs.

| role | PEs | SRAM (B) | note |
|---|---:|---:|---|
| cell | 174,080 | 37,382 | 16 blocks (GDN padded to the MLP tile) |
| head | 320 | 13,390 | |
| row end | 544 | 19,766 | |
| band v/z | 384 | **44,604** | 23.25 KB tables + 512 B × 8 layers; fits only with < 3.4 KB stack |
| band q/k | 128 | 30,516 | |
| band b/a | 16 | 9,020 | |
| state | 6,144 | 15,598 | 516 B × 8 layers |

* The state and v/z ELFs also carry `.xds` (40 / 8 B) and `.sr` (2 B) initializer sections
  at 64,128 / 64,256, which `framework/tools/elf_inventory.py` accounts for. Their real data ends at
  15.6 KB and 44.6 KB.

**Padding cost** (GDN layer on MLP tile shapes):
* Weights: 1,536 B per cell per GDN layer, against 768 B with the real 16×32 + 16×16 tiles.
* Cell work per GDN layer: A tile 712 cycles against ~360, B tile 381 against ~190,
  plus a 64-word A reduce and a 17-word B packet where 32 and 9 would do.
* **The production region needs the real shapes.** 16 layers = 16 MLP + 12 GDN + 4
  attention blocks.
  * Padded, that is 32 × 1,536 B = 49 KB per cell, which does not fit.
  * With real shapes it is ≈ 16 × 1,536 + 12 × 768 + 4 × ~600 ≈ 36 KB.
* It also needs `MAX_LAYERS` (blocks per run) raised to 32.

**Measured with the barrier** (16×34, gm, exact, seed 5): bit-exact at every checked
stage.
* **GDN block: 7,372 cycles**, counted from the last head's start.
* **MLP block: 6,133 cycles.**
* Band stage: 3,628 cycles from the sums to the quantized o_n.

The simulator's launch costs about 240 cycles per PE, so the f_init pass alone takes
~24 min of wall time at 1,190 PEs.

**Full size, centre roots, folded norm, 8 GDN + 8 MLP blocks:**
* Compiles in 997 s. The layout is 6,317 lines (two band runs). The route check covers
  1,382,684 routes. The region uses 12 colors; the band reserves the crossing colors 1 and
  3 plus the link.
* SRAM per role is as in the edge build, except: row end 20,090 B, head 12,406 B.

**Per-layer state, measured** (16×34, gmgm, exact, seed 5): **bit-exact**. Checked: block
0's A input and in-projection sums, both GDN layers' 384 FP8 operands and 24 scales and
both layers' final S, block 0's column sums, and the final h.

| block | GDN 0 | MLP 1 | GDN 2 | MLP 3 |
|---|---:|---:|---:|---:|
| cycles | 7,415 | 6,172 | 7,939 | 6,198 |

The band stage takes 3,678 cycles in layer 0 and 4,191 in layer 2. Layer 2's +0.5k is
most likely a SiLU slow-path segment ([gdn-band.md](gdn-band.md) §7.1).

**Folded norm with GDN, measured** (16×34, gmgm, `--fold`): **bit-exact** on the same
checks.

| block | GDN 0 | MLP 1 | GDN 2 | MLP 3 |
|---|---:|---:|---:|---:|
| cycles | 7,095 | 5,896 | 7,148 | 5,909 |

The band stage takes 3,660 cycles.

* MLP-only regression after the run-control change: 16×8 P=4 folded split is still exact,
  at 9,080 (was 8,960).
* A two-band simulation (16×68) was stopped after 70 minutes, still in its f_init barrier.
  A static check instead compares the band
  loop, expanded, with an explicit per-band emission. They are identical for every band at
  16×68 and at both 320×544 layouts, and every band-area PE has exactly one tile.

**Constraints found at this stage:**
1. Real tile shapes (16×32 in, 16×16 out) are required for the production region's SRAM:
   32 padded blocks need 49 KB per cell. They need run-time tile and reduce lengths in the
   cell and in `collectives.csl` (n was comptime), and `MAX_LAYERS` → 32. §14 builds them.
2. The v/z band PE is the tightest role: 44.6 KB at 8 GDN layers, ~46.6 KB at 12. It needs
   a stack allowance ≤ 1.4 KB, or slimming:
   * the per-step dbg/fts/sums arrays (~2.5 KB at 12 layers; made single-step in the
     12-layer build below);
   * the f32 gate table (15.5 KB).
3. Simulating more than one band (or centre roots) is too slow on the simulator. The launch
   costs ~240 cycles per PE, so the barrier alone takes ~50 min at 1,190 PEs on a loaded
   machine. Validation beyond one band needs CS-3, or smaller test state blocks.
4. One color registry would need gen/gdn.py's StateBlock to allocate scoped colors. Instead
   two registries are kept, each reserving the other's colors that are routed on shared PEs.

**12 GDN layers** (320×544, edge, `--gdn g×12 m×4`; compiles in 497 s). Before this build
the v/z PE's sums and debug arrays were made single-step. That change was rerun at 16×34,
gmgm (`--no-barrier`): still bit-exact, with the same block cycles.

| role | SRAM (B) |
|---|---:|
| band v/z | **45,016**: fits only with a ≤ 3.1 KB stack allowance |
| band q/k | 35,832 |
| band b/a | 9,556 |
| state | 17,906 |
| row end | 19,766 |
| cell | 37,382 (16 padded blocks) |

## 14. Real tile shapes (mixer layers) and run-time collective lengths

**Two tile kinds per layer** (cell `MIX` bit l; `gen/mlp.py` `MIXER_KINDS`, kinds g and a):

| kind | A tile (in × out) | A reduce | B tile (in × out) | B packet | words per cell |
|---|---|---:|---|---:|---:|
| MLP | 16 × 64 (gate, up) | 64 | 32 × 16 | 17 | 768 |
| mixer (GDN, attention) | 16 × 32 (gate half only) | 32 | 16 × 16 | 9 | 384 |

* Weights are stored layer after layer (`WTOT` words). `layer_off(l)` walks the `MIX` bits.
  `MAX_LAYERS` = 32.
* A mixer A tile is packed as 8 column pairs, word i = (row i of column 2v, row i of
  column 2v+1). The one k = 32 decode instance then leaves 16 contiguous 32-row columns.
  A second decode instance (k = 16) exceeded the 16 source-DSD registers.
* The B decode and both GEMVs take a run-time column count.
* `framework/csl/lib/collectives.csl`, `cfg.var_n` (set on A.reduce and B.mcast only when a plan has
  mixer layers):
  * `start_n` / `arm_n` / `send_n` set the length of the next operation (≤ n), using
    `@set_dsd_length` on the fabric and memory DSDs.
  * Without `var_n` the module is the old fixed-length code.
* The row end arms the next job's A receive with that job's length, and sends packet k with
  its layer's length. On a GDN v/z row the B packet is now just [scale, 8 words].

**--no-ref** (`tests/test_region_gdn.py`) skips the host reference and saves every output
to `result-region-gdn.npz`, for a full-size CS-3 run. The weights are held as u16 and
uploaded in row chunks. `--warmup` sets the GDN state warm-up steps.

**Constraints on wiring attention into the region** ([attn-band.md](attn-band.md) §8–9; the
region as built with attention is [attn-band.md](attn-band.md) §10):
1. **Band column.** The attention band PE already uses 6/6 input queues and 6/6
   microthreads, and the GDN v/z PE uses 5. One program cannot hold both roles without
   queue rebinding between layer kinds, so attention needs its own column. A layout that
   fits: GDN band column, then the 16 GDN state columns, then the attention band column,
   then the cache, all right of the row end (the cache was then a 36-column folded grid;
   the release's paged cache takes 9 columns, [kv-pages.md](kv-pages.md)). The bands tile
   544 rows either way: 16 × 34 for GDN, 4 × 136 for attention.
2. **Row-end input queues.** A second link (row end ↔ attention band column, crossing the
   17 GDN columns) needs one more input queue at the row end. With the folded norm the row
   end is at 6/6: A acc/fwd, norm.r, L.up, EQ max, EQ scale. Two ways to free one:
   * move the 128-group EQ chain onto a helper/band column (frees 2 input queues);
   * share one up color, with the attention band column's words CE-forwarded by the GDN
     band PE (costs that PE a queue).
3. **Colors.** The attention band adds 8 colors on its column, the link 2, and the core's
   attn.q / attn.done paths. The grid of that design uses 13. Region crossing colors and the
   GDN link must be reserved in its registries, as `AttnBand` does with `reserved=`. Crossing
   the GDN area adds pass-through colors on 17 columns.
4. **Generator.** `gen/mlp.py` has to place both band kinds (`Band` from gen/region_band.py,
   `AttnBand` from gen/region_attn.py), handle kind "a" (mixer tile shape, the attention
   link), and keep the per-layer state per kind (the GDN band's step t is GDN layer t).
5. **Tile shapes.** Attention's A (32 sums per row) and B (16 inputs on q/gate
   rows) are the mixer tile kind. The B packet becomes [scale, 8 words], with the 16 zero
   operands dropped.

**Results** (simulator, 16×34, P=1, `--no-barrier`; blocks after block 0, which carries
launch skew): **bit-exact**. Checked: block 0's A input and row sums (gate half on mixer
layers), both GDN layers' operands, scales and final S, and the final h, for both gmgm and
mgmg.
* MLP-only regression, 16×8 P=4 folded split: exact, at 9,204 cycles per block (was
  8,960 before the run-control and length bookkeeping).
* MLP 16×8 P=1 gives the same 6,145 with and without `var_n`, so the run-time lengths cost
  nothing measurable.
* A GEMV loop with a run-time column bound costs ~2.5× per column: B tile 830 instead of
  381 (MLP), 478 for 16 mixer columns. The GEMV column counts are therefore comptime
  again, one instance per shape. Only the decode, which is off the critical path, takes a
  run-time column count.


**Cell SRAM for the production plan** (320×544, centre, folded):
* **24 blocks** (12 MLP + 12 GDN, real shapes) compile in 670 s:

  | role | SRAM (B) |
  |---|---:|
  | cell | 41,326 (27.6 KB weights + 13.7 KB program/buffers) |
  | row end | 20,850 |
  | band v/z | 45,172 |
  | band q/k | 35,672 |
  | state | 17,952 |

* **32 blocks** (16 MLP + 16 mixer, standing in for 12 GDN + 4 attention) **do not link**:
  "ran out of PE memory".
  * Extrapolated from the 24-block build, a cell needs 41.3 + 4 × 1.5 + 4 × 0.77 KB
    ≈ 50.7 KB, about 2.6 KB over 48 KB before any stack. The worst row is one that holds
    every tile.
  * The cell's non-weight part (code 6.8 KB, task table 1 KB, decoded tiles 3 KB, decode
    scratch 0.5 KB, rest) would have to drop to ~11 KB.
  * Neither cheap cut works: sharing one decoded-tile buffer puts the ~3k-cycle A decode
    on the critical path, and decode chunks of 64 words save only 256 B.
  * Later versions of the cell fit all 32 blocks: the release's cells hold the tiles of
    32 blocks ([architecture, section 2](architecture.md#weights-in-the-cells);
    [memory-budget.md](memory-budget.md)).

**Hand-off colors.** The region registry reserves the hand-off colors ("handoff") on every
region PE outside the GDN band area, so they are free on every cell, head-row and row-YH
PE. The GDN band never routes on row YH. See [region-handoff.md](region-handoff.md),
"Colors, queues, microthreads".
