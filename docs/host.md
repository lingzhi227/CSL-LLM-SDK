# Host side, engine v0 (first real tokens)

The first version of the engine (v0) ran the 64 layers on the wafer and everything else on the host. The
release also runs the final norm, the vocabulary head, the embedding table and the token loop on the wafer
([lmhead.md §7](lmhead.md#7-in-the-4-region-program), [architecture §9](architecture.md#9-the-host-side)); the
device contract, the checks, the region load and the gate below stay the basis of the host side. The host code
is `host/` (numpy only, so it runs on ALCF's user nodes, which have no torch and no safetensors module).

| File | Does |
|---|---|
| `host/checkpoint.py` | reads the safetensors shards directly (memory maps of raw bits: BF16 → uint16, F8_E4M3 → uint8) |
| `host/config.py` | model constants (hidden 5120, vocab 248,320, 64 layer types, eps, EOS ids) |
| `host/numerics.py` | bf16 ↔ f32 bit conversions (RNE) |
| `host/vocab.py` | `Embedding` (one bf16 row per token), `Head` (final RMSNorm + BF16 lm_head as an f32 GEMV + bf16 logits + first-index argmax; `order="engine"`: the on-wafer head's exact order, bit-exact with the device, [lmhead.md §6](lmhead.md#6-the-engine-order-on-the-host-and-the-gate); `host/generate.py --head-order engine`) |
| `host/region_uploads.py` | one region's transfers (`Upload`s: copy mode, and the memcpy-free cells' streaming load through the heads, below) |
| `host/wafer_device.py` | `WaferDevice`: uploads, `f_init`, region / wafer passes; times the cell load; with the vocabulary head (gen/wafer.py --head) `step(row, position)` -> token: h2d the embedding row into region 0, one f_run, a 1-word d2h ([lmhead.md §7](lmhead.md#7-in-the-4-region-program)); `host/loop.py` then skips the host head (`host/generate.py --check-head` runs it on the wafer's last h too) |
| `host/lmhead_uploads.py` | the vocabulary head's host transfers (cell tiles, the heads' h and norm gain, the row ends' first index) and reads |
| `host/loop.py` | `generate(device, embedding, head, prompt_ids, …)`: one device pass per position, prefill one position at a time, greedy decode to EOS |
| `host/ref_device.py` | CPU stand-in for the wafer: the pinned reference's 64 decoder layers (torch; a CPU host with about 30 GB of RAM) |
| `host/emu_device.py` | numpy emulator of the engine: the 64 layers in the engine's numerics and order ([emulator.md](emulator.md)) |
| `host/generate.py` | CLI: one workload (`host/workloads/*.json`) through the loop, compared with its expected ids |

## Device contract

```
reset()                    new conversation: GDN recurrent + conv state to zero, cache length 0
forward(h_bits, position)  bf16 bits [5120] after the embedding -> bf16 bits [5120] after layer 63
```

The final norm is not part of the device in v0 (the host head applies it).

## Checks

* The host head on the reference run's saved layer-63 outputs (39 steps; a component test of the development
  tree): the same argmax at all 39 steps, embedding rows bit-exact, ≥ 98.5% of the 248,320 logits bit-exact
  per step, the rest within 0.0625 (f32 accumulation order vs torch's bf16 GEMM).
* **Exact bf16 ties are real.** At 3 of the 39 steps the reference's own top logits
  tie exactly and only the lowest-index rule decides: step 11 (11 = 13 at 25.625),
  step 15 (1814 = 64190 at 17.375) and step 18 (733 = 42166 = 92244 at 17.125). Step 15
  is where an early hardware run left the reference (1814 → 64190), so that
  divergence was a tie, not an error. Any rounding difference may pick another
  member of a tied set, so the device gate is **tie-aware on the device's own
  prefix**: run the reference device in oracle mode on the wafer run's ids
  (`host/generate.py --force RUN.json`) and require every wafer token to be among the
  oracle's tied-maximum ids (`host.loop.tie_aware_divergence`). `Head.step` records
  `ties` and the top-2 gap at every step.
* `host/generate.py --device reference` on `sunny_morning`: the loop with the CPU
  stand-in, prefilling one position at a time (the order of the device). Result:
  39 tokens to EOS; the first 32
  equal the chunked-prefill reference. At index 32 the sequential prefix makes 43405 and
  59505 tie exactly (the chunked run had 59505 ahead by 0.375), the lowest index picks
  43405, and index 36 then differs too (5918 vs 3594); the reply stays fluent. So the
  chunked reference is not an exact oracle for one-position-at-a-time devices, which
  is why the gate re-runs this stand-in in oracle mode on the device's own ids.
* `host/generate.py --device emu` on `sunny_morning` ([emulator.md](emulator.md)): with the production
  reduction order the engine's numerics **fail the tie-aware gate at generated index 15** (64190 by
  one bf16 step; the oracle has 1814 by one step), 38 / 39 steps pass. sunny_morning has three steps
  where the oracle leads by one bf16 step; the device's margin noise (σ ≈ 0.17) is the same as torch
  chunked vs sequential, so those steps are coin flips for any device not bit-identical to the oracle
  (the edge-root order and two attention variants passed, two variants failed at 15 or 18).

## Loading a region's weights

`host/region_uploads.region_uploads(plan, arrays)` turns one region's arrays (`gen/weights.region_arrays`,
or a test's data in the same layout) into a list of `Upload`s in region coordinates;
`WaferDevice.upload(region, uploads)` sends them at the region's origin, then `WaferDevice.arm()` launches
`f_init`. Two kinds of upload:

| Kind | What | How |
|---|---|---|
| copy mode (`Upload.color` None) | heads' norm gains (`scales`), row ends' and band PEs' tables, conv taps, GDN state, attention constants; cells of a debug (memcpy) build | `memcpy_h2d` to the symbol, row chunks on hardware |
| streaming (`Upload.color` = the load color) | the cells of a production build (memcpy-free, `gen/mlp.py --mcfree`, [context-max.md §6.4](context-max.md)): their weight words and BF16 block scales | `memcpy_h2d(color, ..., streaming=True)` to the heads, which route it into their columns |

The cell load (`region_uploads.cell_streams`):

```
per slice s of 58 words per cell (160 slices for 9,264 words):          # 31,552 words per head per call
    for each head run (x = 0..159, 188..347 on row YH):
        memcpy_h2d(LC, data[run, w = 58 s .. 58 s + 57, cells i = 0..543], streaming)
        # head j gets  word w of cell i  at stream position  (w - 58 s) * 544 + i
```

* Each head's memcpy forwards its words onto the load color (the A.mcast color), and the head's router
  sends them along its column (csl/lib/cellload.csl); every cell receives the whole column stream and keeps
  every 544th word from offset i (its row block), so the host interleaves a column's cells word by word.
* Wafer programs (gen/wafer.py) load every region this way at its origin (`WaferDevice.upload`);
  `open_wafer` times each region's and the head's upload (`load_summary()`, `host.generate`'s `wafer_load`).
* One streaming call must carry fewer than 32,768 words per PE ([context-max.md §6.2](context-max.md)).
* The chunks are built when sent, so the 6.45 GB of cell words are not copied twice.
* No transfer may cover a memcpy-free cell (they have no memcpy module), so cells are neither uploaded
  nor read back; tests read the heads, row ends and band PEs only.
* `WaferDevice.loads[region]` = (seconds, bytes) of the region's streaming uploads; tests report it.

## Test configuration v0: four regions, host-mediated hand-off

Not the engine's path ([serving.md](serving.md): no host round trip per pass); a debugging
configuration that runs the regions one at a time. It remains the default mode of `gen/wafer.py`.

One program holds the four regions (16 layers each, [floorplan.md](floorplan.md) placement v2).
In v0 the host moves h between them, so no fabric route crosses a region boundary
and every region keeps the same colors:

```
for r in 0..3:
    memcpy_h2d  h     -> region r's head row (5120 values, 16 per head)
    memcpy_h2d  ctl   -> region r (position; the GDN/attention PEs read it)
    launch      f_run(r)          PEs of other regions return at once
    memcpy_d2h  h     <- region r's head row
```

Cost per position ≈ 4 × (two small transfers + one launch) ≈ a few ms of host
latency, against ~1.5 ms of wafer compute: fine for correctness, not for speed.
The engine replaces it with the on-fabric hand-off ([region-handoff.md](region-handoff.md): `gen/wafer.py
--handoff`, `WaferDevice.wafer_pass`; heads hand h to the next region's heads, the snake
placement keeps each hand-off one region edge) and the on-wafer head and token loop
([lmhead.md §7](lmhead.md#7-in-the-4-region-program)).

Region programs need, for this: an origin offset in the layout emitter (four
instances in one rectangle), a region index on `f_run`, and `f_reset` (zero the GDN
state and conv windows; cache entries past the position are never read, so the
cache needs no clearing).

## The engine gate

The strict tie-aware rule is kept as a report; the gate is
([numerics and quality §3](numerics-and-quality.md#3-the-cpu-reference-gate)):

* at every generated step (oracle = the CPU reference forced on the device's own ids, `--force`), the
  device's token is among the oracle's bf16-tied maxima **or** it is the oracle's runner-up within
  `GATE_DELTA = 0.5` logits of the oracle's maximum (a near-tie);
* `host.loop.gate_divergence` returns the first failing step and the near-tie steps; host.generate records
  `gate_pass`, `gate_first_divergence`, `gate_near_ties` beside the strict `tie_aware_pass`.

Why: any numerics not bit-identical to torch flip near-ties by chance (the device-vs-oracle top-2 margin
noise is ~0.2 logits: [emulator.md](emulator.md), [speed-path.md](speed-path.md)). The exact engine fails the
strict rule on a short chat workload (chat_lisbon, step 15, the oracle's token ahead by 0.25) and the folded
norm fails it on sunny_morning (steps 16, 23); both pass this gate, as did every sunny_morning run of the engine
and the wafer. A wrong kernel moves tokens by whole logits or down the ranking and still fails.
