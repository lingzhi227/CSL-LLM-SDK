# The whole wafer

`gen/engine.py` places every part, gives colors to everything that crosses foreign PEs and writes one layout; `host/` loads it and runs turns; `serve/` puts it behind the SDK's OpenAI-compatible server.
The runs of the whole model and what they measured: [results](results.md), section 1. **measured** = on the CS-3, **model** = computed.

## What is where (docs/design.md section 5)

| Part | Place | Generator | Host side |
|---|---|---|---|
| layers 0 .. 39, drafting layer M | 41 slots of 129 x 129 (`plan/slots.json`), kinds g, n (layer 1), s (sparse), f (layer 39, final mixer), m (M) | gen/region.py | host/region.py, words of tools/pack_wafer.py (data/packed, 20 GB) |
| 11 pools (3, 7, .., 39, M) | 3 per pool slot, 129 x 36 each, one statement per program for all (`pools_body`) | gen/qsa.py | host/pool.py, constants in data/packed/pools.npz |
| n-gram table, 4 hash PEs | x 645 .. 754, rows 0 .. 1071; hash PEs in the head's side row | gen/ngram.py | host/table.py, data/table (5 GB) |
| vocabulary: head (8 bits) A and C, embedding (embed16) B, driver, gate | strip below the table, pool slot (4,7), slot (3,3) under its pools | gen/strip.py `placed` | gen/strip.Host, data/vocab |

Colors (`gen/engine.py`): regions first, then pools and their links (4, 5 for the nearer region, 6, 7 for the farther one), the 40 hand-offs (8, 9, 12 preferred; 16 over pool slot (2,2), the only one left there), the vocabulary's
streams (lanes per stream PE i % 4 on 12, 13, 16, 17; ids, bus, results, requests), the table. At most 14 of 20 colors on a PE. `gen/order.py` writes every program before any route (the compiler refuses a route of a PE
whose program comes later: the first compile, wafer-hw-001, failed on that). `tests/check_layout.py` executes the text: one program per PE, programs first, both ends of every wire.

## Known costs

* **Program load, 27 to 29 minutes** (wafer-hw-008, -011, -016; about 60 before the GX split and the cells' run-time routes, which took the PE programs from 56,178 to 24,911). Before those, every region has its own 1,000 .. 2,000 cell images (inside a region about 36 x 36 combinations of the column and row trees' places; different crossing traffic makes most regions' images
  differ from each other's), the pools about 800 slice images each. Fewer images need either simpler trees in the cells (cycles) or the same crossing routes in every region of a kind. Not done.
* **Reading a prompt: 38,800 cycles a token at 8 K, 43,200 at 100 K** (19,300 and 17,300 tokens/s; 5.77 s for 100 K; the first token's time divided by the prompt, wafer-hw-016). This is the time of the slowest stage,
  the drafting layer M with its pool: one position at a time. The driver feeds a token every 26,000 cycles at most (`host/wafer.Wafer.PACE`), and what M has not taken yet waits in the regions
  ([vocab.md](vocab.md), section 5). A sparse region waiting for its pool is estimated at 27,000 .. 40,000 from 1 K to 109 K ([overlap.md](overlap.md)), so a faster M would gain up to a
  quarter at short prompts and less at long ones.
* Context: 109,392 positions, what the pools hold; the driver and the host (`host/service.Engine.max_positions`) keep to it.
