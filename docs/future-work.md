# Future work

What could come next, with what has already been built or measured toward it. Nothing here is part of the release,
and the estimates are estimates.

## Longer context: about 44K positions

The release keeps every KV page next to its attention band, which gives 18,496 positions. A second floorplan
(`gen/floorplan.py`, the `v3p-final-b16` placement) moves the regions apart and puts additional **far KV pages** in the
strips between them, reached over corridors through the band area. With the cache PEs as built, that floorplan
holds 44,352 to 46,992 positions per region, so about **44K positions** for the model. A full-size region with its
far pages ran bit-exact on the CS-3 at position 1,500, with the far pages in use. Building it into the whole
program also moves the embedding table into spare words of other programs' PEs (embedding "holders"), which was
built and run bit-exact on its own; the open problem there is the program's load time (section "Compile and load
time"). Design notes: [context-max](context-max.md), [floorplan](floorplan.md), [kv-pages §8](kv-pages.md),
[embedding §8-§10](embedding.md) and [memory-budget](memory-budget.md).

## Speculative decoding with the MTP layer

The checkpoint ships a multi-token-prediction (MTP) layer: one extra decoder layer that drafts the next tokens. With
streamed verification, a pass would run a position and its drafts through the regions back to back and keep the
drafts up to the first one that the head rejects. Measured so far, on the CPU:

* with 3 drafts per pass, an average of 3.17 tokens per pass on a pool of tasks and 2.56 on chat;
* the engine's order with drafting gives exactly the same tokens as without it on the full 64-layer model.

On the wafer, the MTP layer as its own region program ran bit-exact on the CS-3 standalone, and the position tag
(which the release uses for the conversation reset) and the KV pool's tag mode were designed for this rollback. What
remains is the integration: the head's second input, region pipelining and the draft admission in the loop.
Design note: [mtp](mtp.md).

## Dataflow speed

At short context a token takes about 1.4 million cycles, and the cells spend only a small fraction of a block in
multiply-adds; most of a block is wire latency and stages that wait for one another. The levers, with estimates
from the measured stage tables:

* **chunked wavefronts inside a block:** split the vectors so that normalize, multicast, multiply, reduce and the
  row-end work of consecutive chunks overlap (same summation orders, so the same numerics);
* **the folded RMSNorm:** take the norm's reduction off the critical path of every block (it changes rounding, and
  it passes the gate on the tasks tried);
* **a faster attention row end:** wider bands, the K/V quantizer and decode in vector form, shallower trees; at
  long context, the per-position work on the cache PEs;
* **region pipelining:** let region 0 start the next position while the others finish earlier ones. This would make
  prefill about 4 times faster (prefill now runs one position per pass), and would let four conversations share the
  wafer, one per region.

The measured stage tables and the estimates are in [speed-path](speed-path.md).

## Serving

* sampling on the wafer (temperature, top-p) and per-token log-probabilities;
* several conversations at once (per-conversation GDN state and KV pages, at a cost in context per conversation);
* tool calls and structured outputs in the API;
* stop strings and cancelled requests that keep the conversation resident (today they leave tokens on the chip that
  the client does not have, so the next message starts the conversation over).

## Compile and load time

A full-wafer compile takes over two hours and a program load 10-20 minutes, because every PE with different
constants (its routes and role parameters) is a separate program. Turning those constants into data that each PE
reads at start-up would let PEs of one kind share one program, and cut both.

## Open item: the post-EOS position 17,964

Replay positions 17,955 to 17,980 of the long run in the engine emulator from a dump of the wafer's state, to find
out whether the engine's own order produces the wafer's token there
([numerics and quality, section 5](numerics-and-quality.md#5-the-open-item-position-17964)).
