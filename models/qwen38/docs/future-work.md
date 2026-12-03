# Future work

What could come next, with what has already been built or measured toward it. Nothing here is part of the release,
and the estimates are estimates.

## Done in rc3

* **About 44K positions:** far KV pools in strips between the regions, and the embedding table moved into the
  regions' compute cells: 44,352 positions ([architecture §5 and §7](architecture.md)).
* **Speculative decoding with the MTP layer:** the MTP region drafts 3 tokens per pass, the regions verify them,
  and the head keeps the run that agrees ([architecture §6 and §11](architecture.md)). Open: the MTP layer sees
  the last 1,664 positions only, and a reply cannot be stopped mid-way in this mode.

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
* **region pipelining:** rc3 lets the regions work on up to 4 positions of a turn at once (prefill and verify); four
  conversations sharing the wafer, one per region, remain future work.

The measured stage tables and the estimates are in [speed-path](speed-path.md).

## Serving

* sampling on the wafer (temperature, top-p) and per-token log-probabilities;
* several conversations at once (per-conversation GDN state and KV pages, at a cost in context per conversation);
* tool calls and structured outputs in the API;
* stop strings and cancelled requests that keep the conversation resident (today they leave tokens on the chip that
  the client does not have, so the next message starts the conversation over), and stopping a reply mid-way with
  speculative decoding.

## Compile and load time

A full-wafer compile takes 1.5 to 2.5 hours and a program load 10-20 minutes, because every PE with different
constants (its routes and role parameters) is a separate program. Turning those constants into data that each PE
reads at start-up would let PEs of one kind share one program, and cut both.

## Open item: the post-EOS position 17,964

Replay positions 17,955 to 17,980 of the long run in the engine emulator from a dump of the wafer's state, to find
out whether the engine's own order produces the wafer's token there
([numerics and quality, section 5](numerics-and-quality.md#5-the-open-item-position-17964)).
