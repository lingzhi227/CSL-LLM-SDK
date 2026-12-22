# What cost time

What this model taught, from its records. Rules that every engine shares are in the SDK's [lessons](../../../docs/lessons.md); the runs are in [results](results.md).

* **A route must come after its PE's program in the layout text.** The first compile of the whole wafer (wafer-hw-001) was refused because a PE's route stood before the statement
  that gave the PE its program. `gen/order.py` writes every program first, and `tests/check_layout.py` checks it with the rest of the text.
* **A pace that keeps a hazard away also hides it.** The driver fed a prompt token every 45,000 cycles, and every test passed. Two parts relied on that pace without saying so. The drafting layer's
  ring of 8 positions was overwritten when layer 39 got further ahead (wafer-hw-009, at 36,000 cycles; a one-PE model had said that a faster pace would only cost drafts). With that
  mended, a run without any pace gave other tokens and then stopped (wafer-hw-013): the n-gram table's answers stood in routers that the next request switches. Both places now hold
  the sender back or have room for every token under way ([vocab](vocab.md), section 5, [ngram](ngram.md)). A stage is right when it is right at any speed of its neighbours, so
  the tests feed as fast as the sender can and let the receiver wait (`tests/test_ngram.py`, piled up; `tests/run_wafer.py --paces 0`).
* **Routes that differ from region to region multiply the program images.** The first whole-wafer build had 56,178 PE programs and took about 60 minutes to load. With the cells
  setting their own lines' routes at run time (and, in the same build, the GX split and one product loop for all matrices) it has 24,911 and loads in about 29 minutes; one GDN region
  at N = 128 went from 994 programs to 282. Count them before the floorplan is fixed.
* **The simulator dies when the host is silent.** The SDK's memcpy controller gives up after some 20,000 to 40,000 simulated cycles without a word from the host, whatever runs on the
  PEs, and the death looks like a stalled kernel or a crash (signal 11, "could be a kernel stall"). The tests read at least every 0.5 s (`tests/micro/run_silence_vocab.py` shows it on
  two PEs).
* **Bank conflicts cost less on the CS-3 than in the simulator.** Keeping the two f32 sources of a multiplication in different memory banks saved 262 cycles of a GDN pass in the
  simulator (17,324 -> 17,062) and 116 on the CS-3 (23,409 -> 23,293). Measure on the CS-3 before counting on a gain from the simulator.
* **A launch overtakes uploads on the CS-3.** ngram-hw-001 lost answers because its first request followed its uploads directly; in the simulator the order held. Every loader reads
  back what it wrote before the first launch ([design](design.md), rule 8).
* **A pending write outlives a step.** The pool writes a complete block at the beginning of the next step; when a test loaded other contents in between, the stale block landed in
  them (qsa-hw-001, wrong at 2,044 and inside a burst at 16,380). `f_init` drops it now ([qsa](qsa.md), section 5).
* **Leave the room above, not below.** Layers packed with default exponents gave NaN in layers 6 and 37, so the exponents came from the largest values over six chat texts, 16 times
  room above them. That was not enough: behind several `<|endoftext|>` and a new word the model itself makes streams a hundred times larger than in any chat (31,000 against 157 in
  layer 29), and a reply that went on behind its end turned to NaN there. The largest value cannot be known from texts; the smallest streams can, they are those of ordinary tokens. The
  exponents now follow the smallest ones, and everything else is room above (`tools/region_ranges.py`, [design](design.md), section 2). They are data: no compile.
* **Test behind the end.** That NaN showed only when a test let replies run on behind their stop token (wafer-hw-017). A reply's last token is a good place to begin a test, not to end it.
* **A number that is not finite spoils what follows.** The driver stops a turn whose logits are not numbers (`vcnt[8]` = 4), but the state of the GDN layers keeps the NaN. The
  service begins the next request at position 0 then (`serve/main.py`), whatever its text has in common with the last one.
* **Hide what does not exist by setting it, not by adding to it.** The attention gave positions that do not exist yet a score by adding -1e9 to whatever the slots' old contents
  made. That holds for finite leftovers, and every test had finite ones. After a conversation that ended in NaN the leftovers were infinite, and later conversations had a wrong token
  here and there, first seen as one odd reply in a run of thousands. It was found by repeating that reply behind the conversation that had come before it (`tests/soak.py --bad`), and
  the first layer whose trace differed named the program ([qsa](qsa.md), section 5).
* **Evaluation text must be in the model's exact chat format.** One blank line after `</think>` derailed the exact model itself (3.4 nats per token), so the first batch of the precision
  study compared every chain with chaos ([E1](../experiments/E1-precision/README.md)).
* **A system can hang a program that runs on the others.** wafer-hw-007 hung on cer-anl-wse002-cs-sy02 after every part was read back; the same artifact ran on another system. Before
  blaming the code for a hang, look at which system the run had (the SDK's `run_meta.json`).
