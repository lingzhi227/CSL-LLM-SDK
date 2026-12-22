# What cost time

What this model taught, in the order of the cost. Rules that every engine shares are in the SDK's [lessons](../../../docs/lessons.md).

* **Two-level sums need a task between their two parts.** If the PE is busy with a long task at that moment, the whole line waits. Overlapping work with a reduce only pays when no long
  task starts between its start and its end; the cells split their work for it, and `csl/reduce.csl` has a hook, `free()`, that says when long work may start. Without that rule the
  overlapped feed-forward block was hardly faster on the CS-3 than the plain one. Nothing in the simulator at small size shows this; the stage times of a full-size region do.
* **A descriptor stride of 562 wrapped without a word** from the compiler or the simulator (the full pool stored K with the 562 slots of a page as its stride, so full attention saw an eighth
  of every key, and only long prompts showed it); it was fixed before `wafer-hw-004`, and the SDK now checks every stride with the real parameters in `framework/tools/mini_link.py`.
* **A task activated by several operations runs once** when two of them end together. One task per operation.
* **Integer arithmetic on the exponent of an f32** is fine until the number is 0.
* **A division is a library call of 250 cycles.** Four Newton steps are 30 (`csl/fmath.csl`).
* **Setting up descriptors costs more than short vector operations.** Loops whose inner part is one vector operation per element of a `@map`, with the descriptors set outside, took the full
  pool from 230 to about 110 cycles per position and page (`csl/fkernels.csl`).
* **Overlapping is not free.** The window pool's softmax was also built one query head at a time, so that the cache PEs could work on the first head while the softmax PE made the weights of
  the second: 3,302 cycles per step instead of 3,008, because every head pays the fixed costs of the vector operations again (573 cycles for 19 slots). The two heads stay together.
* **A time stamp costs about 20 cycles**, and a long task between two messages costs as much as it lasts. Both are compiled out of the closed loop (`LOOP`).
* **Routes that cross the cells multiply the program images**: the hand-offs between regions took the cells from 2,304 images to 18,601, and the load takes about a minute per thousand
  ([design, section 7](design.md#7-hand-offs)). Count them (`framework/tools/elf_model.py`) before the floorplan is fixed.
* **The simulator dies with too many host channels for the rows** of a program, and it looks like a stalled kernel. The rule is in `framework/gen/simulator.py`, which the generators use.
