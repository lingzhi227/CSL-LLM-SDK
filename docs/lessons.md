# What went wrong, and the rule that prevents it

Facts about the WSE-3, the SDK (2.10.1) and the cluster that cost the engines built so far time, most of them more than one engine. Each line is a rule with its reason. Where nothing
else is said, it was seen on the CS-3. The method is in [adding a model](adding-a-model.md).

## Right in the simulator, wrong on the CS-3

* **No vector operation whose destination overlaps its own source**, except elementwise in place; no accumulation into a destination of stride 0. The simulator orders the reads and writes, the hardware does not. Maxima and sums over a vector are halving folds.
* **Never rebind an input queue while the router can still hold words.** The simulator stops; the CS-3 gives the words to the new color. A lane of hundreds of routers holds a whole packet, so "the sender has finished" says nothing about the receiver. Bind every queue once, at load.
* **An address out of range stops the simulator and returns garbage on the CS-3.** `@assert` does nothing on the hardware either. A FATAL in the simulator that is not understood blocks the CS-3 run.
* **A send without a receiver stalls everything behind it on that color**, and cslc does not check it. Check the routes of the finished wafer, not of its parts (`framework/tools/route_check.py`, and a check that the text of the layout is the planned paths).
* **Times differ.** On the CS-3 a hop costs 2.1 (column) to 2.5 cycles (row) instead of 2.0, the fixed part of a multicast 80 to 90 instead of 37, f16 multiply-add kernels 3 to 7 % more. Place by measured numbers (`framework/gen/collectives.py`).
* **Whoever hears or passes on a shared line must not be busy longer than the others can wait.** A transfer for others is started by a task, and a task cannot start while the main thread computes. Rows that listened to one line worked one after the other, and a region was seven times slower than planned. Take data in apart from the work, start transfers for others first, cut the own work into slices ([how](../models/inkling2_mini/docs/encoder.md#speed)).

## The state a step leaves behind

* **A task activation is a flag, not a count.** Two operations that end close together and activate the same task run it once. One task per asynchronous operation.
* **Whatever can still be pending when the state is reset must find nothing to do.** A task that activates itself for the rest of a step can run in the next one. It then worked on the old packet, and nothing showed until a long prompt made a page need a second chunk.
* **16-bit counters that live across passes wrap.** One wrapped after 2,048 passes, when the longest test had run 91. Reset them per pass, or compare by wrap-safe difference. A debug start value near the wrap lets a short simulation cross it.
* **A blocking `launch()` returns before every PE has run the function**, and the data of the next pass does not wait for it. Fence with a read from every PE whose state changes. A copy to the wafer, too, returns before its data has landed: if another PE starts the work that uses it, read one word back from every PE written to. Without that 27 of 48 answers about large images changed on the CS-3, with it none of 400; the simulator does not show it.
* **A host read of several words is not one moment.** Read counters again after the flag that says they are final.

## Numbers

* **A range measured at a short context is no bound for a long one.** The largest attention score of a head was 37.7 nats over 8,000 tokens, 39.8 over 16,000, 44.4 over 32,000, 45.8 over 64,000. A window chosen at 8,000 overflowed at 130,000, one NaN entered the cache, and every token after it was the same. Check every window at the longest context, let exponents saturate, count what leaves the range, and print the count: it said 259 at 64,000 tokens, where the tokens were still right.
* **Adding to the exponent bits of a zero gives garbage**: a small number when adding, a huge one when subtracting. Keep such factors away from zero.
* **f16 subnormals are exact** in products and conversions (bit for bit on the CS-3). A 4-bit code moved to the right place *is* an f16 number, without a conversion.
* **A NaN never wins a maximum.** Test that the largest logit has left its start value, not that it is no NaN.
* Matching tokens do not prove matching hidden states. Log the top logit of every position from the first build on.

## Descriptors and the compiler

* **The `.stride` of a `mem1d_dsd` has 9 bits with a sign.** Outside of -256 to 255 cslc says nothing and the PE goes to other places, in the simulator too: 300 becomes -212, 562 becomes 50. One engine stored its keys with a stride of 562, the slots of a page: pages of 72 and 100 slots had tested exact, short prompts passed the gate with 1,350 of 1,353 tokens, and no prompt of 8,000 tokens or more had a right answer. `framework/tools/stride_check.py`, also part of `mini_link.py`, computes every stride with the values of the real layout; in a kernel, `comptime { @comptime_assert(S < 256); }` says it earlier. `tensor_access` is refused above 127 by cslc; `mem4d_dsd` is right at 200, 256 and 511 (all of this measured in the simulator).
* **Every concurrent asynchronous operation gets an explicit `ut_id`.** By default queue N uses microthread N, for input and output alike.
* f32 operands and arrays that 32-bit operations touch are aligned: `align(4)`, `align(8)`.
* `@map` over a descriptor is the fastest loop over run-time scalars. Over a register it does not end, or runs off the end of the memory.
* `operand #0 does not dominate this use` is about too many 4-dimensional descriptors in one function, or one used as source and destination. `exceeded register limit`: one inlined instance too many. `Cannot select .. mul`: there is no 32-bit multiplication.
* A relative import is resolved from the tile program's directory, not from the file that has it.
* Symbols of one PE family are exported together and early: the id of a symbol sizes the memcpy tables of every PE that exports it.

## Memory, programs and the load

* **The link of the production size comes before any compile** (`framework/tools/mini_link.py`), with the real values of `--params`.
* **cslc makes one image per program, parameters and routes.** Routes that cross the cells multiply them, in one engine from 2,304 to 18,601, and the load takes about a minute per thousand. Count them before the floorplan is fixed (`framework/tools/elf_model.py`).
* Addresses that the compiler folds can leave 16 bits when the weights reach their full size: `&table[a - b]` with a negative rest. Link at the full number of layers early.

## Simulator

* **Host channels.** With more than one, the simulator dies if there are fewer than two rows per channel, or if the last channel is left with exactly one row (4 channels on 10 rows). It looks like a stalled kernel. `framework/gen/simulator.py` refuses such programs.
* **One directory per simulation**: sim.log and more go to the working directory. After a FATAL the client polls on for hours: watch sim.log. `framework/tools/sim.py` does both.
* A real deadlock ends by itself (`No data movement in the last 50 cycles`). Anything else is busy. Simulations slow down with the number of PEs, and uploads dominate them: few transfers, whole rectangles, the smallest shape with every role.
* A delay made by a busy loop blocks every task of that PE, so it can produce the opposite order of the one wanted. Delay a later stage instead.

## Host and cluster

* Copy-mode transfers in 32-bit words, at twice the speed of 16-bit ones. Streaming: fewer than 32,768 words per call and PE.
* The compile takes the **committed** tree. Commit, then submit. A change of the host or the test needs no compile (`--reuse-only`, `rerun`).
* **The load prints nothing for minutes** (2 to 3 for a region, 25 for 18,600 programs), so it has a limit of its own (`--load-limit`), and the watchdog can be short after it.
* **Look at a stall before ending the run.** The host polls a wafer that answers, so its counters and time stamps can be read. Let the client do that by itself when no result comes for a while.
* **No web proxy between the client and the CS-3.** The SDK's client follows an exported `https_proxy`. A load says nothing for 20 minutes, and through ALCF's proxy its answer never came: the client waited 47 minutes on a connection without a byte. Unset the variable for every program that opens the CS-3 (`models/inkling2_mini/host/device.py` does it itself).
* SIGTERM on the client does not always end the cluster job. `csctl get jobs --my-jobs` says whether it still holds a system.

## The reference

* **Hours of CPU reading need a saved state, and a mark that says what really happened.** A job was killed by the kernel after two hours with nothing saved, and the script behind it wrote "done" whatever the exit code was. `framework/accept/gate.py` keeps states and writes the mark only with a verdict.
* Map the weights read-only from the checkpoint: 1.7 GB of private memory instead of 33.
* The reduction order of the reference comes from the generated plan; otherwise thousands of values differ in the last bit and look like a fault of the wafer.
* The reference itself moves a little with its chunk size and thread count at long contexts. Fix both, and report strict equality beside the tolerance.
