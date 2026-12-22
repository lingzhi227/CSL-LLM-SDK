# Lessons

What cost time in this engine or would have. The lessons of the earlier engines: [the repository's lessons](../../../docs/lessons.md).

## How the work went fastest

* **Small wafers and single full-size regions on the CS-3 instead of big simulations.** A region compiles in 2 minutes, the whole wafer of 14 regions in 16 (one layout statement per kind of region, so equal PEs share an image; 2.6 MB of layout text). The simulator does 340 cycles per second with 440 PEs and 70 with 2,100:
  good for one block, hopeless for a loop. A wait for a free system is shorter than a simulation of a loop.
* **The host polls, it does not wait for a launch.** A test that stalls can then still read every region's state (`host/wafer.py state`: position and pass of every stream line, how far each is). The first stall of the loop was explained by its first dump: positions left the loop after two passes instead of three.
* **Twin first, bit for bit, on the device's own order of operations.** After a change of the arithmetic, change the twin in the same edit; a difference is then always a bug and never a question.
* **Real weights early.** The twin with real weights against the reference model found the scales (`tests/check_twin.py`, `experiments/E1-numerics`) before the first run.
* **Trace before tuning** (the simulator's instruction trace, per PE and function): what was slow was never what the model said: a table of tanh (2,250 cycles per gated attention block, 560 in f16 arithmetic), a copy loop of 6 numbers that the compiler had turned into a library call (230 cycles),
  two operands in the same memory bank (half speed), descriptors built at run time (6 cycles and 6 instructions per operand).
* Critical path first: in every PE that others wait for, make what can be made ahead ahead of time, and let the critical step find its operands in fixed buffers. Mixing of the states in two parts, bundles in two parts and the stream PE's `ahead` task took the period of a visit from 19.5 to 17.1 thousand cycles in the small wafer.

## CSL and cslc 2.10.1

* No arrays of pointers; no `@fmins` (max, change of sign, max); `@zeros` does not take bool.
* An `if` expression that chooses between two pointers inside a function can crash the compiler (`toPointerType`): use statements. `const` pointers made with `@ptrcast` do not work at compile time; `f()[i]` needs a temporary.
* `tensor_access` only on arrays of the same module or on pointers that are compile-time parameters; otherwise `base_address`. Constants in it are i16: literals, not u16 constants.
* A fabric descriptor's `.extent` must be known at compile time in an inlined function's parameter (`comptime n`), or set with `@set_dsd_length`.
* Strides of memory descriptors stay below 256: larger ones compile and silently access other places (rule 11 of `design.md`; mem1d stride literals are i8).
* `@sub16(scalar - vector)` does not exist: `xor 0xFFFF`, then add.
* Relative imports are resolved from the tile program's directory, not from the module's: modules shared with tests take their helpers as parameters.
* mem4d descriptors as arguments must be `comptime`; more than about nine of them in one function fail with "operand does not dominate". All descriptors known at compile time share 1 KB (`data.lo doesn't fit in 1024 bytes`): fewer versions of a comptime function.
* `for (@range(..)) |i| { a[i] = b[i]; }` becomes a call of memcpy with about 230 cycles whatever the length; a vector move takes 15.
* f32 multiplications read two operands per cycle only if they lie 2 or 4 half-words (modulo 8) apart.
* A switch-controlled color (the router's scores, one PE's words after the other's) needs its position cleared at the end of every block.

## Simulator and host link

* At least twice as many rows as host channels; one working directory per simulation; every host transfer costs 1,000 to 2,000 cycles whatever its size: whole-block uploads, tables as constants of the programs.
* "loaded" is printed before the uploads have really finished.

## Arithmetic

* Sums that only depend on finished states, and their softmax, can wait for the last one: `C_j = e_j / (s + y)` with everything but y made before.
* tanh as a rational function in f16 (largest error 2e-3) does not show in the model's choices (E1); neither does the degree-3 polynomial of 2^x.
* Measure a claim about error sources on more than one text: one text blamed the polynomial, five cleared it.
