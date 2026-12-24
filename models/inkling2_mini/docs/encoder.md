# The image encoder on the wafer

`vit/` is a vision transformer as a region of PEs beside the language model: images' tiles in as bytes, vectors for the language model out. It knows nothing of the model beside it. What it can be: pre-norm layers with
full attention among an image's patches, rotary positions over two axes, a two-matrix MLP with exact GELU, one class token, learned places read with bilinear interpolation, and a merge of 2 x 2 patches into one vector
(two matrices with GELU between). `Shape` in `vit/shape.py` holds the measures; `INKLING` is Inkling 2 Mini's encoder (23 layers, 1,024 wide, 16 heads of 64, MLP 4,096), `SMALL` a tiny one for the simulator.

| file | |
|---|---|
| `vit/shape.py` | measures, who holds what |
| `vit/gen.py` | the layout; `Region(shape, x0, y0)` gives a wafer's generator its tiles, routes and exports |
| `vit/csl/*.csl` | one program per kind of PE; every header says what comes and goes |
| `vit/pack.py` | weights and images in the PEs' formats |
| `vit/twin.py` | the same arithmetic in numpy, bit for bit |
| `vit/host.py` | `OnDevice`: load, encode, times |
| `vit/tests` | `check_twin.py` (twin against a plain f64 transformer), `test_region.py` (simulator against the twin), `state.py` (what every PE waits for, from a core file) |

For Inkling 2 Mini: `encoder.py` (names of the weights, choice between wafer and CPU), `tests/check_region.py` (twin with the checkpoint's weights against the exact encoder), `tests/run_region.py` (CS-3).

## Floor plan

49 x 534 PEs for Inkling 2 Mini: 48 columns of cells and the stream column at their right edge.

| rows | program | holds |
|---|---|---|
| 512 | `cell.csl` | two hidden values per row, a third of a head per column: every weight matrix; keys and values of at most 3 patches |
| 512, last column | `stream.csl` | the residual stream: 2 values of every patch, f32; weights of the norms and the biases of `o` and `down` |
| 2 | `mix.csl` | end of the attention: a head's three thirds together, division by the sum of the weights |
| 16 | `turn.csl` | biases, rotary turn, scale of the queries, GELU |
| 4 | `pixels.csl` | the tiles from the host |
| 1, last column | `norm.csl` | mean and deviation of a batch of patches |

At most 963 tiles (tokens) per image, 1,240 x 1,240 pixels or 1,920 x 800: 241 batches of 16 patches in the stream column (the limit), 3 slots for keys and values per cell. A larger image goes to the encoder on the CPU (`serve/encoder.py`).

## How a layer runs

Patches move in batches of 16. Every PE follows its own fixed sequence and waits only for data, so batches of one step follow each other closely, and the next step starts for a batch as soon as its input is there.

1. **Norm.** The stream PEs send sums of x and x^2 down their column; `norm.csl` returns mean and 1 / deviation; the outputs go along the rows as f16.
2. **Wide products** (keys and values, queries, `up`): a cell multiplies its 2 inputs per patch, the sums run down the column. Below, `turn.csl` adds biases, turns keys and queries, applies GELU.
3. **Keys and values** go north; patch p stays in row p mod 512 of third p / 512 mod 3. All patches of an image lie in the cells, so attention needs no second pass.
4. **Attention.** Queries go north in batches. A cell makes the scores of its own patches, 2^(score) in f32, and adds weight x value; the sums of values and of weights run down the column. `mix.csl` adds the three thirds and divides. There is no pass for the largest
   score: exponents are shifted by -86, which leaves room for a query's largest score from about -20 to 198 bits.
5. **Narrow products** (`o`, `down`): inputs from the south, sums along the row to the stream PE, which adds bias, layer gain and the stream.

After the last layer the merge uses the same two paths: four patches together through the first matrix, GELU, the second matrix, the result stays in the stream column until the host reads it.

## Arithmetic

Weights as in the checkpoint (BF16, exact in f16 after a power of two per matrix). f16 between PEs, f32 in every sum, stream and norm. Distance of the twin's vectors from the exact encoder (f64), relative, with the real weights:

| image | twin of the region | the published BF16 encoder |
|---|---|---|
| small (1 token) | 9.0e-4 | 1.4e-2 |
| grey (20 tokens) | 2.3e-3 | 4.0e-2 |

On the CS-3 (the region alone, real weights) both equal the twin bit for bit, and nine images of the benchmark with 8 to 864 tokens are 1.3e-3 to 1.8e-2 from the exact encoder.

## Speed

On the CS-3, in the whole model with the language model beside it, cycles at 749 MHz from the start to the last result:

| tokens | 20 | 88 | 169 | 352 | 609 | 864 |
|---|---|---|---|---|---|---|
| million cycles | 4.9 | 12.2 | 23.3 | 50.2 | 94.9 | 148.3 |
| ms | 6.6 | 16.3 | 31.2 | 67 | 127 | 198 |
| million cycles, first version | 14.1 | 54.0 | 101.7 | 214.4 | 373.9 | 543.6 |

An image of one token takes 156,000 cycles per layer: the way through 512 rows and the work on a single batch.

The first version needed seven times the estimate, nearly linear: 102,000 cycles per batch and layer, where a cell's work is about 19,000. The reason was one mistake in three places: **PEs that share a line waited for each other's arithmetic.** All rows `turn` and `mix` hear every batch and drop what
belongs to other rows, and they pass the other rows' results north. Each of these transfers is started by a task, and a task cannot start while the main thread computes, for up to 50,000 cycles (GELU of a batch). So the rows worked one after the other.

| what changed (`turn.csl`, `mix.csl`, `cell.csl`) | cycles per layer, 40 tokens | 
|---|---|
| first version | 1,103,000 |
| batches are taken off the line (`intake`) apart from the work on the own one (`work`) | 583,000 |
| passing on is started before the next own work, one transfer for all rows below; own work in slices of one patch, so that other tasks get their turn; sources of the attention sum 4 words apart (two reads per cycle, so twice the speed) | 316,000 |
| 16 rows `turn` instead of 8; `mix` in slices; `@map` in the attention sum | 279,000 |

Measured in the simulator, shape `TIMING`: one head, 16 rows, every PE with the work of the full size. The arithmetic did not change: all results are still the twin's bit for bit. What limits now are the cells: in the attention
phase their one pipeline is close to full.

What the host sends per image counts as well: 10 to 30 ms per MB on a busy user node. The control words were 1.1 MB, 11 words for each of 26,000 PEs; now a cell hears one word (tiles and number of the image) and works out its counts from its place, which is loaded once (`csl/counts.csl`).

**A rule for other programs: whoever hears or passes on a shared line must never be busy for longer than the others can wait.** Long work goes in slices, and transfers for others are started before own work.

## The filling

Inkling pads an image on the right and below to whole tiles, with the value -1 on the scale of the bytes 0 .. 255. Bytes cannot carry it. The host sends 0 there, and the stream PEs add to every patch with filling what is missing: the patch matrix times (-1 - 0) at the filled
pixels, one of 9 vectors (whole or partly filled, in either direction), made by `pack.fill`. The result is that of the f32 pixels, up to the rounding of one addition.

## Beside a language model

* The generator takes a rectangle that no way of the language model crosses (`gen/wafer.py`, `ENCODER`: columns 0 .. 48, rows 294 .. 827 of the wafer; free are columns 0 .. 52, rows 294 .. 879).
* Names: `ctl`, `x`, `stats` ... are shared among all programs; the weights are called `weights` because the language model's `w` has another type.
* The start: a launch goes to every PE of the wafer, and both have `f_run`. Each side starts only when the number in its control words is new: the image's in the region (`pic`), the turn's in the driver. So an image can be encoded while the language model writes.
* `host/device.py` holds a lock per call: the service's threads for images and for tokens share one connection.

## The range of the scores

2^(score - 86) in f32 needs a query's largest score between about -20 (scores more than 19 bits below it then vanish) and 198 (4,097 weights times values up to 10 stay below 2^128). `tests/check_scores.py`, exact encoder: over 72 made images (one color, stripes, boards of single
pixels, noise, up to 500 tokens) and the benchmark's, -14.9 .. 183.9. Both ends are in layer 0, where equal patches meet each other: the scores there depend on the patches alone, and plain areas of any color end at 170 - 184. The other layers stay far inside.
Should an image leave the range all the same, the result is not finite, and `encoder.OnWafer` gives the image to the encoder on the CPU.
