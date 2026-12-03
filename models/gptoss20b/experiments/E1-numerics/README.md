# E1: numerics of the wafer chain against the exact model (CPU, 2026-12-02)

Question: is the engine's chain (docs/design.md section 4) at least as close to the f32 model ("golden") as the official BF16
chain? And how often do near-ties in the router change the experts?

`make_transcripts.py` writes greedy transcripts of the official chain on five harmony prompts (chat, code, math, Chinese, JSON; 3,624
generated tokens; it first reproduces the known pair `Hello` -> 11 -> 5922). `compare.py` runs all three chains of
`models/gptoss20b/ref/model.py` over them (teacher forcing). `ranges.py` measures value ranges.

Distance from golden (`results/compare.json`):

| | official BF16 | engine |
|---|---:|---:|
| routings (98,664) whose top-4 set differs | 3.81 % | 0.72 % |
| generated positions whose argmax differs | 40 of 3,624 (1.10 %) | 7 (0.19 %) |
| mean KL(golden, chain) of the next-token distribution | 6.9e-4 | 7.6e-5 |
| last-layer relative L2 of the hidden vector, by text | 2.4 - 5.8 % | 0.4 - 1.3 % |

* The engine chain is about 5 times closer on every measure. Every token that differs has a golden margin below 0.36 logits.
* The official chain picks another expert set than golden in 3.8 % of the routings, so it cannot serve as the yardstick for the
  wafer; golden does. Engine against official differs as much as official against golden does.
* The scores exceed the sink logit by at most 33 nats (f32's exponent range allows ~88), so the softmax can be scaled by the sink
  without exchanging a maximum.
* Ranges (`results/ranges.json`): the first token of every text carries an activation of 152,744 in channel 172 from layer 7 to 17, and
  the final norm's input reaches 180,105: both above f16's 65,504. The A-phase input is therefore f16(h scale 2^-6).

The engine chain here is the arithmetic of csl/mid.csl (fixed-point clamp, interpolated table, f16 products) and the planned attention
core; summation orders are torch's, not the wafer's.
