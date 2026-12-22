# Design: where should the KV cache of a decoding LLM sit?

A wafer's SRAM is fast because it sits next to every core, and scarce for the same reason: weights, KV cache and compute share one area. When a conversation
outgrows it, the question is not "wafer or GPU" but which part of the KV cache stays on the wafer. This page describes the placements that were studied, the
model of a decode step, the path between the machines hop by hop, and how a composition of separately measured parts is checked against coupled runs.
Labels as in the [README](../README.md#labels).

## 1. The claim and how it can fail

The KV scan of every model was measured on a CS-3 and on A100s, and a placement rule was derived with two numbers: how many layers keep their whole KV cache on
the wafer (k), and how many positions of the other layers stay on the wafer (c). The round trip R of the link decides which number matters:

> A whole layer on the wafer is worth it as soon as one crossing, with the start of the GPU's scan, takes longer than the wafer's own scan of that layer:
> **R + f > w**. The GPU's bandwidth cancels.

Where everything fits on the wafer, leave the GPU out.

| Hypothesis | Outcome | It would have failed if |
|---|---|---|
| H1: moving a *whole* scan to a GPU never beats the wafer while the cache fits | holds on one A100, 40 and 80 GB, three models, every context. **Does not hold for four A100 that divide the heads:** Qwen3.8 at 44K, 91 µs plus 12 µs of messages against 111 µs on the wafer [measured]. for GPT-OSS the wafer stays far ahead (117 against 30 µs at 130K) | a GPU scan were faster than the wafer's |
| H2: filling the SRAM first is never worse than giving the GPU everything | true in the model by construction; 2 to 12 ms per token gained at 65K to 130K tokens for links up to 1 ms [composed] | the merge, or the wafer's wait for the GPU, cost more than the gain |
| H3: whole layers beat shared layers when R + f > w | derived; checked in the border experiments X4 and X4b [measured, clock as the wafer] | the border were far from w - f |
| H4: measured parts predict a coupled step | holds on the GPU, host and network side: 224 coupled runs of G4a/G4b, largest error 1.5 %, the best placement predicted in 56 of 56 cases, predictions written before the runs. Open on the wafer side (W4) | an error above 10 % |
| H5: cooperation per block of tokens (drafting, split f) tolerates millisecond links | the link side holds (1.7 ms measured on the SDK path); acceptance measured for GPT-OSS-120B ([bigmodel.md](bigmodel.md)) | the drafts were too seldom right |

## 2. Models and placements

Only models that run completely on one CS-3 with checked tokens.

| | Qwen3.8-27B | GPT-OSS-20B | DeepSeek-V2-Lite |
|---|---|---|---|
| Layers with a growing KV cache | 16 of 64 | 12 of 24 | 27 of 27 (latent) |
| State of fixed size | 48 Gated DeltaNet layers, 159 MB per conversation | 12 window layers, 3.3 MB | none |
| Feed-forward | dense | 32 experts, 4 active | 64 + 2 experts, 6 + 2 active |
| Share of the wafer given to the KV cache; one layer's scan | 5.5 %; 0.84 TB/s at 44K | 36 %; 8.8 TB/s at 130K | 29 % |
| Role | the main case: its KV cache outgrows the wafer at 44K tokens | its cache fits up to the model's limit; the case where a split does not pay for one conversation; the first state transfer | no fixed state; one crossing per layer, the worst case for a link |

| Placement | On the wafer | On the GPU | Round trips per token | Channel |
|---|---|---|---|---|
| a | everything | nothing | 0 | none |
| b | nothing | everything | 0 | none |
| c | decoding | prefill | 1 per request | store and forward: 0.2 to 3.4 GB, once |
| d | FFN or experts, norms | every attention or recurrent mixer | one per layer: 64 / 24 / 27 | kept open |
| e-all | everything except the growing KV | all KV scans | 16 / 12 / 27 | kept open |
| **e-position** | in each layer, the positions that fit | the other positions, scanned at the same time, merged on the wafer | 16 / 12 / 27 | kept open |
| **e-layer** | all KV of k layers, and what fits of the others | the rest | N - k | kept open |
| f | a drafter (GPT-OSS-20B) | a larger model that checks the drafts (GPT-OSS-120B) | one per block of drafts | kept open, token ids only |
| 2W | two wafers, layers divided | nothing | 2 | modelled only, as the baseline one should compare with |

The message of a shared layer (Qwen3.8): the query out, 12,288 B, or 16,384 B if the new token's key and value also live on the GPU; per head the largest score,
the sum and the weighted value back, 12,480 B. One crossing per layer is enough whatever the cut (`vdd/merge.py`, tested). New tokens: the wafer keeps the newest
positions and hands older ones over in blocks between tokens, so that appending is not on the critical path. Placement c combines with all of e: prefill leaves
the KV cache on the GPU, and only the part that belongs on the wafer moves.

**Two ways to use the channel.** *Kept open* (d, e, f): both programs run all the time; data arrival starts the work on the wafer, a polling kernel or a launch
starts it on the GPU; latency and the number of crossings count. *Store and forward* (c): one side finishes, the state is written, moved and loaded, and the other
side starts; bytes and load time count. Only store and forward ran on the real machines.

## 3. The path, hop by hop

| Hop | Number | How it was isolated | Run |
|---|---|---|---|
| GPU cores, caches, HBM | scan times at every context | CUDA events; a plain read of the memory as the limit | `g2-*` |
| Start a GPU and see it finish | 5 to 8 µs with a CPU thread; a polling kernel is not faster with messages of this size | the same kernel pipelined and one at a time | `g2-*`, `g3-*` |
| GPU to the network card, directly or through CPU memory | directly saves 6 µs of 26 between two nodes | the same echo from GPU memory and from CPU memory | `g3-net-001` |
| Network card to network card | 6.9 µs for 8 B, 10.7 µs with the messages of a shared layer, round trip, MPI over Slingshot | two nodes, 8 B to 1 MB | `g3-net-001` |
| NERSC to ALCF | 46 ms round trip (TCP connect, measured once) | never part of a claimed system; only to move real states | |
| Host to wafer through the SDK | 1.45 ms for 4 B, 1.6 to 2.0 ms with real messages | echo at 1, 32 and 320 PEs; sizes up to 1 MB: flat up to 20 KB, so a fixed software cost | `w2-001` |
| Host to wafer, any other path | unknown to us. MeshRT reports about 7,000 cycles (9 µs) per host round trip on a CS-3 without naming the path | **a free parameter**, 9 µs to 1.7 ms | |
| Edge of the wafer to the PEs that need it | about 5.5 µs per round trip [derived from a hand-off of the same size over 250 hops] | cycle counters on the wafer | Qwen3.8 records |
| Inside the KV pool | a fixed part plus about 541 cycles per position and page (Qwen3.8) | cycle counters, production program | CS-3 records |

The figures cover the whole range of the free parameter, so nothing depends on guessing it. Each interval is measured with one clock on one side (round trips
only), so no clocks of different machines have to agree.

## 4. Model of a decode step

N layers with a growing cache; t_w(x) and t_g(x) the measured times to scan x positions on the wafer and on the GPU; R one round trip.

    t_token(k, c)  =  t_0  +  k t_w(n)  +  (N - k) max{ t_w(c),  t_g(n - c) + R }        with   k n + (N - k) c  <=  N C

n is the context, t_0 the wafer's time for everything but the KV scans, C the positions per layer that fit when the area is shared equally. k = 0, c = 0 is
placement e-all; k = 0 is e-position; k > 0 is e-layer. The wafer's t_w follows the positions per page of the pool, so a layer with more pages scans more
positions in the same time plus a longer way. `analysis/placement.py` minimises over k and c.

**The rule.** With the SRAM full in both cases the GPUs scan N (n - C) positions per token whatever k is. With the GPU's scan written as g(x) = f + s x, the
token times differ by k (R + f - w): a whole layer pays as soon as R + f > w (`analysis/border.py`).

    R(m)  =  o_w(m)  +  2 L  +  (m_up + m_down) / B  +  o_g

o_w: the wafer's part (owner PE to the edge and back), measured. o_g: the GPU's part (from the message's arrival to the kernel's start, and from its end to
the send), measured. L, B: latency and bandwidth of the link, free parameters, shown as axes.

Throughput with M conversations interleaved, where other conversations hide the latency:

    tokens/s = min{ M / t_token(k, c),   1 / (busy time of the slowest wafer region),   n BW_eff / (N * KV bytes per position * c) }

The wafer engines serve one conversation. Every result with several users on one wafer is therefore modelled, or measured with a clock as the wafer that
assumes interleaving; this is said wherever it is used.

## 5. How the composition is checked

Four rules for everything that is put together from parts:

1. **Change one hop at a time** and take the difference. A hop without its own number is a free parameter and an axis of a figure, not a constant.
2. **Bound from both sides.** "It does not pay" is shown with everything in favour of the split (link 0, plain memory speed). "It pays" is shown with everything
   against it (the slowest measured hop, the best GPU baseline, merge and wait counted). What holds only in between is reported as depending on the link.
3. **Predict first, then run.** The prediction is written from the parts alone before the coupled job starts, and kept (`data/derived/*_prediction.csv`).
4. **Real tokens wherever a state or an answer moves.**

There is no coupled wafer-GPU system to compare with, so each half of the composition is closed with a real machine on one side and a stand-in on the other:

1. **Two real GPUs, an added delay (G4a).** One GPU plays the wafer: it runs everything except the moved scans and scans its own share. The other scans the rest.
   Delays of 0 to 1,000 µs per crossing, four placements, two contexts. This tests the formula and the rule, not the wafer.
2. **Real GPUs and a real network, a clock as the wafer (G4b, X2, X1, X4, X4b).** A process on another node takes the wafer's place: it waits for the measured
   wafer times, sends messages of the right size and receives real answers. GPU scans, projections and the Slingshot network are real.
3. **A real wafer, recorded GPU answers (W4, not built).** The wafer would run its real program while edge PEs return the attended values of a reference run after a
   programmed delay. This is the missing half.
4. **The state transfer (G6, V1, V2).** A state computed on a GPU is moved, loaded on the wafer and its tokens are checked. This shows that formats and positions
   are right ([state-transfer.md](state-transfer.md)).

Acceptance, fixed before the runs: prediction within 10 %; for X2 and X1 a median error of at most 3 % and a largest of at most 10 %. Every failure is shown.

**Token check.** The same gate as the released engines: at every generated step the wafer's token is the reference's first choice, or its second choice at most
0.5 logits below. The reference is the f32 model.

## 6. Not built, and what each would add

| Id | What | Would show |
|---|---|---|
| W4 | one region, then the whole GPT-OSS program, with the KV pool replaced by edge PEs that return recorded attended values after a programmed delay | that a real wafer waits and continues at the composed time, with real tokens |
| W6 | two or more conversations interleaved on the wafer | everything about users per wafer; it decides how many wafers a cluster needs |
| V3 | later turns: only the new part of the state moves, or the wafer reads the new tokens itself | the agent case after the first prompt |
| V4 | the state transfer for Qwen3.8: recurrent state, convolution history, FP8 KV cache | the model where loading is faster than the wafer's own reading |
| V5 | real tokens with virtual time for placement e: the wafer sends its query, a GPU scans and answers | a split with correct tokens and nothing replayed (12 crossings per token over 46 ms: correct, but slow) |
| X3 | the same tables for newer GPUs, with a start term and a byte term | how the borders move on hardware newer than the A100 |

## 7. Threats to validity

| Threat | What was done |
|---|---|
| The two sides were never coupled | section 5; plain labels everywhere; no single speed-up number |
| The wafer engines are ours, not Cerebras' production software, which is faster | the study is about where the time goes in an open, published engine; MeshRT's numbers are named next to ours |
| Why not simply a second wafer? | the baseline 2W is modelled and shown; it is faster than one added A100 beyond 65K tokens. The GPU's argument is capacity per device |
| A wafer and a GPU do not cost the same | the time of one conversation is compared, not cost or energy; the number and kind of devices stand in every table |
| The placement map rests on a wafer program with a re-divided KV pool that does not exist | the price of a bigger pool is measured for a pool alone (516 pages); what a whole program adds is not, so the border is a band |
| The A100 is old | 40 and 80 GB cards measured; newer GPUs left as X3 |
| A GPU baseline too weak | PyTorch eager, PyTorch as CUDA graphs, `scaled_dot_product_attention`, our own CUDA kernel, vLLM; the best counts; lower bounds beside the measurements |
| One conversation at a time on the wafer | throughput with several users is modelled or measured with a clock that assumes interleaving, never claimed as a wafer measurement |
| The number formats differ on the two sides | both KV formats reported; the token check uses the format that is really used |
