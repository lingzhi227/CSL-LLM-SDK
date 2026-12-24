# Roadmap

Today: seven models, each on one wafer, greedy decoding, one conversation at a time, text only but for Inkling 2 Mini, which also takes images; and a study of decoding with GPUs and a wafer together. The order below is
not fixed.

**Models under way** (not in this release)
* Qwen4-35B-A3B (in this release, its gate against the model in its own formats): a faster drafting layer, the slowest stage while a prompt is read (39,000 to 43,000 cycles a
  position, 19,000 to 17,000 tokens/s).
* Inkling 2 Mini with the checkpoint's own draft model: in place of the image encoder, which stands in the only field that is large enough, or on a new floorplan.

**Serving**
* sampling: temperature and the parameters around it, chosen on the wafer
* several users: batches of conversations, scheduled on the wafer
* KV cache offload: a conversation's cache to the host and back
* images for Muse, Gemma 4, Qwen3.8 and Qwen4: [what each of them needs](../models/inkling2_mini/docs/images.md#what-another-engine-needs). Video for none yet
* one service for all models (today Qwen3.8 has its own, and Muse extends the framework's)
* agentic use: longer tool chains that keep the resident conversation (GPT-OSS already calls functions; the model's side is there)

**Scale**
* several wafers: regions or layers on more than one WSE-3, connected over RDMA
* models larger than one wafer's memory: [split decoding](../disaggregation/README.md) has the first measurements of what a wafer should hold next to GPUs
* reinforcement learning: rollouts of many short episodes at wafer speed

**Framework**
* the parts that four or more engines now carry in nearly the same form: the device interface of the host, the numpy twins of the arithmetic, the layout helpers, fast
  reciprocal and square root, reductions with a run-time end, the index of the maximum, the hand-off at the stream PE, the token loop with guesses. They move into
  `framework/` when the models that use them are compiled again, with one table of register numbers so that two modules never share a register.
* more families. Each one should need less new code than the one before; [adding a model](adding-a-model.md) is the method.

**Known limits** of each model are in its own README.
