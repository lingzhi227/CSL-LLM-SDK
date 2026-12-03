# Roadmap

Today: two models, one wafer, greedy decoding, one conversation at a time, text only. The order below is not fixed.

**Serving**
* sampling: temperature and the parameters around it, chosen on the wafer
* several users: batches of conversations, scheduled on the wafer
* KV cache offload: a conversation's cache to the host and back
* one service for all models (today Qwen3.8 has its own)
* agentic use: longer tool chains that keep the resident conversation (GPT-OSS already calls functions; the model's side is there)

**Scale**
* several wafers: regions or layers on more than one WSE-3, connected over RDMA
* models larger than one wafer's memory
* reinforcement learning: rollouts of many short episodes at wafer speed

**Models**
* more families. Each one should need less new code than the one before; [adding a model](adding-a-model.md) is the method.

**Known limits of the two models** are in their own documents: [Qwen3.8](../models/qwen38/README.md#known-limits), [GPT-OSS](../models/gptoss20b/README.md#known-limits).
