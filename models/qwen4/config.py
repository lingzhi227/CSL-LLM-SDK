"""Qwen4-35B-A3B (text part), Qwen/Qwen4-35B-A3B revision c06f0c19: the numbers every other file reads."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen4_35B:
    layers: int = 40
    period: int = 4                  # layers 3, 7, 11, .. are sparse-attention layers, the others are Gated DeltaNet
    hidden: int = 2048
    vocab: int = 248320
    norm_eps: float = 1e-6
    # residual: four streams of `hidden` values, mixed and injected by a gate of rank 256
    streams: int = 4
    mix_rank: int = 256
    # Gated DeltaNet: 16 query / key heads, each serving two consecutive value heads; state 32 x 128 x 128
    gdn_k_heads: int = 16
    gdn_v_heads: int = 32
    gdn_dim: int = 128
    gdn_conv: int = 4
    # sparse attention: 16 query heads, 2 KV heads of 256 dims, the first 64 rotate
    heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    rotated: int = 64                # pairs (i, i + 32), i < 32
    theta: float = 1e7
    # its indexer: 4 query heads and one key of 128 dims (the first 64 rotate); 4 keys are averaged to one block, the
    # best 512 blocks are read
    index_heads: int = 4
    index_dim: int = 128
    index_block: int = 4
    index_budget: int = 512
    # mixture of experts
    experts: int = 256
    expert_inter: int = 512
    top_k: int = 8
    shared_inter: int = 512
    # n-gram embedding (PLE), added to the streams before layer index 1
    ple_layer: int = 1
    ple_heads: int = 16              # 8 hashed bigram heads, 8 hashed trigram heads
    ple_head_dim: int = 128
    ple_conv: int = 4
    ple_dilation: int = 3
    ngram: int = 3
    ngram_base: int = 10_000_000
    seed: int = 1234
    bos: int = 248044                # also the end-of-text token that separates n-gram contexts (config eos_token_id)
    eos: int = 248044
    max_positions: int = 1048576

    def sparse(self, layer: int) -> bool:
        return layer % self.period == self.period - 1


C = Qwen4_35B()
