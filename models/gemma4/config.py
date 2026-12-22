"""Gemma 4 26B-A4B (text part), google/gemma-4-26B-A4B-it-qat-q4_0-unquantized: the numbers every other file reads."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Gemma4_26B:
    layers: int = 30
    period: int = 6                  # every 6th layer (5, 11, ..) is a full-attention layer
    hidden: int = 2816
    vocab: int = 262144
    embed_scale: float = 53.0        # sqrt(hidden) rounded to BF16, as the official model computes it
    heads: int = 16
    # window layers: 8 KV heads of 256 dims, K and V projected separately, all dims rotated
    head_dim: int = 256
    kv_heads: int = 8
    window: int = 1024
    theta: float = 1e4
    # full layers: 2 KV heads of 512 dims, K and V from one projection, 1/4 of the dims rotated
    full_head_dim: int = 512
    full_kv_heads: int = 2
    full_theta: float = 1e6
    full_rotated: int = 128          # dims of a head that rotate: pairs (i, i + 256), i < 64
    # feed-forward: a dense MLP and a mixture of experts side by side
    dense_inter: int = 2112
    experts: int = 128
    expert_inter: int = 704
    top_k: int = 8
    norm_eps: float = 1e-6
    softcap: float = 30.0            # of the logits: 30 tanh(z / 30), monotonic, so greedy decoding does not need it
    block: int = 32                  # consecutive inputs of one output row share a quantization step
    bos: int = 2
    eos: tuple = (1, 106, 50)        # <eos>, <turn|>, <|tool_response> (the model waits for a tool's answer)
    max_positions: int = 262144

    def full(self, layer: int) -> bool:
        return layer % self.period == self.period - 1


G = Gemma4_26B()
