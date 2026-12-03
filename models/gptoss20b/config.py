"""GPT-OSS-20B: the one description of the model that the reference, the generators and the checks read.

Values are the checkpoint's config.json (openai/gpt-oss-20b, revision 6cee5e81) except where a comment says
otherwise. Nothing in framework/ may import this file; it is passed in.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ModelConfig:
    name: str = "gpt-oss-20b"
    revision: str = "6cee5e81ee83917806bbde320786a8fb61efebee"
    layers: int = 24
    hidden: int = 2880
    vocab: int = 201088
    norm_eps: float = 1e-5
    max_positions: int = 131072

    # attention
    q_heads: int = 64
    kv_heads: int = 8
    head_dim: int = 64
    window: int = 128                    # sliding layers: positions t-127 .. t
    sinks: bool = True                   # one learned logit per query head in the softmax denominator

    # YaRN rotary embedding
    rope_theta: float = 150000.0
    rope_factor: float = 32.0
    rope_original: int = 4096
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0

    # mixture of experts
    experts: int = 32
    top_k: int = 4
    intermediate: int = 2880
    swiglu_alpha: float = 1.702
    swiglu_limit: float = 7.0
    weight_block: int = 32               # MXFP4: one power-of-two scale per 32 consecutive inputs of a row

    # tokens
    eos: Tuple[int, ...] = (200002, 199999, 200012)   # <|return|>, <|endoftext|>, <|call|> (generation_config.json)

    def full_attention(self, layer: int) -> bool:
        """config.json layer_types: even layers slide, odd layers attend to everything."""
        return layer % 2 == 1

    @property
    def q_per_kv(self) -> int:
        return self.q_heads // self.kv_heads


GPTOSS20B = ModelConfig()
