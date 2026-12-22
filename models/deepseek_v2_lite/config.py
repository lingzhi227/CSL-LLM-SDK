"""DeepSeek-V2-Lite(-Chat): the one description of the model that the reference, the generators and the checks read.

Values are the checkpoint's config.json (deepseek-ai/DeepSeek-V2-Lite-Chat, revision 85864749) except where a comment says otherwise.
Nothing in framework/ may import this file; it is passed in.
"""
import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ModelConfig:
    name: str = "deepseek-v2-lite-chat"
    revision: str = "85864749cd611b4353ce1decdb286193298f64c7"
    layers: int = 27
    hidden: int = 2048
    vocab: int = 102400
    norm_eps: float = 1e-6                # every RMSNorm, kv_a_layernorm included (its default argument is the same)
    max_positions: int = 163840

    # multi-head latent attention
    heads: int = 16
    latent: int = 512                     # kv_lora_rank: the compressed key / value, one per position, shared by all heads
    nope_dim: int = 128                   # qk_nope_head_dim
    rope_dim: int = 64                    # qk_rope_head_dim; one key of 64 per position, shared by all heads
    v_dim: int = 128

    # YaRN. modeling_deepseek.apply_rotary_pos_emb first permutes (d -> [0, 2, 4 .., 1, 3, 5 ..]): pair i is dims (2 i, 2 i + 1)
    rope_theta: float = 10000.0
    rope_factor: float = 40.0
    rope_original: int = 4096
    rope_beta_fast: float = 32.0
    rope_beta_slow: float = 1.0
    mscale: float = 0.707
    mscale_all_dim: float = 0.707

    # mixture of experts (layers 1 ..); layer 0 is an MLP of `dense`
    dense: int = 10944
    first_moe: int = 1
    experts: int = 64
    top_k: int = 6
    shared: int = 2                       # shared experts, each as wide as a routed one
    intermediate: int = 1408

    bos: int = 100000
    eos: Tuple[int, ...] = (100001,)

    @property
    def slices(self) -> int:
        """Expert-sized slices a MoE layer holds: routed, then shared."""
        return self.experts + self.shared

    @property
    def active(self) -> int:
        """Slices that take part per token; the dense MLP of layer 0, padded with zeros, is as many (8 x 1,408 = 11,264)."""
        return self.top_k + self.shared

    @property
    def score_scale(self) -> float:
        """modeling_deepseek: (128 + 64)^-0.5 times the square of the YaRN attention factor for mscale_all_dim."""
        m = 0.1 * self.mscale_all_dim * math.log(self.rope_factor) + 1.0
        return (self.nope_dim + self.rope_dim) ** -0.5 * m * m


DSV2LITE = ModelConfig()
