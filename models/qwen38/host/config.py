"""Model constants from the checkpoint's config.json and generation_config.json."""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    hidden: int               # 5120
    vocab: int                # 248,320
    layers: int               # 64
    layer_types: tuple        # "linear_attention" (GDN) or "full_attention", per layer
    rms_eps: float            # 1e-6
    eos_ids: tuple            # generation stops at any of these (248046 <|im_end|>, 248044)

    @classmethod
    def load(cls, model_dir):
        root = Path(model_dir)
        text = json.loads((root / "config.json").read_text())["text_config"]
        gen = json.loads((root / "generation_config.json").read_text())
        eos = gen["eos_token_id"]
        return cls(hidden=text["hidden_size"], vocab=text["vocab_size"],
                   layers=text["num_hidden_layers"], layer_types=tuple(text["layer_types"]),
                   rms_eps=text["rms_norm_eps"], eos_ids=tuple(eos if isinstance(eos, list) else [eos]))
