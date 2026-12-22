"""Loads official/*.py (written for a newer transformers) on transformers 5.6.2: the text model and the drafter only, unchanged apart from their imports and the cache's argument name."""
import re
import sys
import types
from pathlib import Path

import torch
import transformers
from transformers import cache_utils, masking_utils, modeling_outputs

SRC = Path(__file__).resolve().parents[1] / "ref" / "official"


class _Cache(cache_utils.DynamicCache):
    def get_query_offset(self, layer_idx=0): return self.get_seq_length(layer_idx)            # new in the later version


class _View:
    """5.6.2 asks the cache for `get_seq_length` where the later version asks for `get_query_offset`"""
    def __init__(self, c): self.c, self.is_compileable = c, False
    def get_seq_length(self, layer_idx=0): return self.c.get_query_offset(layer_idx)
    def get_mask_sizes(self, n, layer_idx): return self.c.get_mask_sizes(n, layer_idx)
    @property
    def is_sliding(self): return self.c.is_sliding


def _mask(f):
    return lambda cache=None, **kw: f(past_key_values=None if cache is None else _View(cache) if hasattr(cache, "get_query_offset") else cache, **kw)


class _Output:
    def __new__(cls, last_hidden_state, cache=None): return modeling_outputs.BaseModelOutputWithPast(last_hidden_state=last_hidden_state, past_key_values=cache)


def _patch(text, config_module):
    text = text.replace("from __future__ import annotations", "")
    for a in ("cache_utils", "masking_utils", "utils.deprecation", "vision_utils", "modeling_outputs"):
        text = re.sub(rf"from \.\.\.{re.escape(a)} import (\([^)]*\)|[^\n]*)\n", "", text)
    text = re.sub(r"from \.\.\.utils\.generic import [^\n]*\n", "from transformers.utils.generic import is_flash_attention_requested, merge_with_config_defaults\n", text)
    text = text.replace(", slice_logits_to_keep", "").replace("from ..auto import AutoModel", "from transformers import AutoModel").replace("from .configuration_", f"from {config_module}_").replace("from ...", "from transformers.")
    return text


def _shims():
    return dict(Cache=cache_utils.Cache, DynamicCache=cache_utils.DynamicCache, create_causal_mask=_mask(masking_utils.create_causal_mask),
                create_sliding_window_causal_mask=_mask(masking_utils.create_sliding_window_causal_mask), create_bidirectional_mask=_mask(masking_utils.create_bidirectional_mask),
                create_bidirectional_sliding_window_mask=_mask(masking_utils.create_bidirectional_sliding_window_mask), deprecate_kwarg=lambda *a, **k: lambda f: f,
                BaseModelOutputWithPast=_Output)


def _load(name, text, **more):
    m = types.ModuleType(name)
    m.__dict__.update(_shims(), __file__=__file__, **more)                                  # transformers opens the file of a model class
    sys.modules[name] = m
    exec(compile(text, name, "exec"), m.__dict__)
    return m


def target():
    """module with MuseGlimmerTextConfig and MuseGlimmerTextModel"""
    _load("muse_configuration_muse_glimmer", _patch((SRC / "configuration_muse_glimmer.py").read_text(), "muse_configuration"))
    text = (SRC / "modeling_muse_glimmer.py").read_text()
    text = text[:text.index("def apply_rotary_pos_emb_vision")]                              # what follows is the vision model
    text = text[:text.index("@auto_docstring\n")] + text[text.index("class MuseGlimmerRMSNorm("):]      # the multimodal output classes
    return _load("muse_modeling", _patch(text, "muse_configuration"))


def assistant():
    """module with MuseGlimmerAssistantConfig, MuseGlimmerAssistantModel and DFlashCache"""
    _load("muse_configuration_muse_glimmer_assistant", _patch((SRC / "configuration_muse_glimmer_assistant.py").read_text(), "muse_configuration"))
    c = types.ModuleType("muse_cache")
    c.__dict__["DynamicCache"] = _Cache
    exec(compile((SRC / "dflash_cache_utils.py").read_text(), "dflash_cache_utils", "exec"), c.__dict__)
    return _load("muse_assistant_modeling", _patch((SRC / "modeling_muse_glimmer_assistant.py").read_text(), "muse_configuration"), DFlashCache=c.DFlashCache)


assert transformers.__version__ == "5.6.2", transformers.__version__
torch.set_grad_enabled(False)
