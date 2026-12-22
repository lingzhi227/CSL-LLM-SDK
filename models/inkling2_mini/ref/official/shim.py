"""Loads modeling_inkling2_loop.py with stand-ins for what it imports from Transformers: decorators that do nothing, an eager attention interface, no caches. Enough for a forward over a whole
sequence (cache=None), which is the published computation without any bookkeeping."""
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = "official_hf"


def _module(name, **attrs):
    m = types.ModuleType(f"{ROOT}.{name}" if name else ROOT)
    m.__path__ = []
    m.__getattr__ = lambda k: (_ for _ in ()).throw(AttributeError(k)) if k.startswith("__") else type(k, (), {})          # an unknown name: an empty class
    for k, v in attrs.items(): setattr(m, k, v)
    sys.modules[m.__name__] = m
    return m


def _same(*a, **k):                                             # decorator with or without arguments that changes nothing
    if len(a) == 1 and not k and callable(a[0]): return a[0]
    return lambda f: f


class _PreTrained(nn.Module):
    def __init__(self, config, *a, **k):
        super().__init__(); self.config = config

    def post_init(self): pass


class _Interface(dict):
    def get_interface(self, name, default): return default


def load():
    """the module modeling_inkling2_loop, with every f32 made f64: then two correct programs agree to 1e-9, however much the model magnifies a rounding error"""
    if f"{ROOT}.models.inkling2_loop.modeling" in sys.modules: return sys.modules[f"{ROOT}.models.inkling2_loop.modeling"]
    _module("")
    _module("initialization"); sys.modules[ROOT].initialization = sys.modules[f"{ROOT}.initialization"]
    _module("activations", ACT2FN={"sigmoid": nn.Sigmoid(), "silu": nn.SiLU()})
    _module("cache_utils"); _module("generation")
    _module("integrations", use_experts_implementation=_same, use_kernel_forward_from_hub=lambda *a, **k: _same, use_kernel_func_from_hub_with_fallback=lambda *a, **k: _same,
            use_kernelized_func=lambda *a, **k: _same)
    _module("integrations.accelerate", force_accelerate_hooks=lambda *a, **k: _same)
    _module("masking_utils")
    _module("modeling_layers", GradientCheckpointingLayer=nn.Module)
    _module("modeling_outputs", BaseModelOutputWithPooling=dict, MoeModelOutputWithPast=lambda **k: types.SimpleNamespace(**k), MultimodalBaseModelOutputWithPast=object,
            MultimodalCausalLMOutputWithPast=object)
    _module("modeling_utils", ALL_ATTENTION_FUNCTIONS=_Interface(), PreTrainedModel=_PreTrained, slice_logits_to_keep=lambda x, k: x)
    _module("processing_utils", Unpack={TK: TK for TK in ()} or type("Unpack", (), {"__class_getitem__": classmethod(lambda c, x: x)}))
    _module("utils", auto_docstring=_same, can_return_tuple=_same, logging=types.SimpleNamespace(get_logger=lambda n: None), torch_compilable_check=None, TransformersKwargs=dict)
    _module("utils.deprecation", deprecate_kwarg=lambda *a, **k: _same)
    _module("utils.generic", merge_with_config_defaults=_same)
    _module("utils.output_capturing", capture_outputs=_same, OutputRecorder=lambda *a, **k: None)
    _module("models"); _module("models.auto"); _module("models.inkling2_loop"); _module("models.inkling2_loop.configuration_inkling2_loop")
    name = f"{ROOT}.models.inkling2_loop.modeling"
    m = types.ModuleType(name); m.__package__ = f"{ROOT}.models.inkling2_loop"
    sys.modules[name] = m
    src = "from __future__ import annotations\n" + (Path(__file__).with_name("modeling_inkling2_loop.py")).read_text()
    src = src.replace("torch.float32", "torch.float64").replace(".float()", ".double()")
    exec(compile(src, "modeling_inkling2_loop.py", "exec"), m.__dict__)
    return m


def config(c):
    """the attributes the code reads, from our config.Config"""
    g = set(c.GLOBAL)
    return types.SimpleNamespace(
        hidden_size=c.D, num_hidden_layers=c.LAYERS, vocab_size=c.VOCAB, unpadded_vocab_size=c.TOKENS, num_attention_heads=c.QH, swa_num_attention_heads=c.QH, num_key_value_heads=c.KVH,
        swa_num_key_value_heads=c.KVH, head_dim=c.HD, swa_head_dim=c.HD, sliding_window_size=c.EXT, d_rel=c.DR, rel_extent=c.EXT, log_scaling_n_floor=c.LOG_FLOOR, log_scaling_alpha=c.LOG_ALPHA,
        layer_types=["hybrid" if l in g else "hybrid_sliding" for l in range(c.LAYERS)], rms_norm_eps=c.EPS, conv_kernel_size=c.KCONV, sconv_kernel_size=c.KCONV, moe_intermediate_size=c.FF,
        n_routed_experts=c.EXPERTS, num_local_experts=c.EXPERTS, num_experts_per_tok=c.TOPK, routed_scaling_factor=c.ROUTE, attention_dropout=0.0, initializer_range=0.02, pad_token_id=None,
        qk_l2_clip_threshold=c.CLIP, rel_l2_clip_threshold=c.RCLIP, n_layers_per_attn_res_block=c.BLOCK, mlp_gate_softcap=c.GCAP, mlp_up_softcap=c.UCAP, final_logit_softcapping=c.LCAP,
        scoring_func="sigmoid", loop_layer_index_start=c.LOOP0, loop_layer_index_end=c.LOOP1, loop_num_passes=c.PASSES, loop_gate_rank=c.RANK, use_cache=False, _attn_implementation="eager")


def state_dict(c, ck, layers=None):
    """parameter name of the official module -> tensor, from a checkpoint (same renaming as Transformers' conversion_mapping.py)"""
    sd, t = {}, lambda n: torch.from_numpy(ck.f32(n).copy())
    sd["embed_tokens.weight"], sd["embed_tokens.embed_norm.weight"], sd["norm.weight"], sd["final_input.query"] = t("embed.weight"), t("embed_norm.weight"), t("norm.weight"), t("attn_res.output_query")
    q, kv = t("middle_cycle_cross_pass_queries"), t("middle_cycle_cross_pass_kv_queries")
    q, kv = q.unflatten(0, (-1, 2)), kv.unflatten(0, (-1, 2))
    sd["message_input.query"] = torch.cat([q[:, :1], kv, q[:, 1:]], 1)
    for l in range(c.LAYERS) if layers is None else layers:
        i, o, full = f"layers.{l}.", f"layers.{l}.", l in c.GLOBAL
        a, b = i + "attn.", o + "self_attn."
        for s in "qkv": sd[b + f"{s}_proj.linear.weight"] = t(a + {"q": "wq_du", "k": "wk_dv", "v": "wv_dv"}[s] + ".weight")
        for s in "kv":
            if full: sd[b + f"{s}_proj.sconv.static_weight"], sd[b + f"{s}_proj.sconv.weight_proj.weight"] = t(a + f"{s}_sconv.static_w"), t(a + f"{s}_sconv.weight_proj")
            else: sd[b + f"{s}_proj.sconv.conv1d.weight"] = t(a + f"{s}_sconv.weight")
        for s, d in (("q_l2_clip.scale", "q_proj.norm.scale"), ("rel_l2_clip.scale", "relative_position_bias.norm.scale"), ("rel_logits_proj.proj", "relative_position_bias.proj"),
                     ("wr_du.weight", "relative_position_bias.linear.weight"), ("wo_ud.weight", "o_proj.linear.weight"), ("gate_attn.weight", "o_proj.gate_proj.weight"), ("attn_sink_proj.weight", "sink_proj.weight")):
            sd[b + d] = t(a + s)
        for s, d in (("attn_sconv.weight", "post_attention_convolution.conv1d.weight"), ("mlp_sconv.weight", "post_mlp_convolution.conv1d.weight"), ("mlp_norm.weight", "post_attention_layernorm.weight"),
                     ("mlp.gate.weight", "mlp.gate.weight"), ("mlp.gate.bias", "mlp.gate.e_score_correction_bias")):
            sd[o + d] = t(i + s)
        if full:
            for s in "qkv": sd[o + f"{s}_input_layernorm.weight"] = t(i + f"{s}_input_norm.weight")
        else: sd[o + "input_layernorm.weight"] = t(i + "attn_norm.weight")
        if l > 0: sd[o + "attention_input.query"] = t(f"attn_res.attn_queries.{l - 1}")
        sd[o + "mlp_input.query"] = t(f"attn_res.mlp_queries.{l}")
        if c.looped(l):
            for s, d in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
                for w, x in (("down", "down_proj"), ("forget", "forget_gate_proj"), ("gain", "message_gate_proj")):
                    sd[o + f"{d}_message_gate.{x}.weight"] = t(i + f"controllers.{s}.{w}_weight")
        w13 = torch.stack([torch.from_numpy(ck.expert(l, e, "w13").copy()) for e in range(c.EXPERTS)])
        sd[o + "mlp.experts.gate_up_proj"] = torch.cat([w13[:, 0::2], w13[:, 1::2]], 1)
        sd[o + "mlp.experts.down_proj"] = torch.stack([torch.from_numpy(ck.expert(l, e, "w2").copy()) for e in range(c.EXPERTS)])
    return sd
