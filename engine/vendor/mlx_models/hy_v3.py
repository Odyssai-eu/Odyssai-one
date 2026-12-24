# Copyright © 2026 OdyssAI
#
# HunYuan-3 (Tencent) — `model_type: hy_v3`, arch `HYV3ForCausalLM`.
#
# mlx-lm port for OdyssAI-X. HYV3 = DeepSeek-V3 MoE (sigmoid router + expert
# bias + shared expert + first_k_dense_replace) GRAFTED onto standard GQA
# attention with qk_norm (Qwen3 style) — NO MLA. The InferencerLabs quant
# weights are already in mlx-lm layout (switch_mlp fused, router.gate,
# router.expert_bias, shared_mlp), so no sanitize/stacking is required.
#
# Deployment: this file goes into `mlx_lm/models/hy_v3.py` of each mlx-cluster
# venv (identical sync across nodes). Distributed sharding goes through
# OdyssAI-X's generic `pipeline_auto_parallel` (`.layers` slice) — hence a
# simple forward loop here rather than mlx-lm's PipelineMixin.

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_linear

from .activations import swiglu
from .base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from .rope_utils import initialize_rope
from .switch_layers import SwitchGLU


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "hy_v3"
    hidden_size: int = 4096
    intermediate_size: int = 13312          # dense MLP (layer 0)
    moe_intermediate_size: int = 1536       # per-expert (routed + shared)
    num_hidden_layers: int = 80
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 120832
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    rope_theta: float = 11158840.0
    rope_parameters: Optional[Dict[str, Any]] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    tie_word_embeddings: bool = False
    qk_norm: bool = True
    # MoE
    num_experts: int = 192
    num_experts_per_tok: int = 8
    num_shared_experts: int = 1
    first_k_dense_replace: int = 1
    router_scaling_factor: float = 2.826
    route_norm: bool = True                 # normalizes top-k weights

    def __post_init__(self):
        # rope_theta may be nested inside rope_parameters (transformers 5.6).
        if self.rope_parameters:
            self.rope_theta = self.rope_parameters.get("rope_theta", self.rope_theta)


@mx.compile
def expert_select(gates, expert_bias, top_k, routed_scaling_factor, norm_topk_prob):
    """DeepSeek-V3 routing without groups: sigmoid → +bias → top-k → original
    weights → (norm) → ×scaling. Selection uses the biased scores;
    weighting uses the unbiased sigmoid scores."""
    scores = mx.sigmoid(gates.astype(mx.float32))
    orig = scores
    scores = scores + expert_bias
    inds = mx.argpartition(-scores, kth=top_k - 1, axis=-1)[..., :top_k]
    weights = mx.take_along_axis(orig, inds, axis=-1)
    if top_k > 1 and norm_topk_prob:
        weights = weights / weights.sum(axis=-1, keepdims=True)
    weights = weights * routed_scaling_factor
    return inds, weights


class Attention(nn.Module):
    """GQA + qk_norm (per-head RMSNorm on q and k), Qwen3 style. No MLA."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        head_dim = args.head_dim
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(dim, self.n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * head_dim, dim, bias=False)

        self.q_norm = nn.RMSNorm(head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=args.rms_norm_eps)
        self.rope = initialize_rope(
            head_dim,
            base=args.rope_theta,
            traditional=False,
            scaling_config=args.rope_scaling,
            max_position_embeddings=args.max_position_embeddings,
        )

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        q = self.q_norm(q.reshape(B, L, self.n_heads, -1)).transpose(0, 2, 1, 3)
        k = self.k_norm(k.reshape(B, L, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
        else:
            q = self.rope(q)
            k = self.rope(k)

        out = scaled_dot_product_attention(
            q, k, v, cache=cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    """SwiGLU dense — layer 0 and shared expert."""

    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Router(nn.Module):
    """quantized gate (nn.Linear) + expert correction bias (f32)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.route_norm
        self.routed_scaling_factor = args.router_scaling_factor
        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.expert_bias = mx.zeros((args.num_experts,), dtype=mx.float32)

    def __call__(self, x):
        return expert_select(
            self.gate(x),
            self.expert_bias,
            self.top_k,
            self.routed_scaling_factor,
            self.norm_topk_prob,
        )


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.router = Router(args)
        self.switch_mlp = SwitchGLU(
            args.hidden_size, args.moe_intermediate_size, args.num_experts
        )
        shared_hidden = args.moe_intermediate_size * args.num_shared_experts
        self.shared_mlp = MLP(args.hidden_size, shared_hidden)

    def __call__(self, x):
        inds, weights = self.router(x)
        y = self.switch_mlp(x, inds)
        y = (y * weights[..., None]).sum(axis=-2).astype(y.dtype)
        return y + self.shared_mlp(x)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args)
        if layer_idx >= args.first_k_dense_replace:
            self.mlp = MoE(args)
        else:
            self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class HYV3Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(args, idx) for idx in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = HYV3Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights):
        # Two possible input layouts:
        #  - quant InferencerLabs: already in the final layout (switch_mlp fused,
        #    router.gate, router.expert_bias, shared_mlp) → nothing to map;
        #  - raw HF release tencent/Hy3 (2026-07): experts BY INDEX
        #    (mlp.experts.E.{gate,up,down}_proj) + expert_bias directly under
        #    mlp → must stack the 192 experts into switch_mlp (longcat2
        #    pattern) and move expert_bias under router. The rest
        #    (router.gate, shared_mlp, GQA attention) already matches.
        def _keep(k):
            if "rotary_emb.inv_freq" in k or ".mtp" in k or "nextn" in k:
                return False
            if k.startswith("model.mtp"):
                return False
            # HF release 2026-07: the MTP head is named model.layers.80.*
            # (eh_proj/enorm/hnorm…) beyond the 0..79 trunk — we drop it
            # like longcat2 drops its layers beyond num_layers.
            parts = k.split(".")
            if (len(parts) >= 3 and parts[1] == "layers" and parts[2].isdigit()
                    and int(parts[2]) >= self.args.num_hidden_layers):
                return False
            return True

        weights = {k: v for k, v in weights.items() if _keep(k)}

        if not any(".mlp.experts." in k for k in weights):
            return weights  # final layout (InferencerLabs) — unchanged

        n_experts = self.args.num_experts
        for l in range(self.args.num_hidden_layers):
            prefix = f"model.layers.{l}.mlp"
            if f"{prefix}.experts.0.gate_proj.weight" not in weights:
                continue  # dense layer (layer 0)
            for m in ("gate_proj", "up_proj", "down_proj"):
                to_join = [
                    weights.pop(f"{prefix}.experts.{e}.{m}.weight")
                    for e in range(n_experts)
                ]
                weights[f"{prefix}.switch_mlp.{m}.weight"] = mx.stack(to_join)
            bias_key = f"{prefix}.expert_bias"
            if bias_key in weights:
                weights[f"{prefix}.router.expert_bias"] = weights.pop(bias_key)
        return weights

    @property
    def cast_predicate(self):
        # Keep the experts bias in float32 (no cast to the model dtype).
        def predicate(k):
            return "expert_bias" not in k

        return predicate

    @property
    def layers(self):
        return self.model.layers

    def shard(self, group: Optional[mx.distributed.Group] = None):
        """Optional tensor-parallel (not required for the OdyssAI-X pipeline).
        Shard the attention heads + the MLP/MoE projections per node."""
        group = group or mx.distributed.init()
        N = group.size()
        for layer in self.model.layers:
            layer.self_attn.q_proj = shard_linear(
                layer.self_attn.q_proj, "all-to-sharded", group=group
            )
            layer.self_attn.k_proj = shard_linear(
                layer.self_attn.k_proj, "all-to-sharded", group=group
            )
            layer.self_attn.v_proj = shard_linear(
                layer.self_attn.v_proj, "all-to-sharded", group=group
            )
            layer.self_attn.o_proj = shard_linear(
                layer.self_attn.o_proj, "sharded-to-all", group=group
            )
            layer.self_attn.n_heads //= N
            layer.self_attn.n_kv_heads //= N
