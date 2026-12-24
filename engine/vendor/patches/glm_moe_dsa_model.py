"""Patch glm_moe_dsa (GLM-5.2) — fix DSA full/shared, OPTION A (dense fallback).

BUG: mlx-lm `deepseek_v32` instantiates one `Indexer` per layer and IGNORES `indexer_types`.
So `shared` layers (no indexer weights in the checkpoint) run a random/uninitialized indexer.
≤ `index_topk` (2048) the indexer returns None (dense) → OK.
Above that, these fake indexers select garbage top-k → attention corruption that
compounds → collapse (`0.0.0`). Confirmed EN+FR, Q4+Q8.

FIX (Option A — minimal, cf PLAN.md): we RUN the indexer on ALL layers (so
`cache[1]`, the indexer's KVCache, stays consistent for BatchGenerator — like the
unpatched version), but for a `shared` layer we **IGNORE its top-k** (random weights) →
`topk_indices = None` → DENSE attention (superset of the sparse selection → correct; only
loses the sparse optim on those layers). We only touch `Attention.__call__`: ONE single
line added vs the unpatched version (`if skip_topk: topk_indices = None`). Returns `o_proj(output)`
(plain array). `DecoderLayer.__call__`, `DeepseekV32Model.__call__` and the pipeline block
(recv/send/all_gather) remain UNCHANGED (inherited) — that's what killed v1 when we
rewrote them. (Skipping the indexer for shared layers, 1st Option A attempt, left `cache[1]` empty
→ inconsistent offsets → 0-token via BatchGenerator.)

Option B (exact reuse of the upstream `full` top-k = official IndexCache scheme) = perf optim,
later, once A is validated at 5000 words.

Reference (truth): `transformers/models/glm_moe_dsa/modular_glm_moe_dsa.py`.
Body of `__call__` copied verbatim from the mlx-lm `deepseek_v32` port (validated line-accurate).
"""

import sys
from dataclasses import dataclass
from typing import Any, Optional

import mlx.core as mx

from mlx_lm.models import deepseek_v32 as _dsv32
from mlx_lm.models import glm_moe_dsa as _glm


@dataclass
class ModelArgs(_glm.ModelArgs):
    # deepseek_v32/glm_moe_dsa ModelArgs do NOT declare these fields → BaseModelArgs.
    # from_dict DROPS them. Without this the patch would read indexer_types=None everywhere.
    indexer_types: Optional[list] = None
    index_topk_freq: int = 1
    index_skip_topk_offset: int = 0

    def __post_init__(self):
        super().__post_init__()
        # Default synthesis (official) if absent: layer 0 full, then one every
        # index_topk_freq, the rest shared.
        if self.indexer_types is None:
            freq = max(1, self.index_topk_freq)
            self.indexer_types = [
                "full" if (max(i - 1, 0) % freq) == 0 else "shared"
                for i in range(self.num_hidden_layers)
            ]


class Attention(_dsv32.DeepseekV32Attention):
    """DeepseekV32Attention + knowledge of its `layer_idx` / `skip_topk`. Body of
    `__call__` copied verbatim from the mlx-lm port, with ONLY the indexer branch
    (shared → dense) and the `mx.depends` guard modified."""

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config)
        self.layer_idx = layer_idx
        types = getattr(config, "indexer_types", None)
        self.skip_topk = bool(types) and types[layer_idx] == "shared"

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, D = x.shape

        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr)

        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = self.kv_a_layernorm(compressed_kv)

        offset = cache[0].offset if cache is not None else 0
        q_pe = self.rope(q_pe, offset)
        k_pe = self.rope(k_pe, offset)

        kv_latent = mx.expand_dims(kv_latent, axis=1)

        if cache is not None:
            kv_latent, k_pe = cache[0].update_and_fetch(kv_latent, k_pe)
        else:
            cache = [None] * 2

        # === ONLY change vs deepseek_v32 (Option A) ===
        # We RUN the indexer on ALL layers → `cache[1]` (the indexer's KVCache) stays
        # consistent for BatchGenerator (which reads cache offsets) — this is EXACTLY what
        # the unpatched model does, and it serves correctly. But for a `shared` layer
        # top-k returned is IGNORED (random indexer weights) → topk=None → DENSE attention
        # (correct superset). Skipping the indexer broke cache[1] → 0-token (the v1 bug).
        topk_indices = self.indexer(x, qr, mask, cache=cache[1])
        if self.skip_topk:
            topk_indices = None
        # ==================================================
        if topk_indices is not None:
            if L == 1:
                idx = topk_indices[:, :, 0, :, None]
                kv_latent = mx.take_along_axis(
                    kv_latent,
                    mx.broadcast_to(idx, idx.shape[:-1] + (kv_latent.shape[-1],)),
                    axis=2,
                )
                k_pe = mx.take_along_axis(
                    k_pe,
                    mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)),
                    axis=2,
                )
                if mask is not None:
                    mask = mx.take_along_axis(mask, topk_indices, axis=-1)
            else:
                shape = list(topk_indices.shape)
                shape[-1] = kv_latent.shape[2]
                sparse_mask = mx.zeros(shape, dtype=mx.bool_)
                sparse_mask = mx.put_along_axis(
                    sparse_mask, topk_indices, mx.array(True), axis=-1
                )
                if mask is not None:
                    sparse_mask = sparse_mask & mask
                mask = sparse_mask
        # Keep the indexer cache evaluated (all layers call the indexer now
        # → cache[1] populated everywhere, like the unpatched version).
        if cache is not None and cache[0] is not None:
            cache[0].keys = mx.depends(cache[0].keys, (cache[1].keys, cache[1].values))

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )

        if L == 1:
            q_nope = self.embed_q(q_nope)
            k = v = kv_latent
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)

        output = _dsv32.scaled_dot_product_attention(
            q_nope, k, v, cache=cache, scale=self.scale, mask=pe_scores
        )
        if L == 1:
            output = self.unembed_out(output)

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


class DecoderLayer(_dsv32.DeepseekV32DecoderLayer):
    """Same as DeepseekV32DecoderLayer but with the patched Attention (which knows its
    layer_idx). `__call__` NOT overridden (inherited = original)."""

    def __init__(self, config: ModelArgs, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = Attention(config, layer_idx)


class _GlmModel(_dsv32.DeepseekV32Model):
    """Rebuilds the layers with our DecoderLayer (Option A, dense fallback →
    3-arg forward `layer(h, mask, cache)`, NOT the 4-arg DSA of GlmMoeDsaModel).
    `__call__` = the one from DeepseekV32Model + `inputs_embeds` support, required by the
    pipeline forward (non-first ranks receive the embeddings from the previous rank).
    Without it: crash `unexpected keyword argument 'inputs_embeds'` on any multi-node
    load (glm-5-3-q8h16, 2026-08-29). Only one line differs from the parent:
    `h = embed_tokens(x) if inputs_embeds is None else inputs_embeds`."""

    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.layers = [
            DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)
        ]

    def __call__(
        self,
        x: mx.array,
        cache: Optional[Any] = None,
        inputs_embeds: Optional[mx.array] = None,
    ) -> mx.array:
        # Same as DeepseekV32Model.__call__ EXCEPT the 1st line (skip embed if
        # inputs_embeds provided). Replicates the full dense pipeline forward.
        h = self.embed_tokens(x) if inputs_embeds is None else inputs_embeds

        pipeline_rank = self.pipeline_rank
        pipeline_size = self.pipeline_size

        if cache is None:
            cache = [None] * self.num_layers
        mask = _dsv32.create_attention_mask(
            h, cache[0][0] if cache[0] else None, return_array=True
        )

        if pipeline_rank < pipeline_size - 1:
            h = mx.distributed.recv_like(h, (pipeline_rank + 1))

        for i in range(self.num_layers):
            h = self.layers[self.start_idx + i](h, mask, cache[i])

        if pipeline_rank != 0:
            h = mx.distributed.send(h, (pipeline_rank - 1) % pipeline_size)
            if cache[-1] is not None:
                cache[-1][0].keys = mx.depends(cache[-1][0].keys, h)

        if pipeline_size > 1:
            h = mx.distributed.all_gather(h)[: h.shape[0]]

        return self.norm(h)


class Model(_glm.Model):
    def __init__(self, config: ModelArgs):
        super().__init__(config)
        self.model = _GlmModel(config)


def apply_glm_dsa() -> None:
    """Registers this patched module as `mlx_lm.models.glm_moe_dsa` BEFORE the loader
    (`_get_classes`) imports it. Same mechanism as apply_bailing_hybrid /
    apply_minimax_m3: replaces the sys.modules entry."""
    sys.modules["mlx_lm.models.glm_moe_dsa"] = sys.modules[__name__]
