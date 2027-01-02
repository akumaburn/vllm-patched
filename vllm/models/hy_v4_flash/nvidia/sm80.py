# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4-flash sparse and sliding MLA on Ampere (compute capability 8.x).

FlashMLA needs Hopper and FlashInfer's sparse MLA kernel needs capability 12, so
neither runs here. The attention itself is small once the indexer has chosen the
rows: for each query token, gather its top-k packed `fp8_ds_mla` rows, score them
against the absorbed query, softmax with the per-head learnable sink, and take
the weighted sum of the latent part. This module does that with PyTorch ops,
which need nothing above capability 8.0, and reuses the SM120 implementation's
index conversion and cache addressing unchanged.

A packed row is 656 bytes: 512 e4m3 latent values, four fp32 power-of-two scales
(one per 128 values), then 64 bf16 RoPE values.
"""

import torch

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
)
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
    _kv_scale_format_for_model,
)

_LATENT = 512
_SCALE_BYTES = 16
_ROPE = 64
_ROW_BYTES = _LATENT + _SCALE_BYTES + 2 * _ROPE
_TILE = 128
# Bytes of gathered rows per chunk. A chunk also holds the dequantized rows and
# the scores, roughly four times this.
_GATHER_BYTES = 192 * 1024 * 1024


def sm80_sparse_mla(
    q: torch.Tensor,
    kv_rows: torch.Tensor,
    topk_indices: torch.Tensor,
    scale: float,
    sinks: torch.Tensor | None,
) -> torch.Tensor:
    """Sparse MLA over packed fp8_ds_mla rows.

    Args:
        q: Absorbed queries, `[tokens, heads, 576]` (512 latent + 64 RoPE).
        kv_rows: The cache as bytes; any shape whose last dimension is 656.
        topk_indices: Physical row per query token, `[tokens, k]`; negative
            entries are padding.
        scale: Softmax scale applied to the summed latent and RoPE scores.
        sinks: Per-head sink logit, `[heads]` float32, or None.

    Returns:
        `[tokens, heads, 512]` in `q.dtype`. A token with no valid row and no
        sink gets zeros.
    """
    num_tokens, num_heads, _ = q.shape
    out = q.new_zeros((num_tokens, num_heads, _LATENT))
    k = topk_indices.shape[1]
    if num_tokens == 0 or k == 0:
        return out
    rows = kv_rows.view(torch.uint8).reshape(-1, _ROW_BYTES)
    step = max(1, _GATHER_BYTES // (k * _ROW_BYTES))
    sink = None if sinks is None else sinks.to(torch.float32).view(1, num_heads, 1)
    for start in range(0, num_tokens, step):
        end = min(num_tokens, start + step)
        idx = topk_indices[start:end]
        valid = idx >= 0
        picked = rows[idx.clamp(min=0).long()]  # [t, k, 656] bytes
        t = end - start
        latent = (
            picked[..., :_LATENT].contiguous().view(torch.float8_e4m3fn).to(q.dtype)
        )
        tile_scale = (
            picked[..., _LATENT : _LATENT + _SCALE_BYTES]
            .contiguous()
            .view(torch.float32)
            .to(q.dtype)
        )
        # e4m3 values and power-of-two scales are both exact in bf16/fp16.
        latent = (
            latent.view(t, k, _LATENT // _TILE, _TILE) * tile_scale.unsqueeze(-1)
        ).view(t, k, _LATENT)
        # A padded slot reads row 0, which may hold uninitialized bytes (NaN or
        # inf once decoded); zero it so a zero weight cannot turn into NaN.
        latent.masked_fill_(~valid.unsqueeze(-1), 0.0)
        rope = (
            picked[..., _LATENT + _SCALE_BYTES :].contiguous().view(torch.bfloat16)
        ).to(q.dtype)
        rope.masked_fill_(~valid.unsqueeze(-1), 0.0)
        q_chunk = q[start:end]
        scores = torch.bmm(q_chunk[..., :_LATENT], latent.transpose(1, 2)).float()
        scores += torch.bmm(q_chunk[..., _LATENT:], rope.transpose(1, 2)).float()
        scores *= scale
        scores.masked_fill_(~valid.unsqueeze(1), float("-inf"))
        if sink is not None:
            # exp(sink) joins the denominator and contributes no value.
            probs = torch.softmax(
                torch.cat([scores, sink.expand(t, num_heads, 1)], dim=-1), dim=-1
            )[..., :k]
        else:
            probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        out[start:end] = torch.bmm(probs.to(q.dtype), latent)
    return out


class FlashSM80Impl(FlashInferMLASparseSM120Impl):
    """The SM120 impl's indexing with a PyTorch kernel and Hy4's sink."""

    supports_indexed_sliding_window = True

    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads,
        alibi_slopes,
        sliding_window,
        kv_cache_dtype,
        logits_soft_cap,
        attn_type,
        kv_sharing_target_layer_name,
        indexer=None,
        **mla_args,
    ) -> None:
        if alibi_slopes or logits_soft_cap:
            raise NotImplementedError(
                "Flash SM80 sparse MLA supports no alibi_slopes / logits_soft_cap"
            )
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "Flash SM80 sparse MLA only supports decoder self-attention"
            )
        if kv_cache_dtype != "fp8_ds_mla":
            raise NotImplementedError(
                "Flash SM80 sparse MLA reads the packed fp8_ds_mla KV cache; got "
                f"kv_cache_dtype={kv_cache_dtype!r}. Pass --kv-cache-dtype fp8_ds_mla."
            )
        sinks = mla_args.pop("sinks", None)
        topk_indices_buffer = mla_args.pop("topk_indices_buffer", None)
        # Skip the SM120 constructor: it requires FlashInfer's SM120 kernel.
        SparseMLACommonImpl.__init__(
            self,
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        if self.kv_lora_rank != _LATENT or self.qk_rope_head_dim != _ROPE:
            raise ValueError(
                "Flash SM80 sparse MLA requires latent 512 + rotary 64 KV rows"
            )
        if sinks is not None and (
            sinks.dtype != torch.float32 or tuple(sinks.shape) != (num_heads,)
        ):
            raise ValueError(
                f"Flash SM80 sinks must be float32 ({num_heads},), got "
                f"{sinks.dtype} {tuple(sinks.shape)}"
            )
        self.sinks = sinks
        # Dense-MHA prefill knows neither the learnable sink nor the indexed window.
        self.supports_dense_mha_prefill = False
        self.supports_quant_query_input = False
        self._workspace_buffer = None
        vllm_config = get_current_vllm_config()
        model_type = None
        if vllm_config.model_config is not None:
            model_type = getattr(
                vllm_config.model_config.hf_text_config, "model_type", None
            )
        self.kv_scale_format = _kv_scale_format_for_model(model_type)
        assert self.topk_indices_buffer is not None

    def _run_mqa_kernel(self, q, kv_cache, topk_indices_physical):
        return sm80_sparse_mla(
            q, kv_cache, topk_indices_physical, self.scale, self.sinks
        )


class FlashSM80SparseBackend(FlashInferMLASparseSM120Backend):
    @staticmethod
    def get_name() -> str:
        return "HYV4_FLASH_MLA_SPARSE_SM80"

    @staticmethod
    def get_impl_cls():
        return FlashSM80Impl

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8

    @classmethod
    def supports_combination(
        cls,
        head_size,
        dtype,
        kv_cache_dtype,
        block_size,
        use_mla,
        has_sink,
        use_sparse,
        use_mm_prefix,
        device_capability,
    ) -> str | None:
        # The parent's checks are for FlashInfer's kernel (its presence and a
        # fixed top-k of 2048); the PyTorch kernel takes any top-k width.
        if dtype != torch.bfloat16:
            return "dtype not supported"
        if kv_cache_dtype != "fp8_ds_mla":
            return (
                "HYV4_FLASH_MLA_SPARSE_SM80 reads the packed fp8_ds_mla KV cache; "
                "pass --kv-cache-dtype fp8_ds_mla"
            )
        return None

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False


class FlashSM80SWABackend(FlashSM80SparseBackend):
    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True
