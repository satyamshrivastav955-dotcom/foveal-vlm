"""KIVI-style quantized KV cache for 🤗 transformers (pure PyTorch, works on Windows).

Differences from transformers' built-in ``QuantizedCache``:
  * true KIVI layout: keys per-channel, values per-token (built-in uses one axis for both)
  * append-only: tokens leaving the fp16 residual window are quantized ONCE in groups of G and
    appended to the packed store. The built-in layer re-quantizes the *entire* history on every
    flush (O(T) work and compounding rounding error).
  * real bit-packing (2 x int4 or 4 x int2 per byte) with exact byte accounting for the dashboard
  * ``clone()`` for prefix-cache reuse (system prompt computed once, reused for every clip)

Per layer, the cache holds  [ quantized history | fp16 residual (< R + G tokens) ].
"""
from __future__ import annotations

import copy

import torch
from transformers.cache_utils import BaseQuantizedLayer, Cache

from .kv_quant import (
    QTensor,
    dequantize_keys_per_channel,
    dequantize_values_per_token,
    quantize_keys_per_channel,
    quantize_values_per_token,
)


def _cat_q(a: QTensor | None, b: QTensor, dim: int) -> QTensor:
    """Concatenate two QTensors along a *group* dim of their grouped layout."""
    if a is None:
        return b
    shape = list(a.shape)
    shape[dim] += b.shape[dim]
    return QTensor(torch.cat([a.packed, b.packed], dim=dim), torch.cat([a.scale, b.scale], dim=dim),
                   torch.cat([a.zero, b.zero], dim=dim), tuple(shape), a.bits)


class KIVILayer(BaseQuantizedLayer):
    def __init__(self, nbits: int = 4, group_size: int = 64, residual_length: int = 128):
        super().__init__()
        assert nbits in (2, 4, 8)
        self.nbits = nbits
        self.group = group_size
        self.residual_length = residual_length
        self.qk: QTensor | None = None  # grouped layout [B,H,D,T/G,G] -> group dim = -2
        self.qv: QTensor | None = None  # grouped layout [B,H,T,D/G,G] -> token dim = 2
        self.n_quant = 0

    # BaseQuantizedLayer abstract API (unused directly; kept for completeness)
    def _quantize(self, tensor):  # pragma: no cover
        return quantize_values_per_token(tensor, self.nbits, self.group)

    def _dequantize(self, q_tensor):  # pragma: no cover
        return dequantize_values_per_token(q_tensor)

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.keys = key_states.new_empty((*key_states.shape[:2], 0, key_states.shape[-1]))
        self.values = value_states.new_empty((*value_states.shape[:2], 0, value_states.shape[-1]))
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.cumulative_length += key_states.shape[-2]
        res_k = torch.cat([self.keys, key_states], dim=-2)
        res_v = torch.cat([self.values, value_states], dim=-2)

        if self.qk is not None:
            full_k = torch.cat([dequantize_keys_per_channel(self.qk, self.dtype), res_k], dim=-2)
            full_v = torch.cat([dequantize_values_per_token(self.qv, self.dtype), res_v], dim=-2)
        else:
            full_k, full_v = res_k, res_v

        # move complete groups that fell out of the residual window into the quantized store
        overflow = res_k.shape[-2] - self.residual_length
        n = (overflow // self.group) * self.group if overflow >= self.group else 0
        if n > 0:
            qk = quantize_keys_per_channel(res_k[:, :, :n], self.nbits, self.group)
            qv = quantize_values_per_token(res_v[:, :, :n], self.nbits, self.group)
            self.qk = _cat_q(self.qk, qk, dim=-2)
            self.qv = _cat_q(self.qv, qv, dim=2)
            self.n_quant += n
            res_k, res_v = res_k[:, :, n:].contiguous(), res_v[:, :, n:].contiguous()
        self.keys, self.values = res_k, res_v
        return full_k, full_v

    def reset(self) -> None:
        super().reset()
        self.qk = self.qv = None
        self.n_quant = 0

    def nbytes(self) -> int:
        b = 0
        if self.qk is not None:
            b += self.qk.nbytes() + self.qv.nbytes()
        if self.keys is not None:
            b += self.keys.numel() * self.keys.element_size() + self.values.numel() * self.values.element_size()
        return b

    def fp16_nbytes(self) -> int:
        if self.keys is None:
            return 0
        B, H, _, D = self.keys.shape
        return 2 * B * H * D * self.cumulative_length * 2


class QuantizedKVCache(Cache):
    """Drop-in ``Cache`` for ``model.generate(..., cache=QuantizedKVCache(model.config))``."""

    def __init__(self, config, nbits: int = 4, group_size: int = 64, residual_length: int = 128):
        cfg = config.get_text_config(decoder=True)
        layers = [KIVILayer(nbits, group_size, residual_length) for _ in range(cfg.num_hidden_layers)]
        super().__init__(layers=layers)
        self.nbits = nbits

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers)

    def fp16_nbytes(self) -> int:
        return sum(layer.fp16_nbytes() for layer in self.layers)

    def clone(self) -> "QuantizedKVCache":
        return copy.deepcopy(self)


def cache_nbytes(cache) -> tuple[int, int]:
    """(actual bytes, fp16-equivalent bytes) for any transformers cache."""
    if isinstance(cache, QuantizedKVCache):
        return cache.nbytes(), cache.fp16_nbytes()
    total = 0
    for layer in getattr(cache, "layers", []):
        k, v = getattr(layer, "keys", None), getattr(layer, "values", None)
        if isinstance(k, torch.Tensor) and k.numel():
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total, total
