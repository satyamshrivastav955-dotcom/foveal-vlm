"""Pure-PyTorch asymmetric low-bit quantization for KV caches (KIVI-style).

KIVI (Liu et al., 2024) observed that key caches have outlier *channels* while value caches do
not, so:
  * keys   are quantized **per-channel**: min/max computed over a group of G tokens, per channel
  * values are quantized **per-token**:   min/max computed over a group of G channels, per token

Codes are bit-packed (two int4 or four int2 codes per byte), so int4 storage is 4x smaller than
fp16 (plus a small scale/zero overhead) and int2 ~7x smaller. No custom CUDA kernels are
required, so this runs on Windows / any GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class QTensor:
    packed: torch.Tensor  # uint8
    scale: torch.Tensor  # fp16
    zero: torch.Tensor  # fp16 (min value)
    shape: tuple[int, ...]  # original (grouped) shape before packing
    bits: int

    def nbytes(self) -> int:
        return (self.packed.numel() * self.packed.element_size() + self.scale.numel() * self.scale.element_size()
                + self.zero.numel() * self.zero.element_size())


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """codes: uint8 in [0, 2^bits) with last dim divisible by 8/bits."""
    per = 8 // bits
    c = codes.reshape(*codes.shape[:-1], codes.shape[-1] // per, per)
    out = torch.zeros(c.shape[:-1], dtype=torch.uint8, device=codes.device)
    for i in range(per):
        out |= c[..., i] << (bits * i)
    return out


def unpack(packed: torch.Tensor, bits: int) -> torch.Tensor:
    per = 8 // bits
    mask = (1 << bits) - 1
    parts = [(packed >> (bits * i)) & mask for i in range(per)]
    return torch.stack(parts, dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * per)


def quantize_lastdim(x: torch.Tensor, bits: int, group: int) -> QTensor:
    """Asymmetric quantization with groups of ``group`` elements along the last dim."""
    *lead, n = x.shape
    assert n % group == 0, f"last dim {n} not divisible by group {group}"
    xg = x.reshape(*lead, n // group, group).float()
    mn = xg.amin(dim=-1, keepdim=True)
    mx = xg.amax(dim=-1, keepdim=True)
    qmax = (1 << bits) - 1
    scale = ((mx - mn) / qmax).clamp(min=1e-6)
    codes = ((xg - mn) / scale).round_().clamp_(0, qmax).to(torch.uint8)
    return QTensor(pack(codes, bits), scale.to(torch.float16), mn.to(torch.float16), tuple(xg.shape), bits)


def dequantize_lastdim(q: QTensor, dtype=torch.float16) -> torch.Tensor:
    codes = unpack(q.packed, q.bits).reshape(q.shape)
    x = codes.to(torch.float16) * q.scale + q.zero
    return x.reshape(*q.shape[:-2], q.shape[-2] * q.shape[-1]).to(dtype)


# ---- KIVI layouts on [B, H, T, D] tensors ------------------------------------------------------
def quantize_keys_per_channel(k: torch.Tensor, bits: int, group: int) -> QTensor:
    """k: [B,H,T,D] with T % group == 0 -> stats per (channel, token-group)."""
    return quantize_lastdim(k.transpose(-1, -2).contiguous(), bits, group)  # [B,H,D,T]


def dequantize_keys_per_channel(q: QTensor, dtype=torch.float16) -> torch.Tensor:
    return dequantize_lastdim(q, dtype).transpose(-1, -2)  # back to [B,H,T,D]


def quantize_values_per_token(v: torch.Tensor, bits: int, group: int) -> QTensor:
    return quantize_lastdim(v, bits, min(group, v.shape[-1]))


def dequantize_values_per_token(q: QTensor, dtype=torch.float16) -> torch.Tensor:
    return dequantize_lastdim(q, dtype)
