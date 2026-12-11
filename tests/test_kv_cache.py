import pytest
import torch

from app.vlm.kv_cache import KIVILayer
from app.vlm.kv_quant import pack, quantize_lastdim, dequantize_lastdim, unpack

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pack_roundtrip(bits):
    codes = torch.randint(0, 2**bits, (3, 64), dtype=torch.uint8)
    assert torch.equal(unpack(pack(codes, bits), bits), codes)
    assert pack(codes, bits).numel() == codes.numel() * bits // 8


@pytest.mark.parametrize("bits,tol", [(8, 0.01), (4, 0.12), (2, 0.5)])
def test_quant_error_bounds(bits, tol):
    x = torch.randn(2, 4, 128, 64)
    y = dequantize_lastdim(quantize_lastdim(x, bits, 64), torch.float32)
    assert ((y - x).norm() / x.norm()).item() < tol


def test_per_channel_keys_handle_outlier_channels():
    """KIVI's point: key outlier channels hurt per-token quantization but not per-channel."""
    torch.manual_seed(0)
    k = torch.randn(1, 2, 256, 128)
    k[..., 7] *= 30
    per_tok = dequantize_lastdim(quantize_lastdim(k, 4, 64), torch.float32)
    L = KIVILayer(4, 64, residual_length=0)
    L.update(k.to(DEV, torch.float16), k.to(DEV, torch.float16))
    from app.vlm.kv_quant import dequantize_keys_per_channel

    per_ch = dequantize_keys_per_channel(L.qk, torch.float32).cpu()
    mask = torch.ones(128, dtype=torch.bool)
    mask[7] = False
    err_tok = (per_tok - k)[..., mask].norm() / k[..., mask].norm()
    err_ch = (per_ch - k)[..., mask].norm() / k[..., mask].norm()
    assert err_ch < err_tok


def test_layer_append_only_and_attention_fidelity():
    torch.manual_seed(0)
    L = KIVILayer(4, 64, 128)
    k = torch.randn(1, 8, 900, 128, device=DEV, dtype=torch.float16)
    v = torch.randn(1, 8, 900, 128, device=DEV, dtype=torch.float16)
    fk, fv = L.update(k[:, :, :500], v[:, :, :500])
    assert torch.equal(fk, k[:, :, :500])  # prefill step returns exact states
    for i in range(500, 900):
        fk, fv = L.update(k[:, :, i:i + 1], v[:, :, i:i + 1])
    assert L.get_seq_length() == 900 and fk.shape[-2] == 900
    assert L.keys.shape[-2] < 128 + 64  # residual stays bounded
    assert torch.equal(fk[:, :, -L.keys.shape[-2]:], k[:, :, -L.keys.shape[-2]:])  # recent tokens exact
    q = torch.randn(1, 8, 1, 128, device=DEV, dtype=torch.float16)
    sdpa = torch.nn.functional.scaled_dot_product_attention
    a, b = sdpa(q, k, v).float(), sdpa(q, fk, fv).float()
    assert ((a - b).norm() / a.norm()).item() < 0.15
    assert L.fp16_nbytes() / L.nbytes() > 2.5
