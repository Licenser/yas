#!/usr/bin/env python3
"""Writes what DeepSeek's reference model.py computes, for the tests to match.

    python -I generate.py <DeepSeek-V4.1-Flash-1017>/inference

model.py's kernels are tilelang GPU code: the `kernel` module below does the same arithmetic in
plain torch. Its vision modules are stubbed, as no image reaches the model.
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter

HERE = Path(__file__).resolve().parent
torch.set_grad_enabled(False)

# kernel.py in plain torch.

FP8_MAX = 448.0
FP4_MAX = 6.0
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def pow2_ceil(x):
    """2 ** ceil(log2(x)) for positive normal f32 values, as fast_round_scale computes it."""
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).int())


def to_fp4(x):
    """The nearest e2m1 value, ties to the even code."""
    distance = (x.abs().unsqueeze(-1) - FP4_GRID).abs()
    nearest = distance == distance.amin(-1, keepdim=True)
    odd = torch.arange(len(FP4_GRID)) % 2
    code = torch.where(nearest, odd, 2).argmin(-1)
    return FP4_GRID[code].copysign(x)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    assert inplace, "only the in-place round trip is reached with unquantized weights"
    blocks = x.float().unflatten(-1, (-1, block_size))
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = amax * torch.tensor(1 / FP8_MAX, dtype=torch.float32)
    if scale_fmt is not None:
        scale = pow2_ceil(scale)
    rounded = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale
    x.copy_(rounded.flatten(-2))
    return x


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace, "only the in-place round trip is reached with unquantized weights"
    blocks = x.float().unflatten(-1, (-1, block_size))
    amax = blocks.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        scale = (amax.clamp_min(6 * 2**-9) / FP4_MAX).to(torch.float8_e4m3fn).float()
    else:
        scale = pow2_ceil(amax.clamp_min(6 * 2**-126) * torch.tensor(1 / FP4_MAX, dtype=torch.float32))
    rounded = to_fp4((blocks / scale).clamp(-FP4_MAX, FP4_MAX)) * scale
    x.copy_(rounded.flatten(-2))
    return x


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """Attention of each query over the kv rows it lists, -1 for none, with a sink per head."""
    batch = torch.arange(q.size(0))[:, None, None]
    picked = kv.float()[batch, topk_idxs.long().clamp_min(0)]
    scores = torch.einsum("bmhd,bmkd->bmhk", q.float(), picked) * softmax_scale
    scores = scores.masked_fill((topk_idxs < 0)[:, :, None, :], -torch.inf)
    top = scores.amax(-1, keepdim=True).clamp_min(-1e30)
    weights = (scores - top).exp()
    total = weights.sum(-1, keepdim=True) + (attn_sink[None, None, :, None] - top).exp()
    return (torch.einsum("bmhk,bmkd->bmhd", weights, picked) / total).to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def gemm(*args, **kwargs):
    raise NotImplementedError("the tests' weights are unquantized")


def stub(name, **members):
    module = types.ModuleType(name)
    module.__dict__.update(members)
    sys.modules[name] = module


stub(
    "kernel",
    act_quant=act_quant,
    fp4_act_quant=fp4_act_quant,
    fp4_gemm=gemm,
    fp8_gemm=gemm,
    hc_split_sinkhorn=hc_split_sinkhorn,
    sparse_attn=sparse_attn,
)
stub("vision", Aligner=None, ViT=None)
stub("image_processor", IMAGE=0, IMAGE_END=1, IMAGE_NEW_LINE=2, IMAGE_START=3)
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import model  # noqa: E402


def write(name, tensors):
    writer = GGUFWriter(str(HERE / name), "reference")
    for key, value in tensors.items():
        writer.add_tensor(key, np.ascontiguousarray(value.numpy()))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def ops():
    """RMS norm, rotary embeddings at DeepSeek-V4.1-Flash's settings, and the rounding kernels."""
    g = torch.Generator().manual_seed(4)
    cases = {}

    scales = torch.tensor([1e-4, 0.1, 1.0, 10.0, 1000.0])[:, None]
    x = torch.randn(5, 64, generator=g) * scales
    norm = model.RMSNorm(64, eps=1e-6)
    norm.weight.data = 1 + 0.1 * torch.randn(64, generator=g)
    cases |= {"norm.input": x, "norm.weight": norm.weight.data, "norm.output": norm(x)}

    positions = torch.tensor([0, 1, 7, 128, 4095, 65535, 65536, 1048575], dtype=torch.int32)
    cases["rope.positions"] = positions
    for kind, original, theta in [("window", 0, 10000.0), ("compressed", 65536, 160000.0)]:
        freqs = model.precompute_freqs_cis(64, 1048576, original, theta, 16, 32, 1)
        x = torch.randn(len(positions), 64, generator=g)
        rotated, restored = x.clone(), x.clone()
        for i, p in enumerate(positions.tolist()):
            model.apply_rotary_emb(rotated[None, i : i + 1], freqs[p : p + 1])
            model.apply_rotary_emb(restored[None, i : i + 1], freqs[p : p + 1], inverse=True)
        cases |= {f"rope.{kind}.input": x, f"rope.{kind}.rotated": rotated, f"rope.{kind}.inverse": restored}

    def rows(width, block, tied, top):
        """Random rows at many scales, a zero row, and a row whose block maximum is `top` and that
        holds values exactly halfway between two codes."""
        scales = 10.0 ** torch.arange(-8, 5, dtype=torch.float32)[:, None]
        random = torch.randn(len(scales), width, generator=g) * scales
        ties = torch.zeros(width)
        ties[: len(tied)] = torch.tensor(tied)
        ties[block - 1] = top
        return torch.cat([random, torch.zeros(1, width), ties[None], -ties[None]])

    fp8_ties = [1.0625, 1.1875, 2.125, 2**-10, 1.5 * 2**-9, 2.5 * 2**-9, 447.0, 440.0]
    fp4_ties = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.5]
    for name, block, ties, top, round_trip in [
        ("fp8", 32, fp8_ties, 448.0, lambda x: model.act_quant(x, 32, "ue8m0", None, True)),
        ("fp4", 32, fp4_ties, 6.0, lambda x: model.fp4_act_quant(x, 32, True)),
        ("fp4_fine", 16, fp4_ties, 6.0, lambda x: model.fp4_act_quant(x, 16, True, torch.float8_e4m3fn)),
    ]:
        x = rows(64, block, ties, top)
        cases |= {f"{name}.input": x, f"{name}.output": round_trip(x.clone())}
    return cases


write("ops.gguf", ops())
