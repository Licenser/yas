#!/usr/bin/env python3
"""Writes what DeepSeek's reference model.py computes, for the tests to match.

    python -I generate.py <DeepSeek-V4.1-Flash-1017>/inference

model.py's kernels are tilelang GPU code: the `kernel` module below does the same arithmetic in
plain torch. Its vision modules are stubbed, as no image reaches the model.
"""

import dataclasses
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType, GGUFValueType, GGUFWriter

HERE = Path(__file__).resolve().parent
torch.set_grad_enabled(False)

# kernel.py in plain torch.

FP8_MAX = 448.0
FP4_MAX = 6.0
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


# How near the recorded run may come to a rounding or top-k boundary, where float noise decides.
MARGIN = 1e-5
closest = {}


def near(kind, distance):
    """Notes the recorded run's smallest `distance` to a `kind` of boundary."""
    if running["position"] is not None and distance.numel():
        closest[kind] = min(closest.get(kind, 1.0), float(distance.min()))


def midpoint_distance(x, quantum):
    """How far `x` is from the nearest midpoint between two codes, in quanta."""
    steps = x / quantum
    return (steps - steps.floor() - 0.5).abs()


def e4m3_quantum(x):
    """The spacing of e4m3 codes around magnitudes `x`."""
    exponent = torch.frexp(x)[1]
    normal = torch.ldexp(torch.ones_like(x), exponent - 4)
    return torch.where(x >= 2**-6, normal, torch.full_like(x, 2**-9))


def e2m1_quantum(x):
    """The spacing of e2m1 codes around magnitudes `x`."""
    return torch.where(x < 2, 0.5, torch.where(x < 4, 1.0, 2.0))


def power_distance(x):
    """How far positive `x` is from a power of two, relative to it."""
    mantissa = torch.frexp(x)[0]
    return torch.minimum(2 * mantissa - 1, 1 - mantissa)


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
        near("fp8 scale", power_distance(scale[amax > 1e-4]))
        scale = pow2_ceil(scale)
    scaled = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).abs()
    near("fp8 value", midpoint_distance(scaled, e4m3_quantum(scaled))[scaled < FP8_MAX])
    rounded = (blocks / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale
    x.copy_(rounded.flatten(-2))
    return x


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    assert inplace, "only the in-place round trip is reached with unquantized weights"
    blocks = x.float().unflatten(-1, (-1, block_size))
    amax = blocks.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        raw = amax.clamp_min(6 * 2**-9) / FP4_MAX
        near("fp4 scale", midpoint_distance(raw, e4m3_quantum(raw)))
        scale = raw.to(torch.float8_e4m3fn).float()
    else:
        raw = amax.clamp_min(6 * 2**-126) * torch.tensor(1 / FP4_MAX, dtype=torch.float32)
        near("fp4 scale", power_distance(raw))
        scale = pow2_ceil(raw)
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX).abs()
    near("fp4 value", midpoint_distance(scaled, e2m1_quantum(scaled))[scaled < FP4_MAX])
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
import engram  # noqa: E402
import model  # noqa: E402


def tie_free(original):
    """`topk` that refuses a tie at the selection boundary and notes the closest call."""

    def topk(input, k, dim=-1, largest=True, sorted=True):
        ranked = input.sort(dim, descending=largest).values
        if k < ranked.size(dim):
            last, after = ranked.narrow(dim, k - 1, 1), ranked.narrow(dim, k, 1)
            assert not ((last == after) & last.isfinite()).any(), "a tie at the top-k boundary"
            finite = last.isfinite() & after.isfinite()
            near("top-k", ((last - after).abs() / last.abs())[finite])
        return original(input, k, dim, largest, sorted)

    return topk


torch.topk = tie_free(torch.topk)
torch.Tensor.topk = tie_free(torch.Tensor.topk)


def sign_guarded(original):
    """`copysign` that notes how near its sign source comes to zero, where the engram gate jumps."""

    def copysign(input, other):
        near("engram gate", other.abs())
        return original(input, other)

    return copysign


torch.copysign = sign_guarded(torch.copysign)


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


# The tiny model: every attention role of DeepSeek-V4.1-Flash at toy sizes.

VOCAB = 300
COMPRESSED_VOCAB = 200
TINY = model.ModelArgs(
    max_batch_size=1,
    max_seq_len=64,
    temperature=0,
    dtype="bf16",
    expert_dtype=None,
    vocab_size=VOCAB,
    dim=64,
    moe_inter_dim=16,
    n_layers=8,
    n_mtp_layers=3,
    n_heads=4,
    n_routed_experts=8,
    n_activated_experts=2,
    route_scale=1.5,
    swiglu_limit=1.5,
    q_lora_rank=32,
    head_dim=64,
    rope_head_dim=16,
    o_groups=2,
    o_lora_rank=16,
    window_size=4,
    # The backbone's eight layers, then the draft stages', which attend over their window alone.
    compress_ratios=(0, 0, 2, 2, 1, 1, 1, 1, 0, 0, 0),
    kv_source_layers=(2, 4),
    index_source_layers=(2, 4, 6),
    compress_rope_theta=160000.0,
    original_seq_len=1024,
    rope_factor=4.0,
    index_n_heads=8,
    index_head_dim=32,
    index_topk=4,
    candidate_source_layer=4,
    candidate_topk_blocks=3,
    candidate_block_size=2,
    engram_layer_ids=(1, 4),
    engram_max_ngram_size=3,
    engram_vocab_size=50,
    engram_n_heads=2,
    engram_head_dim=32,
    engram_compressed_vocab_size=COMPRESSED_VOCAB,
    # Two of the target layers take an engram lookup first, which their inputs include.
    dspark_block_size=4,
    dspark_noise_token_id=VOCAB - 1,
    dspark_target_layer_ids=(1, 4, 6),
    dspark_markov_rank=8,
    dspark_n_routed_experts=6,
    dspark_n_activated_experts=3,
)
LAYOUT = engram.EngramLayout.from_args(TINY)
TINY = dataclasses.replace(
    TINY, engram_num_embeddings=tuple(sum(p for per in layer for p in per) for layer in LAYOUT.primes)
)
TOKENS = 20


def bf16_exact(x):
    return x.to(torch.bfloat16).float()


def build(g):
    """The reference Transformer with random weights; the engram's token map is random too."""
    token_map = torch.randint(0, COMPRESSED_VOCAB, (VOCAB,), generator=g)
    engram.build_compressed_token_map = lambda tokenizer: (token_map.tolist(), COMPRESSED_VOCAB)
    # The tables are written dequantized, so a lookup reads its row as stored.
    model.ParallelEngramEmbedding.forward = lambda self, ids: F.embedding(ids, self.weight)
    m = model.Transformer(TINY).float()
    # The draft stages draw from a generator of their own, after the backbone, which so keeps the
    # weights and tokens it had without them.
    params = sorted(m.named_parameters())
    backbone = [(name, p, g) for name, p in params if not name.startswith("mtp.")]
    stages = torch.Generator().manual_seed(52)
    drafter = [(name, p, stages) for name, p in params if name.startswith("mtp.")]
    for name, p, g in backbone + drafter:
        if name.endswith("engram.embed.scale"):
            continue
        last = name.split(".")[-2] if name.endswith(".weight") else name.split(".")[-1]
        if "norm" in last or last in ("q_weight", "k_weight"):
            value = 1 + 0.1 * torch.randn(p.shape, generator=g)
        elif last in ("attn_sink", "embed") or name == "embed.weight":
            value = torch.randn(p.shape, generator=g)
        elif last.endswith("_base"):
            value = 0.5 * torch.randn(p.shape, generator=g)
        elif last.endswith("_scale"):
            value = 1 + 0.2 * torch.randn(p.shape, generator=g)
        elif last == "bias":
            value = 0.1 * torch.randn(p.shape, generator=g)
        else:
            value = torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5
        p.data = bf16_exact(value)
    return m, token_map


NAMES = {
    "attn_norm.weight": "attn_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "hc_attn_fn": "hc_attn_fn.weight",
    "hc_attn_base": "hc_attn_base.weight",
    "hc_attn_scale": "hc_attn_scale.weight",
    "hc_ffn_fn": "hc_ffn_fn.weight",
    "hc_ffn_base": "hc_ffn_base.weight",
    "hc_ffn_scale": "hc_ffn_scale.weight",
    "attn.attn_sink": "attn_sinks.weight",
    "attn.wq_a.weight": "attn_q_a.weight",
    "attn.q_norm.weight": "attn_q_a_norm.weight",
    "attn.wq_b.weight": "attn_q_b.weight",
    "attn.wkv.weight": "attn_kv.weight",
    "attn.kv_norm.weight": "attn_kv_a_norm.weight",
    "attn.wo_a.weight": "attn_output_a.weight",
    "attn.wo_b.weight": "attn_output_b.weight",
    "attn.compressor.wkv.weight": "attn_compressor_kv.weight",
    "attn.compressor.wgate.weight": "attn_compressor_gate.weight",
    "attn.compressor.norm.weight": "attn_compressor_norm.weight",
    "attn.indexer.wq_b.weight": "indexer.attn_q_b.weight",
    "attn.indexer.weights_proj.weight": "indexer.proj.weight",
    "attn.indexer.wk.weight": "indexer.attn_k.weight",
    "attn.indexer.k_norm.weight": "indexer.k_norm.weight",
    "ffn.gate.weight": "ffn_gate_inp.weight",
    "ffn.gate.bias": "exp_probs_b.bias",
    "ffn.shared_experts.w1.weight": "ffn_gate_shexp.weight",
    "ffn.shared_experts.w3.weight": "ffn_up_shexp.weight",
    "ffn.shared_experts.w2.weight": "ffn_down_shexp.weight",
    "engram.embed.weight": "engram_embd.weight",
    "engram.wkv.weight": "engram_wkv.weight",
    "engram.q_weight": "engram_q.weight",
    "engram.k_weight": "engram_k.weight",
}
EXPERTS = {"w1": "ffn_gate_exps.weight", "w3": "ffn_up_exps.weight", "w2": "ffn_down_exps.weight"}


def write_tiny(m, token_map):
    """The tiny model as the DeepSeek-V4.1 GGUFs lay it out: matrices in bf16, the rest in f32."""
    writer = GGUFWriter(str(HERE / "tiny.gguf"), "deepseek41")
    a = TINY
    keys = {
        "block_count": a.n_layers,
        "context_length": a.max_seq_len,
        "embedding_length": a.dim,
        "attention.head_count": a.n_heads,
        "attention.head_count_kv": 1,
        "attention.key_length": a.head_dim,
        "attention.value_length": a.head_dim,
        "rope.dimension_count": a.rope_head_dim,
        "attention.q_lora_rank": a.q_lora_rank,
        "attention.output_group_count": a.o_groups,
        "attention.output_lora_rank": a.o_lora_rank,
        "attention.sliding_window": a.window_size,
        "attention.layer_norm_rms_epsilon": a.norm_eps,
        "rope.freq_base": a.rope_theta,
        "attention.compress_rope_freq_base": a.compress_rope_theta,
        "rope.scaling.type": "yarn",
        "rope.scaling.factor": a.rope_factor,
        "rope.scaling.original_context_length": a.original_seq_len,
        "rope.scaling.yarn_beta_fast": float(a.beta_fast),
        "rope.scaling.yarn_beta_slow": float(a.beta_slow),
        "expert_count": a.n_routed_experts,
        "expert_used_count": a.n_activated_experts,
        "expert_feed_forward_length": a.moe_inter_dim,
        "expert_shared_count": a.n_shared_experts,
        "expert_weights_scale": a.route_scale,
        "expert_weights_norm": a.norm_topk_prob,
        "expert_scoring_func": a.score_func,
        "swiglu_clamp_exp": [a.swiglu_limit] * a.n_layers,
        "swiglu_clamp_shexp": [a.swiglu_limit] * a.n_layers,
        "attention.indexer.head_count": a.index_n_heads,
        "attention.indexer.key_length": a.index_head_dim,
        "attention.indexer.top_k": a.index_topk,
        "attention.compress_ratios": list(a.compress_ratios[: a.n_layers]),
        "kv_source_layer_ids": list(a.kv_source_layers),
        "index_source_layer_ids": list(a.index_source_layers),
        "attention.candidate_source_layer_id": a.candidate_source_layer,
        "attention.candidate_topk_blocks": a.candidate_topk_blocks,
        "attention.candidate_block_size": a.candidate_block_size,
        "hyper_connection.count": a.hc_mult,
        "hyper_connection.sinkhorn_iterations": a.hc_sinkhorn_iters,
        "hyper_connection.epsilon": a.hc_eps,
        "hash_layer_count": 0,
        "engram.present": True,
        "engram.layer_ids": list(a.engram_layer_ids),
        "engram.num_embeddings": list(a.engram_num_embeddings),
        "engram_head_dim": a.engram_head_dim,
        "engram_n_heads": a.engram_n_heads,
        "engram_max_ngram_size": a.engram_max_ngram_size,
        "engram_vocab_size": a.engram_vocab_size,
        "engram_compressed_vocab_size": a.engram_compressed_vocab_size,
        "engram_pad_token_id": a.engram_pad_id,
    }
    for key, value in keys.items():
        writer.add_key_value(f"deepseek41.{key}", value, *value_type(value))

    def matrix(name, value):
        bits = value.to(torch.bfloat16).view(torch.int16).numpy()
        writer.add_tensor(name, bits, raw_shape=bits.shape, raw_dtype=GGMLQuantizationType.BF16)

    def vector(name, value):
        writer.add_tensor(name, np.ascontiguousarray(value.float().numpy()))

    params = dict(m.named_parameters())
    matrix("token_embd.weight", params["embed.weight"].data)
    matrix("output.weight", params["head.weight"].data)
    vector("output_norm.weight", params["norm.weight"].data)
    for i in range(TINY.n_layers):
        for official, name in NAMES.items():
            p = params.get(f"layers.{i}.{official}")
            if p is None:
                continue
            value = p.data
            if official == "attn.wo_a.weight":
                value = value.unflatten(0, (TINY.o_groups, TINY.o_lora_rank))
            if value.dim() == 1 or official.startswith("hc_"):
                vector(f"blk.{i}.{name}", value)
            else:
                matrix(f"blk.{i}.{name}", value)
        for w, name in EXPERTS.items():
            stack = torch.stack([params[f"layers.{i}.ffn.experts.{e}.{w}.weight"].data for e in range(TINY.n_routed_experts)])
            matrix(f"blk.{i}.{name}", stack)
    hashes = m.engram_hash
    writer.add_tensor("engram_multipliers.weight", hashes.multipliers.numpy().astype(np.int64))
    writer.add_tensor("engram_offsets.weight", hashes.offsets.numpy().astype(np.int64))
    writer.add_tensor("engram_primes.weight", hashes.primes.flatten(1).numpy().astype(np.int64))
    writer.add_tensor("engram_token_map.weight", token_map.numpy().astype(np.int32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def write_draft(m):
    """The draft stages as the drafter's own GGUF lays them out: the `dflash` architecture, each
    stage a `blk`, the output projection's groups in one 2-D matrix, and the noise token as the
    tokenizer's mask token."""
    writer = GGUFWriter(str(HERE / "draft.gguf"), "dflash")
    a = TINY
    stages = a.n_mtp_layers
    keys = {
        "block_count": stages,
        "context_length": a.max_seq_len,
        "embedding_length": a.dim,
        "attention.head_count": a.n_heads,
        "attention.head_count_kv": 1,
        "attention.key_length": a.head_dim,
        "attention.value_length": a.head_dim,
        "rope.dimension_count": a.rope_head_dim,
        "rope.freq_base": a.rope_theta,
        "attention.layer_norm_rms_epsilon": a.norm_eps,
        "attention.q_lora_rank": a.q_lora_rank,
        "attention.sliding_window": a.window_size,
        "expert_count": a.dspark_n_routed_experts,
        "expert_used_count": a.dspark_n_activated_experts,
        "expert_feed_forward_length": a.moe_inter_dim,
        "expert_shared_count": a.n_shared_experts,
        "expert_weights_scale": a.route_scale,
        "expert_weights_norm": a.norm_topk_prob,
        "expert_gating_func": 4,
        "swiglu_clamp_exp": [a.swiglu_limit] * stages,
        "swiglu_clamp_shexp": [a.swiglu_limit] * stages,
        "attention.output_group_count": a.o_groups,
        "attention.output_lora_rank": a.o_lora_rank,
        "attention.compress_ratios": list(a.compress_ratios[a.n_layers :]),
        "hyper_connection.count": a.hc_mult,
        "hyper_connection.sinkhorn_iterations": a.hc_sinkhorn_iters,
        "hyper_connection.epsilon": a.hc_eps,
        "block_size": a.dspark_block_size,
        "target_layers": list(a.dspark_target_layer_ids),
        "sample_from_anchor": True,
        "has_confidence_head": True,
    }
    for key, value in keys.items():
        writer.add_key_value(f"dflash.{key}", value, *value_type(value))
    writer.add_key_value("tokenizer.ggml.mask_token_id", a.dspark_noise_token_id, GGUFValueType.UINT32)

    def matrix(name, value):
        bits = value.to(torch.bfloat16).view(torch.int16).numpy()
        writer.add_tensor(name, bits, raw_shape=bits.shape, raw_dtype=GGMLQuantizationType.BF16)

    def vector(name, value):
        writer.add_tensor(name, np.ascontiguousarray(value.float().numpy()))

    params = dict(m.named_parameters())
    last = f"mtp.{stages - 1}"
    matrix("fc.weight", params["mtp.0.main_proj.weight"].data)
    vector("enc.output_norm.weight", params["mtp.0.main_norm.weight"].data)
    vector("output_norm.weight", params[f"{last}.norm.weight"].data)
    matrix("markov_w1.weight", params[f"{last}.markov_head.embed.weight"].data)
    matrix("markov_w2.weight", params[f"{last}.markov_head.head.weight"].data)
    vector("conf_proj.weight", params[f"{last}.confidence_head.proj.weight"].data)
    for s in range(stages):
        for official, name in NAMES.items():
            p = params.get(f"mtp.{s}.{official}")
            if p is None:
                continue
            if p.dim() == 1 or official.startswith("hc_"):
                vector(f"blk.{s}.{name}", p.data)
            else:
                matrix(f"blk.{s}.{name}", p.data)
        for w, name in EXPERTS.items():
            stack = [params[f"mtp.{s}.ffn.experts.{e}.{w}.weight"].data for e in range(a.dspark_n_routed_experts)]
            matrix(f"blk.{s}.{name}", torch.stack(stack))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# DFly2, written here from its description: three stages that attend over the keys of three backbone
# layers (their window and their indexer's compressed picks) beside the block's own, the anchor slot
# fused with the backbone's last hidden state, and a correction that picks each draft in turn.
# Its parts follow AngelSpec and its reading of the backbone follows Jucee, both Apache-2.0.
DFLY_BLOCK = 4
DFLY_LAYERS = (2, 4, 6)
DFLY_SOURCES = (2, 4, 4)
DFLY_SLOTS = 16
# The stages rotate as the compressed layers whose keys they read.
DFLY = dataclasses.replace(TINY, compress_ratios=TINY.compress_ratios[: TINY.n_layers] + (2,) * TINY.n_mtp_layers)
dfly_closest = {}


class DFly2Attention(model.Attention):
    """A stage's attention over the keys handed to it and the block's own, each token seeing all."""

    def forward(self, x, start_pos, context):
        bsz, block, _ = x.size()
        rd = self.rope_head_dim
        freqs_cis = self.freqs_cis[start_pos : start_pos + block]
        q = self.wq_b(self.q_norm(self.wq_a(x))).unflatten(-1, (self.n_local_heads, self.head_dim))
        model.apply_rotary_emb(q[..., -rd:], freqs_cis)
        kv = self.kv_norm(self.wkv(x))
        model.apply_rotary_emb(kv[..., -rd:], freqs_cis)
        act_quant(kv, model.fp8_block_size, model.scale_fmt, model.scale_dtype, True)
        keys = torch.cat([context.unsqueeze(0), kv], dim=1)
        every = torch.arange(keys.size(1), dtype=torch.int32).view(1, 1, -1).expand(bsz, block, -1).contiguous()
        o = sparse_attn(q, keys, self.attn_sink, every, self.softmax_scale)
        model.apply_rotary_emb(o[..., -rd:], freqs_cis, True)
        o = o.view(bsz, block, self.n_local_groups, -1)
        act_quant(o, model.fp8_block_size, model.scale_fmt, model.scale_dtype, True)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        return self.wo_b(torch.einsum("bsgd,grd->bsgr", o, wo_a).flatten(2))


class DFly2Block(model.Block):
    attention_cls = DFly2Attention


def rms(x, weight):
    x = x.float()
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + TINY.norm_eps))


def dfly2_build():
    """The stages, fusion and correction with random weights from a generator of their own."""
    g = torch.Generator().manual_seed(65)
    stages = [DFly2Block(TINY.n_layers + s, DFLY).float() for s in range(TINY.n_mtp_layers)]
    for stage in stages:
        for name, p in sorted(stage.named_parameters()):
            last = name.split(".")[-2] if name.endswith(".weight") else name.split(".")[-1]
            if "norm" in last:
                value = 1 + 0.1 * torch.randn(p.shape, generator=g)
            elif last == "attn_sink":
                value = torch.randn(p.shape, generator=g)
            elif last.endswith("_base"):
                value = 0.5 * torch.randn(p.shape, generator=g)
            elif last.endswith("_scale"):
                value = 1 + 0.2 * torch.randn(p.shape, generator=g)
            elif last == "bias":
                value = 0.1 * torch.randn(p.shape, generator=g)
            else:
                value = torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5
            p.data = bf16_exact(value)
    a = TINY
    dim, heads, hd = a.dim, a.n_heads, a.head_dim

    def lin(rows, cols):
        return bf16_exact(torch.randn(rows, cols, generator=g) / cols**0.5)

    def norm(n):
        return bf16_exact(1 + 0.1 * torch.randn(n, generator=g))

    def noise(*shape, scale=1.0):
        return bf16_exact(scale * torch.randn(*shape, generator=g))

    fusion = {
        "eh_proj": lin(dim, 2 * dim),
        "enorm": norm(dim),
        "hnorm": norm(dim),
        # Each channel's gate on the fusion, as the file keeps it beside eh_proj.
        "gate": noise(dim, scale=0.1),
    }
    correction = {
        "hidden_norm": norm(dim),
        "embed_norm": norm(dim),
        "ffn_gate": lin(dim, 2 * dim),
        "ffn_up": lin(dim, 2 * dim),
        "ffn_down": lin(dim, dim),
        "attn_q_a": lin(a.q_lora_rank, 2 * dim),
        "attn_q_a_norm": norm(a.q_lora_rank),
        "attn_q_b": lin(heads * hd, a.q_lora_rank),
        "attn_kv": lin(hd, 2 * dim),
        "attn_kv_a_norm": norm(hd),
        "attn_sinks": noise(heads),
        "block_sinks": noise(heads),
        "block_rel_bias": noise(heads, DFLY_SLOTS, scale=0.5),
        "block_gate": lin(heads, 2 * dim),
        "block_gate_bias": noise(heads, DFLY_SLOTS, scale=0.5),
        "attn_output_a": lin(a.o_groups * a.o_lora_rank, heads * hd // a.o_groups),
        "attn_output_b": lin(dim, a.o_groups * a.o_lora_rank),
    }
    return stages, fusion, correction, norm(dim)


def dfly2_context(m, layer, source, picked, last):
    """The keys a stage reads at backbone `layer` after position `last`: its window, oldest first,
    then the compressed keys of `source` at the indexer's picks."""
    win = TINY.window_size
    ring = m.layers[layer].attn.window_kv_cache[0]
    window = [ring[p % win] for p in range(max(0, last + 1 - win), last + 1)]
    cache = m.layers[source].attn.compress_kv_cache[0]
    return torch.stack(window + [cache[p] for p in picked])


def dfly2_draft(fly, m, anchor, start, contexts, hidden):
    """What DFly2 drafts at positions from `start` after the anchor token there: the stages' rows
    for the head, then each slot's logits, pick and the pick's probability."""
    stages, fusion, c, output_norm = fly
    a = TINY
    heads, hd, rd = a.n_heads, a.head_dim, a.rope_head_dim
    ids = torch.full((1, DFLY_BLOCK), a.dspark_noise_token_id)
    ids[0, 0] = anchor
    x = m.embed(ids)
    first = x[0, 0]
    joined = torch.cat([rms(first, fusion["enorm"]), rms(hidden, fusion["hnorm"])])
    fused = fusion["gate"] * F.linear(joined, fusion["eh_proj"])
    h = x.unsqueeze(2).repeat(1, 1, a.hc_mult, 1)
    h[0, 0] = first + fused
    pre = model.make_identity_pre_mix(h, a.hc_mult)
    for stage, context in zip(stages, contexts):
        h, pre = stage(h, start, pre, None, context)
    rows = rms(stages[-1].hc_pre(h, pre), output_norm)[0]
    freqs = stages[0].attn.freqs_cis
    scale = hd**-0.5

    def embedded(token):
        return m.embed(torch.tensor([[token]]))[0, 0]

    def joined(k, token):
        return torch.cat([rms(rows[k], c["hidden_norm"]), rms(embedded(token), c["embed_norm"])])

    def block_key(inputs, position):
        kv = rms(F.linear(inputs, c["attn_kv"]), c["attn_kv_a_norm"]).view(1, 1, hd)
        model.apply_rotary_emb(kv[..., -rd:], freqs[position : position + 1])
        return kv[0, 0]

    keys = [block_key(joined(0, anchor), start)]
    previous, logits_out, picks, probs = anchor, [], [], []
    for k in range(1, DFLY_BLOCK):
        position = start + k
        inputs = joined(k, previous)
        mlp = F.linear(F.silu(F.linear(inputs, c["ffn_gate"])) * F.linear(inputs, c["ffn_up"]), c["ffn_down"])
        q = F.linear(rms(F.linear(inputs, c["attn_q_a"]), c["attn_q_a_norm"]), c["attn_q_b"]).view(1, 1, heads, hd)
        model.apply_rotary_emb(q[..., -rd:], freqs[position : position + 1])
        keys.append(block_key(inputs, position))
        context = contexts[-1]
        every = torch.arange(context.size(0), dtype=torch.int32).view(1, 1, -1)
        read = sparse_attn(q, context.unsqueeze(0), c["attn_sinks"], every, scale)[0, 0]
        block = torch.stack(keys)
        back = k - torch.arange(k + 1)
        scores = torch.einsum("hd,jd->hj", q[0, 0], block) * scale + c["block_rel_bias"][:, back]
        top = torch.maximum(scores.amax(-1), c["block_sinks"])
        weights = (scores - top[:, None]).exp()
        total = weights.sum(-1) + (c["block_sinks"] - top).exp()
        gate = torch.tanh(F.linear(inputs, c["block_gate"]) + c["block_gate_bias"][:, k])
        o = (read + gate[:, None] * (weights @ block) / total[:, None]).view(1, 1, heads, hd)
        model.apply_rotary_emb(o[..., -rd:], freqs[position : position + 1], True)
        wo_a = c["attn_output_a"].view(a.o_groups, a.o_lora_rank, -1)
        o = torch.einsum("gd,grd->gr", o.view(a.o_groups, -1), wo_a).flatten()
        y = mlp + F.linear(o, c["attn_output_b"]) + rows[k]
        logits = F.linear(y, m.head.weight)
        best = logits.topk(2).values
        dfly_closest["argmax"] = min(dfly_closest.get("argmax", 1.0), float((best[0] - best[1]) / best[0].abs()))
        previous = int(logits.argmax())
        logits_out.append(logits)
        picks.append(previous)
        probs.append(float(torch.softmax(logits, -1)[previous]))
    return rows, torch.stack(logits_out), torch.tensor(picks, dtype=torch.int32), torch.tensor(probs)


def write_dfly2(fly):
    """The DFly2 drafter as its GGUF lays it out: the `dflash` architecture of kind `dfly2`, each
    stage a `blk`, then `fusion.*`, `corr.*` and `output_norm`."""
    stages, fusion, correction, output_norm = fly
    writer = GGUFWriter(str(HERE / "dfly2-draft.gguf"), "dflash")
    a = TINY
    count = len(stages)
    keys = {
        "kind": "dfly2",
        "block_count": count,
        "context_length": a.max_seq_len,
        "embedding_length": a.dim,
        "feed_forward_length": a.moe_inter_dim,
        "attention.head_count": a.n_heads,
        "attention.head_count_kv": 1,
        "attention.key_length": a.head_dim,
        "attention.value_length": a.head_dim,
        "rope.dimension_count": a.rope_head_dim,
        "rope.freq_base": a.compress_rope_theta,
        "rope.scaling.type": "yarn",
        "rope.scaling.factor": a.rope_factor,
        "rope.scaling.original_context_length": a.original_seq_len,
        "rope.scaling.yarn_beta_fast": float(a.beta_fast),
        "rope.scaling.yarn_beta_slow": float(a.beta_slow),
        "attention.layer_norm_rms_epsilon": a.norm_eps,
        "attention.q_lora_rank": a.q_lora_rank,
        "attention.sliding_window": a.window_size,
        "attention.indexer.top_k": a.index_topk,
        "expert_count": a.dspark_n_routed_experts,
        "expert_used_count": a.dspark_n_activated_experts,
        "expert_feed_forward_length": a.moe_inter_dim,
        "expert_shared_count": a.n_shared_experts,
        "expert_weights_scale": a.route_scale,
        "expert_weights_norm": a.norm_topk_prob,
        "expert_gating_func": 4,
        "swiglu_clamp_exp": [a.swiglu_limit] * count,
        "swiglu_clamp_shexp": [a.swiglu_limit] * count,
        "attention.output_group_count": a.o_groups,
        "attention.output_lora_rank": a.o_lora_rank,
        "attention.compress_ratios": [0] * count,
        "hyper_connection.count": a.hc_mult,
        "hyper_connection.sinkhorn_iterations": a.hc_sinkhorn_iters,
        "hyper_connection.epsilon": a.hc_eps,
        "hyper_connection.single_pass": True,
        "block_size": DFLY_BLOCK,
        "attention.causal": False,
        "target_kv_layers": list(DFLY_LAYERS),
        "target_index_layers": list(DFLY_LAYERS),
        "sample_from_anchor": False,
        "has_confidence_head": False,
    }
    for key, value in keys.items():
        writer.add_key_value(f"dflash.{key}", value, *value_type(value))
    writer.add_key_value("tokenizer.ggml.mask_token_id", a.dspark_noise_token_id, GGUFValueType.UINT32)

    def matrix(name, value):
        bits = value.to(torch.bfloat16).view(torch.int16).numpy()
        writer.add_tensor(name, bits, raw_shape=bits.shape, raw_dtype=GGMLQuantizationType.BF16)

    def vector(name, value):
        writer.add_tensor(name, np.ascontiguousarray(value.float().numpy()))

    for s, stage in enumerate(stages):
        params = dict(stage.named_parameters())
        for official, name in NAMES.items():
            p = params.get(official)
            if p is None:
                continue
            if p.dim() == 1 or official.startswith("hc_"):
                vector(f"blk.{s}.{name}", p.data)
            else:
                matrix(f"blk.{s}.{name}", p.data)
        for w, name in EXPERTS.items():
            stack = [params[f"ffn.experts.{e}.{w}.weight"].data for e in range(a.dspark_n_routed_experts)]
            matrix(f"blk.{s}.{name}", torch.stack(stack))
    vector("output_norm.weight", output_norm)
    matrix("fusion.eh_proj.weight", fusion["eh_proj"])
    for name in ("enorm", "hnorm", "gate"):
        vector(f"fusion.{name}.weight", fusion[name])
    for name, value in correction.items():
        if value.dim() == 2 and name not in ("block_rel_bias", "block_gate_bias"):
            matrix(f"corr.{name}.weight", value)
        else:
            vector(f"corr.{name}.weight", value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def value_type(value):
    def of(v):
        if isinstance(v, bool):
            return GGUFValueType.BOOL
        if isinstance(v, int):
            return GGUFValueType.INT32
        if isinstance(v, float):
            return GGUFValueType.FLOAT32
        return GGUFValueType.STRING

    if isinstance(value, list):
        return GGUFValueType.ARRAY, of(value[0])
    return (of(value),)


# Records of what the reference computes inside the model, by name, one entry per call.
records = defaultdict(list)
# The position of the token running, while the model runs, and whether the draft stages run.
running = {"position": None, "drafting": False}


def record_calls(cls, method, record, positions=4):
    """Records calls to `method` for the first `positions` tokens, outside the draft stages."""
    original = getattr(cls, method)

    def wrapper(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if running["position"] is not None and running["position"] < positions and not running["drafting"]:
            record(self, args, result)
        return result

    setattr(cls, method, wrapper)


def record_mixes(block, args, result):
    x, hc_fn = args[0], args[1]
    kind = "attn" if hc_fn is block.hc_attn_fn else "ffn"
    pre, post, comb = result
    prefix = f"blk.{block.layer_id}.hc_{kind}"
    for part, value in [("input", x), ("pre", pre), ("post", post), ("comb", comb)]:
        records[f"{prefix}.{part}"].append(value[0, 0].clone())


def record_collapse(block, args, result):
    x, mix = args
    records["collapse.stream"].append(x[0, 0].clone())
    records["collapse.mix"].append(mix[0, 0].clone())
    records["collapse.output"].append(result[0, 0].clone())


def record_expand(block, args, result):
    x, residual, post, comb = args
    for part, value in [("input", x), ("residual", residual), ("post", post), ("comb", comb), ("output", result)]:
        records[f"expand.{part}"].append(value[0, 0].clone())


def record_moe(moe, args, result):
    x = args[0].reshape(-1, moe.dim)
    weights, experts = moe.gate(x)
    parts = [("input", x), ("weights", weights), ("experts", experts.int()), ("output", result.reshape(-1, moe.dim))]
    for part, value in parts:
        records[f"moe.{moe.layer_id}.{part}"].append(value[0].clone())


def record_attention(attention, args, result):
    for part, value in [("input", args[0]), ("output", result)]:
        records[f"attn.{attention.layer_id}.{part}"].append(value[0, 0].clone())


def record_compressor(compressor, args, result):
    if result is not None:
        records[f"compressor.{compressor.layer_id}.latents"].append(result[0, 0].clone())


# Each index layer's picks and the candidate source's mask, by position; -1 and 0 pad them.
picks = {}
candidates = {}


def record_indexer(indexer, args, result):
    position, offset = running["position"], args[4]
    chosen = result[0, 0] - offset
    picks.setdefault(indexer.layer_id, torch.full((TOKENS, TINY.index_topk), -1, dtype=torch.int32))
    picks[indexer.layer_id][position, : len(chosen)] = chosen
    if indexer.is_candidate_source:
        mask = model.shared_attn.candidates[0, 0]
        candidates.setdefault(indexer.layer_id, torch.zeros(TOKENS, TOKENS, dtype=torch.int32))
        candidates[indexer.layer_id][position, : len(mask)] = mask.int()


def record_hashes(hash_state, args, result):
    records["engram.tokens"].append(args[0][0, 0].int())
    records["engram.rows"].append(result[0, 0].int())


def record_engram(engram, args, result):
    records[f"engram.{engram.layer_id}.input"].append(args[0][0, 0].clone())
    records[f"engram.{engram.layer_id}.output"].append(result[0, 0].clone())


# Clamped expert activations, to show the tests reach every clamp.
clamped = defaultdict(int)


def count_clamps(expert, args, result):
    gate, up = expert.w1(args[0]), expert.w3(args[0])
    clamped["gate"] += int((gate > expert.swiglu_limit).sum())
    clamped["up"] += int((up > expert.swiglu_limit).sum())
    clamped["-up"] += int((up < -expert.swiglu_limit).sum())


record_calls(model.Block, "hc_mixes", record_mixes)
record_calls(model.Block, "hc_pre", record_collapse)
record_calls(model.Block, "hc_post", record_expand)
record_calls(model.MoE, "forward", record_moe)
record_calls(model.Attention, "forward", record_attention, positions=TOKENS)
record_calls(model.Compressor, "forward", record_compressor, positions=TOKENS)
record_calls(model.Indexer, "forward", record_indexer, positions=TOKENS)
# The backbone's last hidden state, after its final norm, as the head reads it at each position.
heads_read = []
_head_forward = model.ParallelHead.forward


def head_forward(self, x, full_logits=False):
    if running["position"] is not None and not running["drafting"]:
        heads_read.append(x[0, -1].clone())
    return _head_forward(self, x, full_logits)


model.ParallelHead.forward = head_forward
record_calls(engram.NgramHashState, "forward", record_hashes, positions=TOKENS)
record_calls(model.Engram, "forward", record_engram, positions=TOKENS)
record_calls(model.Expert, "forward", count_clamps)


def stacked(prefixes):
    return {name: torch.stack(values) for name, values in records.items() if name.startswith(prefixes)}


def prefill_matches_decode(m, tokens, logits, split):
    """Whether the reference gives a prefilled chunk and the tokens after it the logits it gives
    tokens fed one at a time."""
    fresh = model.Transformer(TINY).float()
    fresh.load_state_dict(m.state_dict())
    got = [fresh(tokens[:, :split], 0)[1][0]]
    got += [fresh(tokens[:, p : p + 1], p)[1][0] for p in range(split, TOKENS)]
    want = torch.stack(logits[split - 1 :])
    worst = float(((torch.stack(got) - want).abs() / want.abs().clamp_min(1)).max())
    assert worst < 1e-5, worst
    return worst


def draft(m, token, main_hidden, position):
    """What the stages draft after `position` from the backbone's next `token`: the block's tokens,
    its logits and its confidences; none at the first position, which only fills their windows.
    Notes how near each draft's pick comes to the logit after it."""
    running["drafting"] = True
    drafted = m.forward_spec(token, main_hidden, position)
    running["drafting"] = False
    if drafted is None:
        return None
    ids, logits, confidence = drafted
    logits[0].topk(1, dim=-1)
    return ids[0].clone(), logits[0].clone(), confidence[0].clone()


def prefill_drafts_match(m, tokens, drafts, split):
    """Whether the stages draft what they drafted after single tokens once their windows are filled
    from a prefilled chunk."""
    fresh = model.Transformer(TINY).float()
    fresh.load_state_dict(m.state_dict())
    _, _, main_hidden = fresh(tokens[:, :split], 0)
    assert fresh.forward_spec(tokens[:, split : split + 1], main_hidden, 0) is None
    worst = 0.0
    for p in range(split, TOKENS - 1):
        _, _, main_hidden = fresh(tokens[:, p : p + 1], p)
        ids, logits, _ = fresh.forward_spec(tokens[:, p + 1 : p + 2], main_hidden, p)
        want_ids, want_logits, _ = drafts[p - 1]
        assert torch.equal(ids[0], want_ids), (p, ids, want_ids)
        worst = max(worst, float(((logits[0] - want_logits).abs() / want_logits.abs().clamp_min(1)).max()))
    assert worst < 1e-5, worst
    return worst


def dfly2_step(fly, m, tokens, last):
    """DFly2's draft after position `last` from the anchor, the token after it, its rounding calls
    kept apart from the backbone's."""
    saved = dict(closest)
    closest.clear()
    running["drafting"] = True
    none = torch.full((TINY.index_topk,), -1)
    picked = [picks[layer][last] if layer in picks else none for layer in DFLY_LAYERS]
    contexts = [
        dfly2_context(m, layer, source, [int(p) for p in chosen if p >= 0], last)
        for layer, source, chosen in zip(DFLY_LAYERS, DFLY_SOURCES, picked)
    ]
    drafted = dfly2_draft(fly, m, int(tokens[0, last + 1]), last + 1, contexts, heads_read[last])
    running["drafting"] = False
    for kind, distance in closest.items():
        dfly_closest[kind] = min(dfly_closest.get(kind, 1.0), distance)
    closest.clear()
    closest.update(saved)
    return drafted


def run_tiny():
    g = torch.Generator().manual_seed(43)
    m, token_map = build(g)
    write_tiny(m, token_map)
    write_draft(m)
    tokens = torch.randint(0, VOCAB, (1, TOKENS), generator=g)
    for i, layer in enumerate(m.layers):
        if layer.attn.compressor is not None:
            layer.attn.compressor.layer_id = i
        if layer.attn.indexer is not None:
            layer.attn.indexer.layer_id = i
    logits, hidden, drafts = [], [], []
    fly, flown = dfly2_build(), []
    write_dfly2(fly)
    for position in range(TOKENS):
        running["position"] = position
        _, out, main_hidden = m(tokens[:, position : position + 1], position)
        logits.append(out[0].clone())
        hidden.append(main_hidden[0, 0].clone())
        if position + 1 < TOKENS:
            drafted = draft(m, tokens[:, position + 1 : position + 2], main_hidden, position)
            if drafted is not None:
                drafts.append(drafted)
            flown.append(dfly2_step(fly, m, tokens, position))
    running["position"] = None
    assert min(closest.values()) >= MARGIN, closest
    write("hyper.gguf", stacked(("blk.", "collapse.", "expand.")))
    assert len(clamped) == 3 and all(clamped.values()), clamped
    write("moe.gguf", stacked(("moe.",)))
    for i, layer in enumerate(m.layers):
        if layer.attn.compressor is not None:
            rows = layer.attn.compress_kv_cache[0, : TOKENS // layer.attn.compress_ratio]
            records[f"compressor.{i}.keys"].extend(rows.clone())
    write("attention.gguf", stacked(("attn.",)))
    write("compressor.gguf", stacked(("compressor.",)))
    indexer = {f"indexer.{i}.picks": value for i, value in picks.items()}
    indexer |= {f"indexer.{i}.candidates": value for i, value in candidates.items()}
    for i, layer in enumerate(m.layers):
        if layer.attn.indexer is not None and layer.attn.indexer.owns_k:
            indexer[f"indexer.{i}.keys"] = layer.attn.indexer.k_cache[0, : TOKENS // layer.attn.compress_ratio]
    write("indexer.gguf", indexer)
    write("engram.gguf", stacked(("engram.",)))
    write("model.gguf", {"model.tokens": tokens[0].int(), "model.logits": torch.stack(logits)})
    print("prefill against decode, worst:", prefill_matches_decode(m, tokens, logits, split=11))
    # A draft at each position from the second, made from the token after it.
    write(
        "dspark.gguf",
        {
            "draft.hidden": torch.stack(hidden),
            "draft.positions": torch.arange(1, TOKENS - 1, dtype=torch.int32),
            "draft.tokens": torch.stack([d[0] for d in drafts]).int(),
            "draft.logits": torch.stack([d[1] for d in drafts]),
            "draft.confidence": torch.stack([d[2] for d in drafts]),
        },
    )
    print("drafts after a prefill against single tokens, worst:", prefill_drafts_match(m, tokens, drafts, split=11))
    rows, flown_logits, picked, probs = (torch.stack(part) for part in zip(*flown))
    write(
        "dfly2.gguf",
        {
            "dfly2.hidden": torch.stack(heads_read),
            "dfly2.positions": torch.arange(1, TOKENS, dtype=torch.int32),
            "dfly2.rows": rows,
            "dfly2.logits": flown_logits,
            "dfly2.tokens": picked,
            "dfly2.probs": probs,
        },
    )
    assert min(dfly_closest.values()) >= MARGIN, dfly_closest
    print("DFly2 closest calls:", dfly_closest)
    accepted = [int(d[0][1] == tokens[0, p + 2]) for p, d in enumerate(drafts, start=1) if p + 2 < TOKENS]
    print("closest calls:", closest, "first drafts equal to the next token:", sum(accepted), "of", len(accepted))


write("ops.gguf", ops())
run_tiny()
