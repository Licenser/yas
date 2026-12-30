#!/usr/bin/env python3
"""Writes a tiny GLM-5.4 with random weights and the logits that Transformers gives for it, for the tests to match.

    python -I generate.py

It takes a Transformers with the model `glm_loop`. The keys go through f16 on their way into the cache, as yas keeps
them.
"""

from pathlib import Path

import torch
from gguf import GGUFWriter
from transformers.cache_utils import DynamicCache
from transformers.models.glm_loop import modeling_glm_loop as reference
from transformers.models.glm_loop.configuration_glm_loop import GlmLoopTextConfig

HERE = Path(__file__).resolve().parent
ARCH = "glm-loop"
TOKENS = 24
SEED = 1
# How near a pick may come to the one it wins against, where the rounding of floats decides.
MARGIN = 1e-4
torch.set_grad_enabled(False)

config = GlmLoopTextConfig(
    vocab_size=64,
    hidden_size=48,
    intermediate_size=40,
    moe_intermediate_size=20,
    num_hidden_layers=9,
    num_attention_heads=4,
    num_key_value_heads=4,
    n_shared_experts=1,
    n_routed_experts=6,
    num_experts_per_tok=2,
    routed_scaling_factor=2.5,
    norm_topk_prob=True,
    n_group=1,
    topk_group=1,
    q_lora_rank=24,
    kv_lora_rank=16,
    qk_rope_head_dim=8,
    qk_nope_head_dim=8,
    v_head_dim=12,
    head_dim=8,
    first_k_dense_replace=2,
    index_topk=6,
    index_head_dim=12,
    index_n_heads=8,
    indexer_types=[{"F": "full", "S": "shared"}[kind] for kind in "FFSSSFSSF"],
    loop_prelude_layers=4,
    loop_layers=3,
    loop_cycles=2,
    loop_coda_layers=2,
    loop_swa_window=4,
    max_position_embeddings=4096,
    rms_norm_eps=1e-5,
    rope_parameters={"rope_type": "default", "rope_theta": 8e6, "mrope_section": [1, 2, 1]},
    pad_token_id=0,
    eos_token_id=[0],
    attn_implementation="eager",
)


class Halves(DynamicCache):
    """A cache whose keys are f16."""

    def update(self, latents, turned, *args, **kwargs):
        return super().update(latents.half().float(), turned.half().float(), *args, **kwargs)


closest = {}


def near(kind, scores, k):
    """Notes how near the best `k` of `scores` come to the next."""
    best = scores.sort(-1, descending=True).values
    if best.shape[-1] > k:
        gap = (best[..., k - 1] - best[..., k]).min().item()
        closest[kind] = min(closest.get(kind, 1.0), gap)


def draw(model):
    """Fills `model` with random weights, by a seed that keeps its picks apart."""
    generator = torch.Generator().manual_seed(SEED)
    for name, weight in model.named_parameters():
        values = torch.randn(weight.shape, generator=generator)
        if "norm" in name:
            values = 1 + 0.2 * values if name.endswith("weight") else 0.2 * values
        elif "e_score_correction_bias" in name:
            values *= 0.05
        elif "loop_damp_gates" in name:
            values *= 0.1 if name.endswith("weight") else 0.5
        elif "embed_tokens" not in name:
            values *= weight.shape[-1] ** -0.5
        weight.copy_(values)
    for name, buffer in model.named_buffers():
        if "e_score_correction_bias" in name:
            buffer.copy_(0.05 * torch.randn(buffer.shape, generator=generator))


def tensors(model):
    """The weights of `model` by the names and in the shapes of GGUF files."""
    heads, plain = config.num_attention_heads, config.qk_nope_head_dim
    text = model.model
    yield "token_embd.weight", text.embed_tokens.weight
    yield "output_norm.weight", text.norm.weight
    yield "output.weight", model.lm_head.weight
    for n, gate in enumerate(text.loop_damp_gates):
        yield f"loop_gate_{n}.weight", gate.weight[0]
        yield f"loop_gate_{n}.bias", gate.bias
    for l, layer in enumerate(text.layers):
        name = f"blk.{l}."
        attention, mlp = layer.self_attn, layer.mlp
        yield name + "attn_norm.weight", layer.input_layernorm.weight
        yield name + "ffn_norm.weight", layer.post_attention_layernorm.weight
        yield name + "attn_q_a.weight", attention.q_a_proj.weight
        yield name + "attn_q_a_norm.weight", attention.q_a_layernorm.weight
        yield name + "attn_q_b.weight", attention.q_b_proj.weight
        yield name + "attn_kv_a_mqa.weight", attention.kv_a_proj_with_mqa.weight
        yield name + "attn_kv_a_norm.weight", attention.kv_a_layernorm.weight
        keys, values = attention.kv_b_proj.weight.unflatten(0, (heads, -1)).split([plain, config.v_head_dim], 1)
        yield name + "attn_k_b.weight", keys.transpose(1, 2)
        yield name + "attn_v_b.weight", values
        yield name + "attn_output.weight", attention.o_proj.weight
        if attention.indexer is not None:
            indexer = attention.indexer
            yield name + "indexer.attn_k.weight", indexer.wk.weight
            yield name + "indexer.attn_q_b.weight", indexer.wq_b.weight
            yield name + "indexer.proj.weight", indexer.selector.weights_proj.weight
            yield name + "indexer.k_norm.weight", indexer.k_norm.weight
            yield name + "indexer.k_norm.bias", indexer.k_norm.bias
        if l < config.first_k_dense_replace:
            for part in ["gate", "up", "down"]:
                yield f"{name}ffn_{part}.weight", getattr(mlp, f"{part}_proj").weight
            continue
        yield name + "ffn_gate_inp.weight", mlp.gate.weight
        yield name + "exp_probs_b.bias", mlp.gate.e_score_correction_bias
        for part in ["gate", "up", "down"]:
            yield f"{name}ffn_{part}_shexp.weight", getattr(mlp.shared_experts, f"{part}_proj").weight
        gates, ups = mlp.experts.gate_up_proj.chunk(2, 1)
        yield name + "ffn_gate_exps.weight", gates
        yield name + "ffn_up_exps.weight", ups
        yield name + "ffn_down_exps.weight", mlp.experts.down_proj


def settings(writer):
    """Writes the settings of the model as its GGUF files name them."""
    c, name = config, lambda key: f"{ARCH}.{key}"
    counts = {
        "block_count": c.num_hidden_layers,
        "context_length": c.max_position_embeddings,
        "embedding_length": c.hidden_size,
        "feed_forward_length": c.intermediate_size,
        "attention.head_count": c.num_attention_heads,
        "attention.head_count_kv": 1,
        "expert_count": c.n_routed_experts,
        "expert_used_count": c.num_experts_per_tok,
        "expert_group_count": c.n_group,
        "expert_group_used_count": c.topk_group,
        "expert_gating_func": 2,
        "leading_dense_block_count": c.first_k_dense_replace,
        "vocab_size": c.vocab_size,
        "attention.q_lora_rank": c.q_lora_rank,
        "attention.kv_lora_rank": c.kv_lora_rank,
        "attention.key_length": c.kv_lora_rank + c.qk_rope_head_dim,
        "attention.value_length": c.kv_lora_rank,
        "attention.key_length_mla": c.qk_nope_head_dim + c.qk_rope_head_dim,
        "attention.value_length_mla": c.v_head_dim,
        "expert_feed_forward_length": c.moe_intermediate_size,
        "expert_shared_count": c.n_shared_experts,
        "rope.dimension_count": c.qk_rope_head_dim,
        "attention.indexer.head_count": c.index_n_heads,
        "attention.indexer.key_length": c.index_head_dim,
        "attention.indexer.top_k": c.index_topk,
        "loop.start": c.loop_prelude_layers,
        "loop.end": c.loop_prelude_layers + c.loop_layers,
        "loop.count": c.loop_cycles,
        "attention.sliding_window": c.loop_swa_window,
    }
    for key, value in counts.items():
        writer.add_uint32(name(key), value)
    floats = {
        "attention.layer_norm_rms_epsilon": c.rms_norm_eps,
        "expert_weights_scale": c.routed_scaling_factor,
        "rope.freq_base": c.rope_parameters["rope_theta"],
    }
    for key, value in floats.items():
        writer.add_float32(name(key), value)
    writer.add_bool(name("expert_weights_norm"), c.norm_topk_prob)
    writer.add_array(name("rope.dimension_sections"), [*c.rope_parameters["mrope_section"], 0])
    writer.add_array(name("attention.indexer.types"), [kind == "full" for kind in c.indexer_types])


def write(path, named, *more):
    writer = GGUFWriter(path, ARCH)
    for add in more:
        add(writer)
    for name, tensor in named:
        writer.add_tensor(name, tensor.detach().contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


model = reference.GlmLoopForCausalLM(config).eval()
draw(model)

select = reference.select_indexer_tokens


def selecting(scores, mask, k, **kwargs):
    for t in range(k, scores.shape[1]):
        near("row", scores[:, t, : t + 1], k)
    return select(scores, mask, k, **kwargs)


reference.select_indexer_tokens = selecting
for layer in model.model.layers[config.first_k_dense_replace :]:
    bias = layer.mlp.gate.e_score_correction_bias
    score = lambda _, args, bias=bias, gate=layer.mlp.gate: near(
        "expert", (args[0].flatten(0, -2) @ gate.weight.T).sigmoid() + bias, config.num_experts_per_tok
    )
    layer.mlp.gate.register_forward_pre_hook(score)

tokens = torch.randint(config.vocab_size, (1, TOKENS), generator=torch.Generator().manual_seed(6))
logits = model(tokens, cache=Halves(config=config), use_cache=True).logits[0]
print("nearest picks", closest)
assert len(closest) == 2 and min(closest.values()) > MARGIN, "a pick that rounding could change"

cache, alone = Halves(config=config), []
for token in tokens[0]:
    alone.append(model(token.view(1, 1), cache=cache, use_cache=True).logits[0, -1])
print("a token at a time off by", (torch.stack(alone) - logits).abs().max().item(), "of", logits.abs().max().item())

write(HERE / "tiny.gguf", tensors(model), settings)
write(HERE / "logits.gguf", [("tokens", tokens[0].int()), ("logits", logits)])
