#!/usr/bin/env python3
"""Writes a tiny Hy4.1 Flash with random weights and the logits that Transformers gives for it, with and without a picture
among the tokens, and a tiny drafter with the drafts it makes, for the tests to match.

    python -I generate.py

It takes a Transformers with the model `hy_v4_flash`. The keys go through f16 on their way into the cache, as yas keeps
them, and the n-gram rows lie in the table as the model rounds them after a lookup.
"""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from gguf import GGUFValueType, GGUFWriter
from transformers.cache_utils import DynamicCache
from transformers.models.hy_v4_flash import modeling_hy_v4_flash as reference
from transformers.models.hy_v4_flash.configuration_hy_v4_flash import HYV4FlashTextConfig

HERE = Path(__file__).resolve().parent
ARCH = "hy_v4_flash"
TOKENS = 40
PAD = 2
# Where the pad token stands among the tokens: it looks up no n-grams.
PADDED = 17
# The token of a picture's rows, where the picture stands, and its rows and columns, the end of each line one of them.
PICTURE = 1
PICTURED = 9
GRID = (3, 5)
# Rows with which no two groups score nothing at once.
ROWS_SEED = 34
SEED = 1
# How near a pick may come to the one it wins against, where the rounding of floats decides.
MARGIN = 1e-4
torch.set_grad_enabled(False)

config = HYV4FlashTextConfig(
    vocab_size=64,
    hidden_size=48,
    intermediate_size=40,
    moe_intermediate_size=28,
    moe_hidden_size=20,
    num_hidden_layers=7,
    num_attention_heads=2,
    swa_num_attention_heads=4,
    layer_types=[{"I": "indexed_attention", "S": "sliding_attention"}[kind] for kind in "IISSSIS"],
    n_routed_experts=8,
    num_experts_per_tok=3,
    routed_scaling_factor=2.5,
    swiglu_limit=0.5,
    q_lora_rank=24,
    kv_lora_rank=16,
    qk_nope_head_dim=8,
    qk_rope_head_dim=8,
    v_head_dim=12,
    index_topk=12,
    index_head_dim=12,
    index_n_heads=4,
    index_kpool=4,
    sliding_window=6,
    max_position_embeddings=4096,
    rms_norm_eps=1e-5,
    rope_parameters={
        "indexed_attention": {"rope_type": "default", "rope_theta": 1e7, "mrope_section": [2, 1, 1]},
        "sliding_attention": {"rope_type": "default", "rope_theta": 1e4, "mrope_section": [2, 1, 1]},
    },
    ple_layer_ids=[2, 4],
    ngram_size=3,
    heads_per_ngram=2,
    ple_embed_dim_per_ngram=8,
    ple_layer_head_vocab_sizes={"2": [[11, 13], [17, 19]], "4": [[23, 29], [31, 37]]},
    ple_lookup_table_size=60,
    ple_pad_id=PAD,
    pad_token_id=PAD,
    bos_token_id=0,
    eos_token_id=1,
    attn_implementation="eager",
)


class Halves(DynamicCache):
    """A cache whose keys are f16."""

    def update(self, latents, turned, *args, **kwargs):
        return super().update(latents.half().float(), turned.half().float(), *args, **kwargs)


class Model(torch.nn.Module):
    """The model of text, and the head that gives its logits."""

    def __init__(self):
        super().__init__()
        self.model = reference.HYV4FlashTextModel(config)
        self.lm_head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, tokens, cache, **kwargs):
        return self.lm_head(self.model(tokens, cache=cache, use_cache=True, **kwargs).last_hidden_state)[0]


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
    normal = lambda like: torch.randn(like.shape, generator=generator)
    for name, weight in model.named_parameters():
        values = normal(weight)
        if "norm" in name:
            values = 1 + 0.2 * values
        elif name.endswith((".base", ".hc_base", ".sinks", ".unified_pre_gamma", ".position_bias")):
            values *= 0.5
        elif name.endswith((".scale", ".hc_scale")):
            values = 1 + 0.2 * values
        elif "unified_per_hc_scales" in name or name.endswith("proj.bias") or ".key_projs." in name and weight.ndim == 1:
            values *= 0.2
        elif "multi_head_embedding" in name:
            values = reference._fp8_round_trip(values)
        elif "embed_tokens" not in name:
            values *= weight.shape[-1] ** -0.5
        weight.copy_(values)
    for name, buffer in model.named_buffers():
        if "e_score_correction_bias" in name:
            buffer.copy_(0.05 * normal(buffer))
        elif name.endswith("lookup_table"):
            buffer.copy_(torch.randperm(len(buffer), generator=torch.Generator().manual_seed(SEED)))


def tensors(model):
    """The weights of `model` by the names and in the shapes of GGUF files."""
    text = model.model
    yield "token_embd.weight", text.embed_tokens.weight
    yield "output_norm.weight", text.norm.weight
    yield "output.weight", model.lm_head.weight
    for part in ["fn", "base", "scale"]:
        yield f"output_hc_{part}.weight", getattr(text.hc_head, f"hc_{part}")
    yield "per_layer_token_embd.weight", torch.cat([e.multi_head_embedding.embedding.weight for e in engrams(model)])
    for l, layer in enumerate(text.layers):
        name = f"blk.{l}."
        attention, mlp = layer.self_attn, layer.mlp
        yield name + "attn_norm.weight", layer.input_layernorm.weight
        yield name + "post_attention_norm.weight", layer.post_self_attn_layernorm.weight
        yield name + "ffn_norm.weight", layer.post_attention_layernorm.weight
        for sublayer in ["attn", "ffn"]:
            for part in ["fn", "base", "scale"]:
                yield f"{name}hc_{sublayer}_{part}.weight", getattr(getattr(layer, f"{sublayer}_hc"), part)
        yield name + "attn_q_a.weight", attention.q_a_proj.weight
        yield name + "attn_q_a_norm.weight", attention.q_a_layernorm.weight
        yield name + "attn_q_b.weight", attention.q_b_proj.weight
        yield name + "attn_kv_a_mqa.weight", attention.kv_a_proj_with_mqa.weight
        yield name + "attn_kv_a_norm.weight", attention.kv_a_layernorm.weight
        widths = [config.qk_nope_head_dim, config.v_head_dim]
        keys, values = attention.kv_b_proj.weight.unflatten(0, (attention.num_heads, -1)).split(widths, 1)
        yield name + "attn_k_b.weight", keys.transpose(1, 2)
        yield name + "attn_v_b.weight", values
        yield name + "attn_gate.weight", attention.gate_proj.weight
        yield name + "attn_sinks.weight", attention.sinks
        yield name + "attn_output.weight", attention.o_proj.weight
        if attention.indexer is not None:
            indexer, compressor = attention.indexer, attention.indexer.key_compressor
            yield name + "indexer.attn_k.weight", indexer.wk.weight
            yield name + "indexer.attn_q_b.weight", indexer.wq_b.weight
            yield name + "indexer.proj.weight", indexer.selector.weights_proj.weight
            yield name + "indexer.k_norm.weight", indexer.k_norm.weight
            yield name + "indexer_compressor_value.weight", compressor.value_proj.weight
            yield name + "indexer_compressor_gate.weight", compressor.gate_proj.weight
            yield name + "indexer_compressor_ape.weight", compressor.position_bias
            yield name + "indexer_compressor_norm.weight", compressor.norm.weight
        if (engram := layer.engram_layer) is not None:
            projections = [*engram.key_projs, engram.value_proj]
            norms = zip(engram.norm_key, engram.norm_query)
            scales = engram.unified_per_hc_scales.parameters()
            yield name + "engram_kv.weight", torch.cat([p.weight for p in projections])
            yield name + "engram_kv_b.weight", torch.stack([p.bias for p in projections])
            yield name + "engram_gate.weight", torch.stack([key.weight * query.weight for key, query in norms])
            yield name + "engram_lookup_norm.weight", torch.stack([n.weight for n in engram.lookup_per_head_norms])
            yield name + "engram_pre_gamma.weight", engram.unified_pre_gamma
            yield name + "engram_hc_scale.weight", torch.stack(list(scales))
        if config.mlp_layer_types[l] == "dense":
            yield name + "post_ffw_norm.weight", layer.post_mlp_layernorm.weight
            for part in ["gate", "up", "down"]:
                yield f"{name}ffn_{part}.weight", getattr(mlp, f"{part}_proj").weight
            continue
        yield name + "post_ffw_norm.weight", mlp.post_experts_norm.weight
        yield name + "ffn_gate_inp.weight", mlp.gate.weight
        yield name + "exp_probs_b.bias", mlp.gate.e_score_correction_bias
        yield name + "ffn_routed_down.weight", mlp.pre_expert_proj.weight
        yield name + "ffn_routed_up.weight", mlp.post_expert_proj.weight
        for part in ["gate", "up", "down"]:
            yield f"{name}ffn_{part}_shexp.weight", getattr(mlp.shared_experts, f"{part}_proj").weight
        gates, ups = mlp.experts.gate_up_proj.chunk(2, 1)
        yield name + "ffn_gate_exps.weight", gates
        yield name + "ffn_up_exps.weight", ups
        yield name + "ffn_down_exps.weight", mlp.experts.down_proj


def engrams(model):
    """The n-gram layers of `model`."""
    return [layer.engram_layer for layer in model.model.layers if layer.engram_layer is not None]


def hashes(model):
    """The settings of the n-gram layers' hash tables, whose rows follow one another in one table."""
    moduli = [size for engram in engrams(model) for size in engram.config_head_vocab_sizes]
    token_map = engrams(model)[0].lookup_table.tolist()
    yield "ple.layers", [layer - 1 for layer in config.ple_layer_ids]
    yield "ple.layer_multipliers", [m for engram in engrams(model) for m in engram.hash_multipliers.tolist()]
    yield "ple.head_offsets", [sum(moduli[:head]) for head in range(len(moduli))]
    yield "ple.head_vocab_sizes", moduli
    yield "engram.token_map", token_map + [token_map[PAD]] * (config.vocab_size - len(token_map))


def settings(writer):
    """Writes the settings of the model as its GGUF files name them."""
    c, name = config, lambda key: f"{ARCH}.{key}"
    counts = {
        "block_count": c.num_hidden_layers,
        "context_length": c.max_position_embeddings,
        "embedding_length": c.hidden_size,
        "feed_forward_length": c.intermediate_size,
        "attention.head_count_kv": 1,
        "expert_count": c.n_routed_experts,
        "expert_used_count": c.num_experts_per_tok,
        "expert_gating_func": 2,
        "expert_feed_forward_length": c.moe_intermediate_size,
        "expert_latent_length": c.moe_hidden_size,
        "expert_shared_count": c.n_shared_experts,
        "leading_dense_block_count": c.mlp_layer_types.count("dense"),
        "vocab_size": c.vocab_size,
        "attention.q_lora_rank": c.q_lora_rank,
        "attention.kv_lora_rank": c.kv_lora_rank,
        "attention.key_length": c.kv_lora_rank + c.qk_rope_head_dim,
        "attention.value_length": c.kv_lora_rank,
        "attention.key_length_mla": c.qk_nope_head_dim + c.qk_rope_head_dim,
        "attention.value_length_mla": c.v_head_dim,
        "attention.sliding_window": c.sliding_window,
        "attention.indexer.head_count": c.index_n_heads,
        "attention.indexer.key_length": c.index_head_dim,
        "attention.indexer.top_k": c.index_topk,
        "attention.indexer.kpool": c.index_kpool,
        "rope.dimension_count": c.qk_rope_head_dim,
        "hyper_connection.count": c.hc_mult,
        "ple.ngram_size": c.ngram_size,
        "ple.heads_per_ngram": c.heads_per_ngram,
        "embedding_length_per_layer_input": c.ple_embed_dim_per_ngram // c.heads_per_ngram,
        "engram.pad_token_id": c.ple_pad_id,
    }
    for key, value in counts.items():
        writer.add_uint32(name(key), value)
    ropes = c.rope_parameters
    floats = {
        "attention.layer_norm_rms_epsilon": c.rms_norm_eps,
        "expert_weights_scale": c.routed_scaling_factor,
        "hyper_connection.epsilon": c.hc_eps,
        "hyper_connection.magnitude": c.hc_magnitude,
        "rope.freq_base": ropes["indexed_attention"]["rope_theta"],
        "rope.freq_base_swa": ropes["sliding_attention"]["rope_theta"],
    }
    for key, value in floats.items():
        writer.add_float32(name(key), value)
    writer.add_bool(name("expert_weights_norm"), c.norm_topk_prob)
    writer.add_bool(name("attention.indexer.kpool_select_tail"), True)
    indexed = [kind == "indexed_attention" for kind in c.layer_types]
    writer.add_array(name("attention.indexer.types"), indexed)
    writer.add_array(name("attention.sliding_window_pattern"), [not picks for picks in indexed])
    writer.add_array(name("attention.head_count"), [layer.self_attn.num_heads for layer in model.model.layers])
    writer.add_array(name("swiglu_clamp_exp"), [c.swiglu_limit] * c.num_hidden_layers)
    writer.add_array(name("rope.dimension_sections"), [*ropes["indexed_attention"]["mrope_section"], 0])
    for key, values in hashes(model):
        writer.add_key_value(name(key), values, GGUFValueType.ARRAY, sub_type=GGUFValueType.INT64)


def write(path, named, *more, arch=ARCH):
    writer = GGUFWriter(path, arch)
    for add in more:
        add(writer)
    for name, tensor in named:
        writer.add_tensor(name, tensor.detach().contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


model = Model().eval()
draw(model)
for engram in engrams(model):
    engram.hash_multipliers.copy_(engram.draw_hash_multipliers(len(engram.lookup_table)))

select = reference.select_compression_indices


def selecting(scores, mask, budget, group_size, **kwargs):
    seen = mask.view(-1)[-scores.shape[1] :].tolist()
    for t, count in enumerate(seen):
        near("group", scores[:, t, : (count - 1) // group_size], budget // group_size - 1)
    return select(scores, mask, budget, group_size=group_size, **kwargs)


reference.select_compression_indices = selecting
for layer in model.model.layers:
    if (gate := getattr(layer.mlp, "gate", None)) is not None:
        score = lambda gate, args: near(
            "expert",
            (args[0].flatten(0, -2) @ gate.weight.T).sigmoid() + gate.e_score_correction_bias,
            config.num_experts_per_tok,
        )
        gate.register_forward_pre_hook(score)

tokens = torch.randint(PAD + 1, config.vocab_size, (1, TOKENS), generator=torch.Generator().manual_seed(6))
tokens[0, PADDED] = PAD
logits = model(tokens, Halves(config=config))
print("nearest picks", closest)
assert len(closest) == 2 and min(closest.values()) > MARGIN, "a pick that rounding could change"

cache, alone = Halves(config=config), []
for t, token in enumerate(tokens[0]):
    # The two tokens before each one, which its n-grams end with.
    before = torch.cat([torch.full((2,), PAD), tokens[0, :t]])[-2:].flip(0)
    ngram = torch.cat([token.view(1), before]).view(1, 1, 3)
    mask = (token != PAD).view(1, 1)
    alone.append(model(token.view(1, 1), cache, ple_input_ids=ngram, ple_mask=mask)[-1])
print("a token at a time off by", (torch.stack(alone) - logits).abs().max().item(), "of", logits.abs().max().item())

write(HERE / "tiny.gguf", tensors(model), settings)
write(HERE / "logits.gguf", [("tokens", tokens[0].int()), ("logits", logits)])

# The same tokens with a picture among them, whose rows are random.
shown = tokens.clone()
among = slice(PICTURED, PICTURED + GRID[0] * GRID[1])
shown[0, among] = PICTURE
rows = torch.randn(GRID[0] * GRID[1], config.hidden_size, generator=torch.Generator().manual_seed(ROWS_SEED))
embeds = model.model.embed_tokens(shown)
embeds[0, among] = rows
whole = reference.HYV4FlashModel
asked = SimpleNamespace(
    config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)),
    get_vision_position_ids=partial(whole.get_vision_position_ids, None),
)
grid = torch.tensor([[1, 2 * GRID[0], 2 * (GRID[1] - 1)]])
places, _ = whole.get_rope_index(asked, shown, (shown == PICTURE).int(), image_grid_thw=grid)
closest.clear()
logits = model(
    None,
    Halves(config=config),
    inputs_embeds=embeds,
    position_ids=places,
    ple_input_ids=model.model.build_ngram_tokens(shown, places),
    ple_mask=(shown != PICTURE) & (shown != PAD),
)
print("nearest picks with a picture", closest)
assert len(closest) == 2 and min(closest.values()) > MARGIN, "a pick that rounding could change"
write(HERE / "pictured.gguf", [("tokens", shown[0].int()), ("rows", rows), ("logits", logits)])


# The drafter: SGLang's `hunyuan_v4_dfly.py` (Apache-2.0) in plain matrices, its attention over the keys that the model
# keeps and picks.
DRAFTS = 5
STAGES, HEADS = [1, 5], 4
HIDDEN, RANK, CORRECTED = 44, 6, 36
NOISE = 3
# What the confidence head adds.
CONFIDENT = 0.5
# How many tokens the model has read before each block: few enough to attend over all, and then up to each place in a group.
READ = [9, 21, 22, 27, 28]


def drafter():
    """Random weights for a drafter of the model, by the names and in the shapes of its GGUF files."""
    generator = torch.Generator().manual_seed(SEED + 1)
    dim, latent, turned = config.hidden_size, config.kv_lora_rank, config.qk_rope_head_dim
    normal = lambda *shape: torch.randn(shape, generator=generator)
    matrix = lambda out, into: normal(out, into) * into**-0.5
    norm = lambda width: 1 + 0.2 * normal(width)
    given = {}
    for s in range(len(STAGES)):
        name = f"blk.{s}."
        query, value = config.qk_nope_head_dim + turned, config.v_head_dim
        for part, tensor in {
            "attn_norm": norm(dim),
            "attn_q_a": matrix(config.q_lora_rank, dim),
            "attn_q_a_norm": norm(config.q_lora_rank),
            "attn_q_b": matrix(HEADS * query, config.q_lora_rank),
            "attn_kv_a_mqa": matrix(latent + turned, dim),
            "attn_kv_a_norm": norm(latent),
            "attn_k_b": normal(HEADS, latent, config.qk_nope_head_dim) * latent**-0.5,
            "attn_v_b": normal(HEADS, value, latent) * latent**-0.5,
            "attn_sinks": 0.5 * normal(HEADS),
            "attn_gate": matrix(HEADS * value, dim),
            "attn_output": matrix(dim, HEADS * value),
            "post_attention_norm": norm(dim),
            "ffn_norm": norm(dim),
            "ffn_gate": matrix(HIDDEN, dim),
            "ffn_up": matrix(HIDDEN, dim),
            "ffn_down": matrix(dim, HIDDEN),
        }.items():
            given[name + part] = tensor
    given["output_norm"] = norm(dim)
    for part in ["enorm", "hnorm"]:
        given[f"dfly_fusion_{part}"] = norm(dim)
        given[f"dfly_logit_correction_{part}"] = norm(dim)
    given["dfly_fusion_eh"] = matrix(dim, 2 * dim)
    for part in ["gate", "gate1", "gate2"]:
        given[f"dfly_fusion_{part}"] = 0.5 * normal(dim)
    correction = {
        "gate": matrix(CORRECTED, 2 * dim),
        "up": matrix(CORRECTED, 2 * dim),
        "down": 3 * matrix(RANK, CORRECTED),
        "out": 3 * matrix(config.vocab_size, RANK),
        "slot_scale": norm(DRAFTS + 1),
    }
    given |= {f"dfly_logit_correction_{part}": tensor for part, tensor in correction.items()}
    given["dfly_confidence"] = 2 * matrix(1, dim + RANK)[0]
    return given


def rms(x, weight):
    return x * (x.pow(2).mean(-1, keepdim=True) + config.rms_norm_eps).rsqrt() * weight


def swiglu(x, gate, up, down):
    return (torch.nn.functional.silu(x @ gate.T) * (x @ up.T)) @ down.T


def turn(x, at):
    """The neighbours in each row of `x` turned by the position in `at` of its token."""
    width = x.shape[-1]
    angles = at[:, None] * 1e7 ** -(torch.arange(0, width, 2) / width)
    a, b = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([a * cos - b * sin, b * cos + a * sin], -1).flatten(-2)


def attended(w, x, start, held, picks):
    """What the tokens `x` from position `start` on attend to: the rows `picks` of the keys `held`, and their own."""
    latent, plain = config.kv_lora_rank, config.qk_nope_head_dim
    at = torch.arange(start, start + len(x)).float()
    own = x @ w["attn_kv_a_mqa"].T
    own = torch.cat([rms(own[:, :latent], w["attn_kv_a_norm"]), turn(own[:, latent:], at)], -1).half().float()
    queries = (rms(x @ w["attn_q_a"].T, w["attn_q_a_norm"]) @ w["attn_q_b"].T).unflatten(-1, (HEADS, -1)).transpose(0, 1)
    turned = turn(queries[..., plain:], at)
    out = []
    for t in range(len(x)):
        rows = torch.cat([held[picks], own[: t + 1]])
        keys = rows[:, :latent] @ w["attn_k_b"]
        values = rows[:, :latent] @ w["attn_v_b"].transpose(1, 2)
        scores = (keys @ queries[:, t, :plain, None])[..., 0] + turned[:, t] @ rows[:, latent:].T
        scores = torch.cat([scores * queries.shape[-1] ** -0.5, w["attn_sinks"][:, None]], -1)
        weights = scores.softmax(-1)[:, :-1]
        out.append((weights[:, None] @ values).flatten())
    return (torch.stack(out) * (x @ w["attn_gate"].T).sigmoid()) @ w["attn_output"].T


def drafted(w, read):
    """The drafts after the token that the model picks after `read` of the tokens, and the chance that each and those
    before it hit: by the confidence head, as vLLM (Apache-2.0) reads it, and by the drafts' shares of the softmax."""
    picked, hooks = {}, []
    for l in STAGES:
        keep = lambda _, args, out, l=l: picked.__setitem__(l, out[0, -1])
        hooks.append(model.model.layers[l].self_attn.indexer.register_forward_hook(keep))
    cache = Halves(config=config)
    hidden = model.model(tokens[:, :read], cache=cache, use_cache=True).last_hidden_state[0, -1]
    for hook in hooks:
        hook.remove()
    embed, head = model.model.embed_tokens.weight, model.lm_head.weight
    anchor = (head @ hidden).argmax()
    x = embed[torch.tensor([anchor] + [NOISE] * (DRAFTS - 1))]
    part = lambda kind: {name[len(kind) :]: tensor for name, tensor in w.items() if name.startswith(kind)}
    f, c = part("dfly_fusion_"), part("dfly_logit_correction_")
    fused = f["eh"] @ torch.cat([rms(x[0], f["enorm"]), rms(hidden, f["hnorm"])])
    for t, gate in enumerate(["gate", "gate1", "gate2"]):
        x[t] += f[gate] * fused
    for s, l in enumerate(STAGES):
        stage, layer = part(f"blk.{s}."), cache.layers[l]
        held = torch.cat([layer.keys, layer.values], -1)[0, 0]
        picks = picked[l][picked[l] >= 0]
        x = x + rms(attended(stage, rms(x, stage["attn_norm"]), read, held, picks), stage["post_attention_norm"])
        x = x + swiglu(rms(x, stage["ffn_norm"]), stage["ffn_gate"], stage["ffn_up"], stage["ffn_down"])
    x = rms(x, w["output_norm"])
    before, drafts, chances, each = anchor, [], [], []
    for t, row in enumerate(x):
        low = swiglu(torch.cat([rms(row, c["hnorm"]), rms(embed[before], c["enorm"])]), c["gate"], c["up"], c["down"])
        low = c["slot_scale"][t] * low
        shares = (head @ row + c["out"] @ low).softmax(-1)
        before = shares.argmax()
        drafts.append(before)
        each.append(shares[before])
        chances.append((w["dfly_confidence"] @ torch.cat([row, low]) + CONFIDENT).sigmoid())
    return torch.stack([anchor, *drafts]).int(), torch.stack(chances).cumprod(0), torch.stack(each).cumprod(0)


def draft_settings(writer):
    """Writes the settings of the drafter as its GGUF files name them."""
    name, c = lambda key: f"hy_v4_next_dfly.{key}", config
    counts = {
        "block_count": len(STAGES),
        "embedding_length": c.hidden_size,
        "feed_forward_length": HIDDEN,
        "attention.head_count": HEADS,
        "attention.head_count_kv": 1,
        "attention.q_lora_rank": c.q_lora_rank,
        "attention.kv_lora_rank": c.kv_lora_rank,
        "attention.key_length": c.kv_lora_rank + c.qk_rope_head_dim,
        "attention.value_length": c.kv_lora_rank,
        "attention.key_length_mla": c.qk_nope_head_dim + c.qk_rope_head_dim,
        "attention.value_length_mla": c.v_head_dim,
        "rope.dimension_count": c.qk_rope_head_dim,
        "target_index_top_k": c.index_topk,
        "max_draft_tokens": DRAFTS,
        "logit_correction_rank": RANK,
        "logit_correction_length": CORRECTED,
        "logit_correction_num_slots": DRAFTS + 1,
    }
    for key, value in counts.items():
        writer.add_uint32(name(key), value)
    writer.add_float32(name("attention.layer_norm_rms_epsilon"), c.rms_norm_eps)
    writer.add_float32(name("rope.freq_base"), 1e7)
    writer.add_string(name("mtp_fusion"), "fuse012")
    for flag in ["attention.causal", "sample_from_anchor", "has_logit_correction", "has_confidence_head", "confidence_head_with_lc"]:
        writer.add_bool(name(flag), True)
    writer.add_bool(name("has_hidden_correction"), False)
    for key in ["target_kv_layers", "target_index_layers"]:
        writer.add_array(name(key), STAGES)
    writer.add_uint32("tokenizer.ggml.mask_token_id", NOISE)


weights = drafter()
blocks = [drafted(weights, read) for read in READ]
print("chances of the drafts", [round(chance.item(), 3) for _, chances, _ in blocks for chance in chances[:2]])
named = [(f"{name}.weight", tensor) for name, tensor in weights.items()] + [("dfly_confidence.bias", torch.tensor([CONFIDENT]))]
write(HERE / "dfly.gguf", named, draft_settings, arch="hy_v4_next_dfly")
drafts, chances, shares = (torch.stack(each) for each in zip(*blocks))
write(HERE / "drafts.gguf", [("read", torch.tensor(READ).int()), ("drafts", drafts), ("chances", chances), ("shares", shares)])
