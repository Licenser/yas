#!/usr/bin/env python3
"""Writes a small image encoder like Mistral 5's, under the names of Aether's files, and into a file beside it the rows
that transformers' Pixtral encoder and Mistral 3 projector make with it, for a test to match.

    python -I generate_mistral.py
"""

import json
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import dequantize, quantize
from transformers import Mistral3Config
from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector
from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

HERE = Path(__file__).resolve().parent
BF16 = GGMLQuantizationType.BF16
torch.set_grad_enabled(False)
torch.manual_seed(6)

# Rows and columns of patches in the picture, unlike each other so that neither passes for the other.
ROWS, COLUMNS = 4, 6
MERGE, PATCH, HEADS, DIM, OUT = 2, 4, 4, 32, 24

config = Mistral3Config(
    vision_config={
        "model_type": "pixtral",
        "hidden_size": DIM,
        "head_dim": DIM // HEADS,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": HEADS,
        "image_size": 10 * PATCH,
        "patch_size": PATCH,
        "hidden_act": "silu",
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    },
    text_config={"model_type": "mistral", "hidden_size": OUT, "rms_norm_eps": 1e-5},
    projector_hidden_act="gelu_pytorch_tanh",
    multimodal_projector_bias=False,
    spatial_merge_size=MERGE,
    vision_feature_layer=-1,
)
config.vision_config._attn_implementation = "eager"
tower = PixtralVisionModel(config.vision_config).eval()
projector = Mistral3MultiModalProjector(config).eval()

# Weights large enough for sharp attention and for both sides of a gate.
for module in (tower, projector):
    for name, weights in module.named_parameters():
        drawn = torch.randn_like(weights) * (0.05 if name.startswith("patch_conv") else 0.3)
        if "norm" in name or "ln_pre" in name:
            drawn += 1
        if drawn.dim() == 2:
            drawn = torch.from_numpy(dequantize(quantize(drawn.numpy(), BF16), BF16))
        weights.copy_(drawn)

# The patches of a token stand together, as yas takes them.
picture = torch.randint(0, 256, (ROWS * COLUMNS, 3, PATCH, PATCH))
places = [
    (row + patch // MERGE, column + patch % MERGE)
    for row in range(0, ROWS, MERGE)
    for column in range(0, COLUMNS, MERGE)
    for patch in range(MERGE * MERGE)
]
image = torch.zeros(1, 3, ROWS * PATCH, COLUMNS * PATCH)
mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]
for (row, column), patch in zip(places, picture):
    image[0, :, row * PATCH : (row + 1) * PATCH, column * PATCH : (column + 1) * PATCH] = (patch / 255 - mean) / std
size = torch.tensor([[ROWS * PATCH, COLUMNS * PATCH]])
rows = projector(tower(image, image_sizes=size).last_hidden_state.squeeze(0), size)

writer = GGUFWriter(HERE / "tiny-mistral.gguf", "clip")
writer.add_string(
    "nemochonk.vision_encoder_json",
    json.dumps(
        {
            "hidden_size": DIM,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_channels": 3,
            "patch_size": PATCH,
            "max_image_size": 10 * PATCH,
            "spatial_merge_size": MERGE,
            "rope_theta": 10000.0,
            "mm_projector_id": "patch_merge",
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        }
    ),
)
weights = {name: value.contiguous() for module in (tower, projector) for name, value in module.named_parameters()}


def neighbours(value):
    """Rows of a head whose pairs lie half a head apart, with those of a pair side by side as in Mistral's releases."""
    return value.view(HEADS, 2, DIM // HEADS // 2, DIM).transpose(1, 2).reshape(DIM, DIM)


def add(name, *parts):
    values = torch.cat(parts).numpy()
    if values.ndim == 2:
        writer.add_tensor(name, quantize(values, BF16), raw_dtype=BF16)
    else:
        writer.add_tensor(name, values)


add("v.patch_embd", weights["patch_conv.weight"])
add("v.ln_pre", weights["ln_pre.weight"])
for block in range(2):
    of = {
        name.removeprefix(f"transformer.layers.{block}.").removesuffix(".weight"): value
        for name, value in weights.items()
        if name.startswith(f"transformer.layers.{block}.")
    }
    queries, keys = (neighbours(of[f"attention.{part}_proj"]) for part in "qk")
    add(f"v.blk.{block}.attn_norm", of["attention_norm"])
    add(f"v.blk.{block}.attn_qkv", queries, keys, of["attention.v_proj"])
    add(f"v.blk.{block}.attn_out", of["attention.o_proj"])
    add(f"v.blk.{block}.ffn_norm", of["ffn_norm"])
    add(f"v.blk.{block}.ffn_gate_up", of["feed_forward.gate_proj"], of["feed_forward.up_proj"])
    add(f"v.blk.{block}.ffn_down", of["feed_forward.down_proj"])
add("v.pre_proj_norm", weights["norm.weight"])
add("v.merger", weights["patch_merger.merging_layer.weight"])
add("v.adapter_in", weights["linear_1.weight"])
add("v.adapter_out", weights["linear_2.weight"])
reference = GGUFWriter(HERE / "tiny-mistral-rows.gguf", "clip")
reference.add_tensor("reference.picture", picture.flatten().numpy().astype(np.float32))
reference.add_tensor("reference.rows", rows.contiguous().numpy())
for file in (writer, reference):
    file.write_header_to_file()
    file.write_kv_data_to_file()
    file.write_tensors_to_file()
    file.close()
