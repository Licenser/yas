#!/usr/bin/env python3
"""Writes a small image encoder and the rows that transformers' Qwen3-VL encoder makes with it, for a test to match.

    python -I generate.py
"""

from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import dequantize, quantize
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

HERE = Path(__file__).resolve().parent
BF16 = GGMLQuantizationType.BF16
torch.set_grad_enabled(False)
torch.manual_seed(5)

# Rows and columns of patches in the picture, unlike each other so that neither passes for the other.
ROWS, COLUMNS = 4, 6
# Patches a side of the square that the learned places cover.
GRID = 5

config = Qwen3VLVisionConfig(
    depth=2,
    hidden_size=32,
    num_heads=4,
    intermediate_size=48,
    patch_size=4,
    out_hidden_size=24,
    num_position_embeddings=GRID * GRID,
    deepstack_visual_indexes=[],
)
config._attn_implementation = "eager"
model = Qwen3VLVisionModel(config).eval()

# Weights large enough for sharp attention and for both sides of a GELU.
for name, weights in model.named_parameters():
    drawn = torch.randn_like(weights) * (0.05 if name.startswith("patch_embed") else 0.3)
    if "norm" in name and name.endswith("weight"):
        drawn += 1
    if drawn.dim() == 2 and name != "pos_embed.weight":
        drawn = torch.from_numpy(dequantize(quantize(drawn.numpy(), BF16), BF16))
    weights.copy_(drawn)

picture = torch.randint(0, 256, (ROWS * COLUMNS, 3, config.patch_size, config.patch_size))
values = ((picture / 255 - 0.5) / 0.5).unsqueeze(2).expand(-1, -1, config.temporal_patch_size, -1, -1)
rows = model(values.flatten(1), grid_thw=torch.tensor([[1, ROWS, COLUMNS]])).pooler_output

writer = GGUFWriter(HERE / "tiny.gguf", "clip")
writer.add_string("clip.projector_type", "qwen3vl_merger")
for name, value in {
    "projection_dim": config.out_hidden_size,
    "image_size": GRID * config.patch_size,
    "patch_size": config.patch_size,
    "embedding_length": config.hidden_size,
    "feed_forward_length": config.intermediate_size,
    "block_count": config.depth,
    "attention.head_count": config.num_heads,
    "spatial_merge_size": config.spatial_merge_size,
}.items():
    writer.add_uint32(f"clip.vision.{name}", value)
writer.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
writer.add_array("clip.vision.image_mean", [0.5] * 3)
writer.add_array("clip.vision.image_std", [0.5] * 3)

NAMES = {
    "pos_embed": "v.position_embd",
    "merger.norm": "v.post_ln",
    "merger.linear_fc1": "mm.0",
    "merger.linear_fc2": "mm.2",
}
PARTS = {
    "norm1": "ln1",
    "attn.qkv": "attn_qkv",
    "attn.proj": "attn_out",
    "norm2": "ln2",
    "mlp.linear_fc1": "ffn_up",
    "mlp.linear_fc2": "ffn_down",
}
for name, weights in model.named_parameters():
    module, kind = name.rsplit(".", 1)
    weights = weights.numpy()
    if module == "patch_embed.proj":
        if kind == "bias":
            writer.add_tensor("v.patch_embd.bias", weights)
        else:
            writer.add_tensor("v.patch_embd.weight", weights[:, :, 0].copy())
            writer.add_tensor("v.patch_embd.weight.1", weights[:, :, 1].copy())
        continue
    if module.startswith("blocks."):
        _, block, part = module.split(".", 2)
        module = f"v.blk.{block}.{PARTS[part]}"
    else:
        module = NAMES[module]
    if weights.ndim == 2 and module != "v.position_embd":
        writer.add_tensor(f"{module}.{kind}", quantize(weights, BF16), raw_dtype=BF16)
    else:
        writer.add_tensor(f"{module}.{kind}", weights)
writer.add_tensor("reference.picture", picture.flatten().numpy().astype(np.float32))
writer.add_tensor("reference.rows", rows.contiguous().numpy())
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
