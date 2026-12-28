#!/usr/bin/env python3
"""Writes a small image encoder like DeepSeek V4.1's, under the names of llama.cpp's files, and beside its tensors a
picture and the rows that its tokens enter the model as, made by DeepSeek's own code, for a test to match.

    python -I generate_deepseek.py <the folder `inference` of deepseek-ai/DeepSeek-V4.1-Flash-1214>
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import dequantize, quantize

sys.path.insert(0, sys.argv[1])
from image_processor import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, image_token_types, llm_grid
from vision import Aligner, ViT

HERE = Path(__file__).resolve().parent
BF16 = GGMLQuantizationType.BF16
torch.set_grad_enabled(False)
torch.manual_seed(7)

# Rows and columns of patches in the picture, neither of which are whole tokens.
ROWS, COLUMNS = 4, 5
MERGE, PATCH, HEADS, DIM, HIDDEN, BLOCKS, OUT = 3, 4, 4, 32, 48, 2, 24

args = SimpleNamespace(
    vision_patch_size=PATCH,
    vision_dim=DIM,
    vision_n_heads=HEADS,
    vision_inter_dim=HIDDEN,
    vision_n_layers=BLOCKS,
    vision_rope_theta=10000.0,
    vision_downsample_ratio=MERGE,
    dim=OUT,
)
encoder, aligner = ViT(args).eval(), Aligner(args).eval()

# Weights large enough for sharp attention and for both sides of a gate.
for module in (encoder, aligner):
    for name, weights in module.named_parameters():
        drawn = torch.randn_like(weights) * (0.05 if name.startswith("patch_embed") else 0.3)
        if "norm" in name:
            drawn += 1
        if drawn.dim() == 2 and not name.startswith("patch_embed"):
            drawn = torch.from_numpy(dequantize(quantize(drawn.numpy(), BF16), BF16))
        weights.copy_(drawn)

# The patches of a token stand together, as yas takes them.
picture = torch.randint(0, 256, (ROWS * COLUMNS, 3, PATCH, PATCH))
places = [
    (row, column)
    for above in range(0, ROWS, MERGE)
    for left in range(0, COLUMNS, MERGE)
    for row in range(above, min(above + MERGE, ROWS))
    for column in range(left, min(left + MERGE, COLUMNS))
]
patches = torch.zeros(ROWS * COLUMNS, 3, PATCH, PATCH)
for (row, column), patch in zip(places, picture):
    patches[row * COLUMNS + column] = ((patch / 255 - 0.5) / 0.5).to(torch.bfloat16).float()
seen = aligner(encoder(patches, ROWS, COLUMNS), ROWS, COLUMNS)

# As `merge_image_embeddings` of its `model.py` has the learned rows stand around those of the picture.
marks = {
    IMAGE_START: ("v.token_embd.img_start", torch.randn(OUT)),
    IMAGE_NEW_LINE: ("v.image_newline", torch.randn(OUT)),
    IMAGE_END: ("v.token_embd.img_end", torch.randn(OUT)),
}
types = image_token_types(*llm_grid(ROWS * PATCH, COLUMNS * PATCH, PATCH, MERGE))
rows = torch.zeros(types.numel(), OUT)
rows[types == IMAGE] = seen
for kind, (_, mark) in marks.items():
    rows[types == kind] = mark

writer = GGUFWriter(HERE / "tiny-deepseek.gguf", "clip")
writer.add_bool("clip.has_vision_encoder", True)
writer.add_string("clip.projector_type", "deepseek41v")
writer.add_bool("clip.use_silu", True)
for name, value in {
    "projection_dim": OUT,
    "image_size": 6 * PATCH,
    "patch_size": PATCH,
    "embedding_length": DIM,
    "feed_forward_length": HIDDEN,
    "block_count": BLOCKS,
    "attention.head_count": HEADS,
    "projector.scale_factor": MERGE,
    "image_min_pixels": 256,
}.items():
    writer.add_uint32(f"clip.vision.{name}", value)
writer.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
for name in ("image_mean", "image_std"):
    writer.add_array(f"clip.vision.{name}", [0.5, 0.5, 0.5])


def add(name, values):
    values = values.contiguous().numpy()
    if values.ndim == 2:
        writer.add_tensor(name, quantize(values, BF16), raw_dtype=BF16)
    else:
        writer.add_tensor(name, values)


weights = dict(encoder.named_parameters())
add("v.patch_embd.weight", weights["patch_embed.proj.weight"].reshape(DIM, 3, PATCH, PATCH))
add("v.patch_embd.bias", weights["patch_embed.proj.bias"])
for block in range(BLOCKS):
    of = {
        name.removeprefix(f"blocks.{block}."): value
        for name, value in weights.items()
        if name.startswith(f"blocks.{block}.")
    }
    gate, up = of["mlp.w1.weight"].chunk(2)
    add(f"v.blk.{block}.ln1.weight", of["norm1.weight"])
    add(f"v.blk.{block}.ln2.weight", of["norm2.weight"])
    for part in ("weight", "bias"):
        add(f"v.blk.{block}.attn_qkv.{part}", of[f"attn.wqkv.{part}"])
        add(f"v.blk.{block}.attn_out.{part}", of[f"attn.wo.{part}"])
    add(f"v.blk.{block}.ffn_gate.weight", gate)
    add(f"v.blk.{block}.ffn_up.weight", up)
    add(f"v.blk.{block}.ffn_down.weight", of["mlp.w2.weight"])
add("v.post_ln.weight", weights["norm.weight"])
for name, value in aligner.named_parameters():
    add(name.replace("w1", "mm.1").replace("w2", "mm.2"), value)
for name, mark in marks.values():
    add(name, mark)
writer.add_tensor("reference.picture", picture.flatten().numpy().astype(np.float32))
writer.add_tensor("reference.rows", rows.contiguous().numpy())
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
