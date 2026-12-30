#!/usr/bin/env python3
"""Writes a small image encoder like Hy4.1 Flash's, under the names of its GGUF, and beside its tensors a picture and the
rows that transformers' encoder makes of it, for a test to match.

    python -I generate_hy.py
"""

from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import dequantize, quantize
from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLVisionConfig
from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLVisionModel

HERE = Path(__file__).resolve().parent
BF16 = GGMLQuantizationType.BF16
torch.set_grad_enabled(False)
torch.manual_seed(8)

# Rows and columns of patches in the picture, unlike each other and the learned square's.
ROWS, COLUMNS, SQUARE = 4, 6, 5
MERGE, PATCH, HEADS, DIM, HIDDEN, BLOCKS, OUT, EPS = 2, 4, 4, 32, 48, 2, 24, 1e-5

config = HYV4VLVisionConfig(
    hidden_size=DIM,
    intermediate_size=HIDDEN,
    num_hidden_layers=BLOCKS,
    num_attention_heads=HEADS,
    num_key_value_heads=HEADS,
    out_hidden_size=OUT,
    max_image_size=SQUARE * PATCH,
    patch_size=PATCH,
    spatial_merge_size=MERGE,
    rms_norm_eps=EPS,
    layer_norm_eps=EPS,
)
config._attn_implementation = "eager"
encoder = HYV4VLVisionModel(config).eval()

# Weights large enough for sharp attention, and those that the file has in BF16 of values it holds.
for name, weights in encoder.named_parameters():
    drawn = torch.randn_like(weights) * (0.05 if "patch_embedding" in name else 0.3)
    if "norm" in name or "before_rms" in name:
        drawn += 1
    if drawn.dim() > 1 and "position" not in name:
        drawn = torch.from_numpy(dequantize(quantize(drawn.numpy(), BF16), BF16))
    weights.copy_(drawn)

# The encoder takes patches line by line, yas those of a token together.
picture = torch.randint(0, 256, (ROWS * COLUMNS, 3, PATCH, PATCH))
places = [
    (row + patch // MERGE) * COLUMNS + column + patch % MERGE
    for row in range(0, ROWS, MERGE)
    for column in range(0, COLUMNS, MERGE)
    for patch in range(MERGE * MERGE)
]
grid = torch.tensor([[1, ROWS, COLUMNS]])
rows = encoder(((picture / 255 - 0.5) / 0.5).flatten(1), grid).pooler_output.reshape(-1, OUT)
assert rows.shape[0] == ROWS // MERGE * (COLUMNS // MERGE + 1)

writer = GGUFWriter(HERE / "tiny-hy.gguf", "clip")
writer.add_bool("clip.has_vision_encoder", True)
writer.add_string("clip.projector_type", "hy_v4_flash")
writer.add_bool("clip.use_gelu", True)
for name, value in {
    "projection_dim": OUT,
    "image_size": SQUARE * PATCH,
    "patch_size": PATCH,
    "embedding_length": DIM,
    "feed_forward_length": HIDDEN,
    "block_count": BLOCKS,
    "attention.head_count": HEADS,
    "spatial_merge_size": MERGE,
}.items():
    writer.add_uint32(f"clip.vision.{name}", value)
writer.add_float32("clip.vision.attention.layer_norm_epsilon", EPS)
for name in ("mean", "std"):
    writer.add_array(f"clip.vision.image_{name}", [0.5, 0.5, 0.5])

weights = {name: value.contiguous().numpy() for name, value in encoder.named_parameters()}


def add(name, of):
    for part in ("weight", "bias"):
        values = weights.pop(f"{of}.{part}", None)
        if values is None:
            continue
        if values.ndim > 1:
            writer.add_tensor(f"{name}.{part}", quantize(values, BF16), raw_dtype=BF16)
        else:
            writer.add_tensor(f"{name}.{part}", values)


add("v.patch_embd", "embeddings.patch_embedding")
# The first learned place is that of a token which stands for no patch.
writer.add_tensor("v.position_embd.weight", weights.pop("embeddings.position_embedding.weight")[1:].copy())
for block in range(BLOCKS):
    for name, of in {
        "ln1": "layer_norm1",
        "attn_q": "self_attn.q_proj",
        "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj",
        "attn_out": "self_attn.o_proj",
        "ln2": "layer_norm2",
        "ffn_up": "mlp.fc1",
        "ffn_down": "mlp.fc2",
    }.items():
        add(f"v.blk.{block}.{name}", f"layers.{block}.{of}")
add("mm.pre_norm", "patch_merger.before_rms")
add("mm.0", "patch_merger.proj_conv")
add("mm.2", "patch_merger.proj_out")
writer.add_tensor("v.image_newline", weights.pop("patch_merger.image_newline"))
assert not weights, f"left out: {list(weights)}"
writer.add_tensor("reference.picture", picture[places].flatten().numpy().astype(np.float32))
writer.add_tensor("reference.rows", rows.contiguous().numpy())
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
