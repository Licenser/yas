"""Writes dequantization test vectors: random ggml blocks, and the f32 values gguf-py decodes them to.

Run with gguf-py installed: python generate.py <this directory>
"""

import sys
from pathlib import Path

import numpy as np
from gguf import GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize

BLOCKS = 4
rng = np.random.default_rng(20261209)
# MXFP4 exponents: subnormal scales, a scale of 1/2, and the largest whose levels stay finite.
MXFP4_EXPONENTS = iter((0, 1, 127, 252))


def put_f16(block, at, lo=-2.0, hi=2.0):
    block[at : at + 2] = np.array([np.float16(rng.uniform(lo, hi))]).view(np.uint8)


def finite_scales(kind, block):
    # Scale fields get finite values, so every decoded value is finite.
    if kind in (T.Q8_0, T.IQ2_XXS, T.IQ2_XS, T.IQ3_XXS, T.IQ3_S, T.IQ2_S, T.IQ4_NL, T.IQ4_XS, T.Q4_0, T.Q5_0, T.Q2_0):
        put_f16(block, 0)
    elif kind in (T.Q4_K, T.Q5_K, T.Q4_1, T.Q5_1):
        put_f16(block, 0)
        put_f16(block, 2)
    elif kind == T.Q2_K:
        put_f16(block, 80)
        put_f16(block, 82)
    elif kind == T.Q3_K:
        put_f16(block, 108)
    elif kind == T.Q6_K:
        put_f16(block, 208)
    elif kind == T.IQ1_M:
        bits = int(np.array([np.float16(rng.uniform(-2.0, 2.0))]).view(np.uint16)[0])
        scales = block[48:56].view("<u2").copy()
        for i in range(4):
            scales[i] = (scales[i] & 0x0FFF) | (((bits >> (4 * i)) & 0xF) << 12)
        block[48:56] = scales.view(np.uint8)
    elif kind == T.MXFP4:
        block[0] = next(MXFP4_EXPONENTS)
    elif kind == T.IQ1_S:
        put_f16(block, 0)


out = Path(sys.argv[1])
for kind in (T.F16, T.BF16, T.Q8_0, T.Q5_K, T.Q6_K, T.IQ2_XXS, T.IQ2_XS, T.IQ1_M, T.MXFP4, T.IQ3_XXS, T.IQ1_S, T.IQ3_S, T.IQ2_S, T.Q4_K, T.IQ4_NL, T.Q2_K, T.Q3_K, T.IQ4_XS, T.Q4_0, T.Q4_1, T.Q5_0, T.Q5_1, T.Q2_0, T.F8_E4M3):
    elements, size = GGML_QUANT_SIZES[kind]
    if elements == 1:
        values = rng.uniform(-1e3, 1e3, 256 * BLOCKS).astype(np.float32)
        if kind == T.F16:
            raw = values.astype("<f2").view(np.uint8)
        elif kind == T.F8_E4M3:
            # Every byte that stands for a number.
            raw = np.array([byte for byte in range(256) if byte & 0x7F != 0x7F], dtype=np.uint8)
        else:
            raw = (values.view(np.uint32) >> 16).astype("<u2").view(np.uint8)
    else:
        raw = rng.integers(0, 256, (BLOCKS, size), dtype=np.uint8)
        for block in raw:
            finite_scales(kind, block)
        raw = raw.reshape(-1)
    expected = np.asarray(dequantize(raw, kind), dtype="<f4").reshape(-1)
    assert np.isfinite(expected).all(), kind.name
    (out / f"{kind.name}.blocks").write_bytes(raw.tobytes())
    (out / f"{kind.name}.values").write_bytes(expected.tobytes())
    print(f"{kind.name}: {raw.size} bytes -> {expected.size} values")
