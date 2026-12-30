"""Writes a random tile of EXL3 for each count of bits, and the f16 that Basalt's converter decodes them to.

Run with numpy installed: python generate_exl3.py <Basalt's tools/convert> <this directory>
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1])
import exl3  # noqa: E402

# Bits of two weights.
BITS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
rng = np.random.default_rng(20261229)
tiles, halves = [], []
for bits in BITS:
    tile = rng.integers(0, 1 << 16, 8 * bits, np.uint16)
    tiles.append(tile.tobytes())
    # Inputs by outputs, which are written as rows of outputs.
    halves.append(exl3.reconstruct(tile[None, None]).T.astype("<f2").tobytes())
to = Path(sys.argv[2])
(to / "EXL3.tiles").write_bytes(b"".join(tiles))
(to / "EXL3.halves").write_bytes(b"".join(halves))
