"""Writes what Basalt's converter decodes EXL3 to: a random tile for each count of bits, as f16; a random row of a table
for each count of bits, as f32; and the rows in EXL3R_8.rows with the biases in EXL3R_8.biases added, as f32.

Those are rows 10,012,346 and 170,012,759 of the table of n-grams in jabbatheduck/Qwen3.8-FN-EXL3-3.68, which heads 0 and 8
read, and the biases of these heads.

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

# Values of a row, a multiple of 16 but not of 32.
WIDTH = 48
rows, values = [], []
for bits in range(1, 9):
    row = rng.integers(0, 1 << 16, 1 + WIDTH * bits // 16, np.uint16)
    row[0] = np.float16(rng.uniform(-2, 2)).view(np.uint16)
    rows.append(row.tobytes())
    values.append(exl3.ngram_rows(row[None], WIDTH).astype("<f4").tobytes())
(to / "EXL3R.rows").write_bytes(b"".join(rows))
(to / "EXL3R.values").write_bytes(b"".join(values))

true = np.fromfile(to / "EXL3R_8.rows", "<u2").reshape(2, -1)
biases = np.fromfile(to / "EXL3R_8.biases", "<f2").reshape(2, -1).astype(np.float32)
values = exl3.ngram_rows(true, biases.shape[1], biases)
(to / "EXL3R_8.values").write_bytes(values.astype("<f4").tobytes())
