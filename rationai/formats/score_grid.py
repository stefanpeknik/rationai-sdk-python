"""`score_grid` v1: scores, one per cell of a grid laid over a slide level.

Media type `application/vnd.rationai.score-grid+npz; version=1`. A NumPy
`.npz` archive holding what the model produced, at the resolution it produced
it:

- `values`: float32 scores in 0..1, shaped (channels, rows, columns);
- `scored`: bool (rows, columns), whether any tile covered the cell, so a
  cell the model gave 0 differs from one it never scored;
- `level`: int64, the slide level the scores were computed at;
- `level_size`: int64 (2,), that level's width and height in pixels;
- `cell_size`: float64, pixels of that level one cell covers along each axis;
- `mpp`: float64 (2,), microns per pixel of that level, x and y.

Cell (r, c) covers the level's pixels from (c, r) * cell_size; the grid may
reach past the level's edge. An image of the slide's size is the grid scaled
by `cell_size`. Several channels are allowed. model-service's `score_grid`
sink writes it, and its heatmap builder wrote the same layout as
`application/x-npz`, which this reader also takes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from rationai.formats.media_type import media_type, require


if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


NAME = "score_grid"
VERSION = 1
EXTENSION = "npz"
"""The file name suffix, without the dot."""
MEDIA_TYPE = media_type("score-grid", EXTENSION, VERSION)
LEGACY_MEDIA_TYPE = "application/x-npz"
"""What the heatmap builder stores the same layout as (transitional)."""

KNOWN = (MEDIA_TYPE, LEGACY_MEDIA_TYPE)


@dataclass(frozen=True, slots=True)
class ScoreGrid:
    """A score grid, as described in the module docstring.

    Attributes:
        values: float32 scores in 0..1, shaped (channels, rows, columns).
        scored: bool (rows, columns), whether any tile covered the cell.
        level: The slide level the scores were computed at.
        level_size: That level's width and height in pixels.
        cell_size: Pixels of that level one cell covers along each axis.
        mpp: Microns per pixel of that level, x and y.
    """

    values: NDArray[np.float32]
    scored: NDArray[np.bool_]
    level: int
    level_size: tuple[int, int]
    cell_size: float
    mpp: tuple[float, float]


def read(path: Path | str, media_type: str = MEDIA_TYPE) -> ScoreGrid:
    """Read a score grid.

    Args:
        path: `.npz` file to read; pickled arrays are refused.
        media_type: The media type the output was stored with.

    Returns:
        The score grid.

    Raises:
        UnsupportedFormat: For a media type or version this reader doesn't know.
    """
    require(media_type, KNOWN)
    with np.load(path, allow_pickle=False) as stored:
        width, height = (int(value) for value in stored["level_size"])
        mpp_x, mpp_y = (float(value) for value in stored["mpp"])
        return ScoreGrid(
            values=stored["values"],
            scored=stored["scored"],
            level=int(stored["level"]),
            level_size=(width, height),
            cell_size=float(stored["cell_size"]),
            mpp=(mpp_x, mpp_y),
        )
