"""`embedding_table` v2: one feature row per tile of a slide level.

Media type `application/vnd.rationai.embedding-table+hdf5; version=2`. An
HDF5 file (`.h5`) whose layout is the tile-embeddings builder's, which already
calls it `schema_version` 2:

- `coordinates`: int64 (tiles, 2), each tile's top-left corner (x, y) in
  pixels of the slide level the tiles were read at;
- `features`: float32, row i belonging to coordinate i. With one summary a
  row is the model's vector, (tiles, dim); with several it holds one vector
  per summary, in `summary_names` order, (tiles, summaries, dim). A table
  with no tile (every tile was background) is (0, 0) or (0, summaries, 0);
- file attributes, the header:
  - `schema_version`: 2;
  - `model_id`: the served model that computed the features;
  - `summary_names`: the names of its summaries, e.g. `global`,
    `local_mean` (strings);
  - `coordinate_space`: `slide_level`, as `coordinates` are given;
  - `slide_level`: the level read;
  - `level_downsample`: that level's downsample from level 0, so level-0
    pixels are `coordinates * level_downsample`;
  - `slide_width`, `slide_height`: that level's size in pixels;
  - `mpp_x`, `mpp_y`: microns per pixel of that level;
  - `model_mpp`: the microns per pixel the model asks for (the level read is
    the closest one);
  - `tile_size`: tile edge in pixels of the level; a tile covers
    `coordinates` to `coordinates + tile_size`;
  - `stride`: pixels between neighbouring grid tiles;
  - `tile_count`: rows in the table.

Rows follow the grid in row-major order (y, then x), and tiles the tissue
filter or the region of interest dropped get no row. model-service's
`embedding_table` sink writes it, and its tile-embeddings builder wrote the
same layout as `application/x-hdf5`, which this reader also takes. Reading
needs `h5py`: install the SDK with the `hdf5` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from rationai.formats.media_type import UnsupportedFormat, media_type, require


if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from numpy.typing import NDArray


NAME = "embedding_table"
VERSION = 2
EXTENSION = "h5"
"""The file name suffix, without the dot."""
MEDIA_TYPE = media_type("embedding-table", "hdf5", VERSION)
LEGACY_MEDIA_TYPE = "application/x-hdf5"
"""What the tile-embeddings builder stores the same layout as (transitional)."""

KNOWN = (MEDIA_TYPE, LEGACY_MEDIA_TYPE)


@dataclass(frozen=True, slots=True)
class Header:
    """The header attributes, as described in the module docstring.

    `schema_version`, `coordinate_space` and `tile_count` are not here: the
    first two are fixed, and `tile_count` is the number of rows.

    Attributes:
        model_id: The served model that computed the features.
        summary_names: Its summaries, one vector each per tile.
        slide_level: The slide level read.
        level_downsample: That level's downsample from level 0.
        slide_width: That level's width in pixels.
        slide_height: That level's height in pixels.
        mpp_x: Microns per pixel of that level along x.
        mpp_y: Microns per pixel of that level along y.
        model_mpp: The microns per pixel the model asks for.
        tile_size: Tile edge in pixels of the level.
        stride: Pixels between neighbouring grid tiles.
    """

    model_id: str
    summary_names: tuple[str, ...]
    slide_level: int
    level_downsample: float
    slide_width: int
    slide_height: int
    mpp_x: float
    mpp_y: float
    model_mpp: float
    tile_size: int
    stride: int


@dataclass(frozen=True, slots=True)
class EmbeddingTable:
    """An embedding table, as described in the module docstring.

    Attributes:
        header: Where the tiles come from and what computed them.
        coordinates: int64 (tiles, 2), each tile's top-left (x, y).
        features: float32 (tiles, dim), or (tiles, summaries, dim).
    """

    header: Header
    coordinates: NDArray[np.int64]
    features: NDArray[np.float32]


def read(path: Path | str, media_type: str = MEDIA_TYPE) -> EmbeddingTable:
    """Read an embedding table.

    Args:
        path: `.h5` file to read.
        media_type: The media type the output was stored with.

    Returns:
        The table.

    Raises:
        UnsupportedFormat: For a media type or version this reader doesn't
            know, or a file whose `schema_version` is not 2.
    """
    import h5py

    require(media_type, KNOWN)
    with h5py.File(path, "r") as file:
        attrs = file.attrs
        if attrs.get("schema_version") != VERSION:
            raise UnsupportedFormat(
                f"{path} has schema_version {attrs.get('schema_version')}; "
                f"this reader knows {VERSION}"
            )
        header = Header(
            model_id=_text(attrs["model_id"]),
            summary_names=tuple(_text(name) for name in attrs["summary_names"]),
            slide_level=int(attrs["slide_level"]),
            level_downsample=float(attrs["level_downsample"]),
            slide_width=int(attrs["slide_width"]),
            slide_height=int(attrs["slide_height"]),
            mpp_x=float(attrs["mpp_x"]),
            mpp_y=float(attrs["mpp_y"]),
            model_mpp=float(attrs["model_mpp"]),
            tile_size=int(attrs["tile_size"]),
            stride=int(attrs["stride"]),
        )
        return EmbeddingTable(header, file["coordinates"][()], file["features"][()])


def _text(value: Any) -> str:
    """An HDF5 string attribute as `str`, whether stored as bytes or text."""
    return value.decode() if isinstance(value, bytes) else str(value)
