"""Readers for the data formats pipelines write.

Each output in `PipelineInfo.outputs` names its format and versioned media
type, and a `SharedArtifact` carries the media type it was stored with. A
reader takes that media type and refuses a version it doesn't know, so a
layout change can't be read as the old one. The modules mirror model-service's
`model_service.formats` (same media types and layouts) without depending on it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rationai.formats import embedding_table, score_grid
from rationai.formats.media_type import UnsupportedFormat, require


if TYPE_CHECKING:
    from pathlib import Path


__all__ = ["UnsupportedFormat", "embedding_table", "read", "score_grid"]


def read(
    path: Path | str, media_type: str
) -> score_grid.ScoreGrid | embedding_table.EmbeddingTable:
    """Read an output with the reader its media type names.

    Args:
        path: The output file, e.g. a `SharedArtifact.path` as mounted here.
        media_type: The media type it was stored with, e.g.
            `SharedArtifact.media_type`.

    Returns:
        A `ScoreGrid` or an `EmbeddingTable`.

    Raises:
        UnsupportedFormat: If no reader knows that media type or version.
    """
    known = (score_grid.KNOWN, embedding_table.KNOWN)
    for module, types in zip((score_grid, embedding_table), known, strict=True):
        try:
            require(media_type, types)
        except UnsupportedFormat:
            continue
        return module.read(path, media_type)
    raise UnsupportedFormat(
        f"cannot read `{media_type}`; the readers know "
        f"{', '.join(t for types in known for t in types)}"
    )
