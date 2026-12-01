"""Check the chunk ids the model cites against the chunks it was actually given."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ai_doctor.logging_utils import get_logger
from ai_doctor.rag.base import RetrievedChunk
from ai_doctor.schemas import Source

logger = get_logger(__name__)

CITED_IDS_KEY = "cited_chunk_ids"


def pop_cited_chunk_ids(payload: dict[str, Any]) -> list[str]:
    """Remove the model's ``cited_chunk_ids`` from ``payload`` and return them, cleaned.

    The key is removed so it never reaches :class:`~ai_doctor.schemas.DiagnosisReport`:
    callers should only ever see sources that passed :func:`resolve_citations`.
    Models are inconsistent here, so a single string is accepted as one id,
    blanks and non-strings are skipped, and repeated ids are kept once.
    """
    raw = payload.pop(CITED_IDS_KEY, None)
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    cleaned: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip() and item.strip() not in cleaned:
            cleaned.append(item.strip())
    return cleaned


def resolve_citations(
    cited_ids: Sequence[str], retrieved: Sequence[RetrievedChunk]
) -> list[Source]:
    """Turn cited ids into sources, dropping any id that was not retrieved.

    Why drop rather than keep: a model can invent a plausible-looking id, or
    "cite" something it remembers from training. Only ids we actually put in the
    prompt point to a passage the user can check, so anything else is removed
    and logged instead of being shown as a source.
    """
    by_id = {chunk.chunk_id: chunk for chunk in retrieved}
    unknown = [chunk_id for chunk_id in cited_ids if chunk_id not in by_id]
    if unknown:
        logger.warning(
            "Dropped %d cited chunk id(s) that were not retrieved: %s",
            len(unknown),
            ", ".join(unknown),
        )
    return [
        Source(chunk_id=chunk_id, title=by_id[chunk_id].title, url=by_id[chunk_id].url)
        for chunk_id in cited_ids
        if chunk_id in by_id
    ]
