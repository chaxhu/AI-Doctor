"""Build, save and load the FAISS index of corpus chunks.

An index directory holds three files:

``index.faiss``    the vectors, one row per chunk, in chunk order
``chunks.jsonl``   one JSON line per chunk: id, title, URL, licence and text
``manifest.json``  how the index was built: embedding model, chunk settings, corpus

The manifest lets us refuse to load an index built with a different embedding
model. Vectors from two different models are not comparable, and searching
them would silently return nonsense rather than fail.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from ai_doctor.exceptions import MissingDependencyError, RetrievalError
from ai_doctor.logging_utils import get_logger
from ai_doctor.rag.base import Chunk, Embedder
from ai_doctor.rag.chunker import chunk_documents
from ai_doctor.rag.corpus import Document

logger = get_logger(__name__)

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


@dataclass
class ChunkIndex:
    """The searchable vectors plus the chunks they stand for, in the same order."""

    faiss_index: Any
    chunks: list[Chunk]
    manifest: dict[str, Any]


def import_faiss() -> Any:
    """Import faiss, or explain how to install it."""
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError("faiss-cpu", "rag", "Retrieval (RAG)") from exc
    return faiss


def build_index(
    documents: list[Document],
    embedder: Embedder,
    *,
    chunk_tokens: int,
    chunk_overlap: int,
    corpus_name: str,
) -> ChunkIndex:
    """Chunk the documents, embed every chunk and put the vectors in a FAISS index."""
    chunks = chunk_documents(
        documents,
        max_tokens=chunk_tokens,
        overlap_tokens=chunk_overlap,
        count_tokens=embedder.count_tokens,
    )
    if not chunks:
        raise RetrievalError("The corpus produced no chunks; is the file empty?")

    logger.info("Embedding %d chunks from %d documents.", len(chunks), len(documents))
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])

    # A flat inner-product index compares the query with every chunk. With a few
    # thousand chunks that is exact and still takes milliseconds, so an
    # approximate index would add complexity for no benefit.
    faiss_index = import_faiss().IndexFlatIP(vectors.shape[1])
    faiss_index.add(vectors)

    manifest = {
        "embedding_model": embedder.model_name,
        "dimension": int(vectors.shape[1]),
        "chunk_tokens": chunk_tokens,
        "chunk_overlap": chunk_overlap,
        "corpus": corpus_name,
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "built_on": date.today().isoformat(),
    }
    return ChunkIndex(faiss_index=faiss_index, chunks=chunks, manifest=manifest)


def save_index(index: ChunkIndex, directory: Path) -> None:
    """Write the three index files into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    import_faiss().write_index(index.faiss_index, str(directory / INDEX_FILE))
    with (directory / CHUNKS_FILE).open("w", encoding="utf-8") as handle:
        for chunk in index.chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    (directory / MANIFEST_FILE).write_text(json.dumps(index.manifest, indent=2), encoding="utf-8")


def read_manifest(directory: Path) -> dict[str, Any]:
    """Read an index's manifest, or explain that the index has not been built."""
    path = directory / MANIFEST_FILE
    if not path.is_file():
        raise RetrievalError(
            f"No RAG index found in {directory}. Build one with: "
            "ai-doctor index build --corpus <mplus_topics_*.xml>"
        )
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


def load_index(directory: Path, *, expected_model: str) -> ChunkIndex:
    """Load an index, checking that it was built with ``expected_model``."""
    manifest = read_manifest(directory)
    if manifest.get("embedding_model") != expected_model:
        raise RetrievalError(
            f"The index in {directory} was built with {manifest.get('embedding_model')!r}, "
            f"but RAG_EMBEDDING_MODEL is {expected_model!r}. Rebuild the index."
        )

    faiss_index = import_faiss().read_index(str(directory / INDEX_FILE))
    with (directory / CHUNKS_FILE).open(encoding="utf-8") as handle:
        chunks = [Chunk(**json.loads(line)) for line in handle if line.strip()]

    if faiss_index.ntotal != len(chunks):
        raise RetrievalError(
            f"The index in {directory} is inconsistent: {faiss_index.ntotal} vectors "
            f"but {len(chunks)} chunks. Rebuild the index."
        )
    return ChunkIndex(faiss_index=faiss_index, chunks=chunks, manifest=manifest)


def search_index(
    index: ChunkIndex, query_vector: np.ndarray, top_k: int
) -> list[tuple[int, float]]:
    """Return ``(chunk position, score)`` pairs for the ``top_k`` closest chunks."""
    query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
    scores, positions = index.faiss_index.search(query, top_k)
    # FAISS pads with position -1 when the index holds fewer than top_k vectors.
    return [
        (int(position), float(score))
        for position, score in zip(positions[0], scores[0], strict=True)
        if position != -1
    ]
