"""A :class:`~ai_doctor.rag.base.Retriever` that searches a FAISS index on disk."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ai_doctor.rag.base import Embedder, RetrievedChunk
from ai_doctor.rag.index import ChunkIndex, load_index, search_index


class FaissRetriever:
    """Embeds the query and returns the most similar chunks from the index."""

    def __init__(self, index: ChunkIndex, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder

    @classmethod
    def from_directory(cls, directory: Path, embedder: Embedder) -> FaissRetriever:
        """Load the index saved in ``directory``."""
        return cls(load_index(directory, expected_model=embedder.model_name), embedder)

    def retrieve_chunks(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not query.strip() or top_k <= 0:
            return []
        query_vector = self.embedder.embed_query(query)
        results = search_index(self.index, query_vector, top_k)
        return [
            RetrievedChunk(**asdict(self.index.chunks[position]), score=score)
            for position, score in results
        ]
