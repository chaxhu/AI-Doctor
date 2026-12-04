"""The shared types and interfaces of the retrieval (RAG) layer.

The engine depends only on the :class:`Retriever` protocol, in the same way it
depends on :class:`~ai_doctor.llm.groq_client.ChatClient` rather than on Groq.
That keeps it testable with a fake retriever and no FAISS index or model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Chunk:
    """One passage of a source document, small enough to embed and to cite."""

    chunk_id: str
    doc_id: str
    title: str
    url: str
    licence: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk(Chunk):
    """A chunk returned for a query, with its similarity score (higher is closer)."""

    score: float


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors. Implemented by a real model and by a test fake."""

    model_name: str

    @property
    def dimension(self) -> int:
        """Length of each embedding vector."""
        ...

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages for the index. Returns a float32 array of shape (n, dimension)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one search query. Returns a float32 array of shape (dimension,)."""
        ...

    def count_tokens(self, text: str) -> int:
        """Count tokens the way the model will, so chunks never exceed its input limit."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """The narrow interface the diagnostic engine needs from a search index."""

    def retrieve_chunks(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks, most relevant first."""
        ...
