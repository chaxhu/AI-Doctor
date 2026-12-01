"""Retrieval-augmented generation: ground answers in MedlinePlus reference text.

Off by default (``RAG_ENABLED=false``). See ``docs/rag_walkthrough.md``.
"""

from ai_doctor.rag.base import Chunk, Embedder, RetrievedChunk, Retriever

__all__ = ["Chunk", "Embedder", "RetrievedChunk", "Retriever"]
