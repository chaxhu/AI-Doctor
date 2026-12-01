"""Local text embeddings with sentence-transformers.

The model runs on the CPU, needs no API key and costs nothing per query. It is
downloaded from Hugging Face the first time it is used, then cached.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ai_doctor.exceptions import MissingDependencyError

# bge models were trained with this instruction in front of search queries, and
# retrieve noticeably better with it. Passages are embedded without it.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder:
    """An :class:`~ai_doctor.rag.base.Embedder` backed by a sentence-transformers model."""

    def __init__(self, model_name: str, *, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        """The loaded model. Imported lazily so the package works without the rag extra."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise MissingDependencyError(
                    "sentence-transformers", "rag", "Retrieval (RAG)"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self._encode([prefix + text])[0]

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.tokenize(text))

    def _encode(self, texts: list[str]) -> np.ndarray:
        # Normalising to unit length makes the inner product equal to cosine
        # similarity, which is what the FAISS index searches by.
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 100,
        )
        return np.asarray(vectors, dtype=np.float32)
