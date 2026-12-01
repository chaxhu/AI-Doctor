"""Live test of the real embedding model.

It downloads ``BAAI/bge-small-en-v1.5`` from Hugging Face on first run (about
130 MB) and needs ``pip install -e ".[rag]"``, so it is marked ``integration``
and excluded from the default offline run:

    pytest -m integration tests/test_rag_live.py
"""

from __future__ import annotations

import numpy as np
import pytest

from ai_doctor.rag.corpus import load_medlineplus_xml
from ai_doctor.rag.embedder import SentenceTransformerEmbedder
from ai_doctor.rag.faiss_retriever import FaissRetriever
from ai_doctor.rag.index import build_index
from tests.conftest import TINY_CORPUS

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    pytest.importorskip("sentence_transformers")
    return SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")


def test_vectors_are_384_dimensional_and_unit_length(embedder):
    vectors = embedder.embed_documents(["Sore throat", "Sunburn"])
    assert vectors.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)
    assert embedder.dimension == 384


def test_real_model_retrieves_the_right_topic_from_plain_words(embedder):
    index = build_index(
        load_medlineplus_xml(TINY_CORPUS),
        embedder,
        chunk_tokens=350,
        chunk_overlap=50,
        corpus_name=TINY_CORPUS.name,
    )
    retriever = FaissRetriever(index, embedder)
    # No word overlap with the topic title, so this needs real semantic matching.
    results = retriever.retrieve_chunks("it hurts when I swallow", top_k=1)
    assert results[0].doc_id == "mplus-1001"
