"""Tests for building, saving, loading and searching the FAISS index.

These build real FAISS indexes but use FakeEmbedder, so they need no model
download and no network.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ai_doctor import cli
from ai_doctor.exceptions import RetrievalError
from ai_doctor.rag.base import Retriever
from ai_doctor.rag.corpus import load_medlineplus_xml
from ai_doctor.rag.faiss_retriever import FaissRetriever
from ai_doctor.rag.index import (
    CHUNKS_FILE,
    MANIFEST_FILE,
    build_index,
    load_index,
    read_manifest,
    save_index,
)
from tests.conftest import TINY_CORPUS, FakeEmbedder


@pytest.fixture
def tiny_index():
    return build_index(
        load_medlineplus_xml(TINY_CORPUS),
        FakeEmbedder(),
        chunk_tokens=60,
        chunk_overlap=10,
        corpus_name=TINY_CORPUS.name,
    )


class TestBuild:
    def test_one_vector_per_chunk(self, tiny_index):
        assert tiny_index.faiss_index.ntotal == len(tiny_index.chunks) > 0

    def test_manifest_records_how_it_was_built(self, tiny_index):
        manifest = tiny_index.manifest
        assert manifest["embedding_model"] == FakeEmbedder.model_name
        assert manifest["chunk_tokens"] == 60
        assert manifest["chunk_overlap"] == 10
        assert manifest["corpus"] == "mplus_tiny.xml"
        assert manifest["document_count"] == 4
        assert manifest["chunk_count"] == len(tiny_index.chunks)

    def test_an_empty_corpus_is_an_error(self):
        with pytest.raises(RetrievalError, match="no chunks"):
            build_index([], FakeEmbedder(), chunk_tokens=60, chunk_overlap=10, corpus_name="empty")


class TestSaveAndLoad:
    def test_round_trip_keeps_chunks_and_vectors(self, tiny_index, tmp_path):
        save_index(tiny_index, tmp_path)
        loaded = load_index(tmp_path, expected_model=FakeEmbedder.model_name)

        assert loaded.chunks == tiny_index.chunks
        assert loaded.manifest == tiny_index.manifest
        original = tiny_index.faiss_index.reconstruct_n(0, tiny_index.faiss_index.ntotal)
        restored = loaded.faiss_index.reconstruct_n(0, loaded.faiss_index.ntotal)
        np.testing.assert_array_equal(original, restored)

    def test_chunks_file_has_the_citation_metadata(self, tiny_index, tmp_path):
        save_index(tiny_index, tmp_path)
        first = json.loads((tmp_path / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()[0])
        assert set(first) == {"chunk_id", "doc_id", "title", "url", "licence", "text"}

    def test_a_different_embedding_model_is_refused(self, tiny_index, tmp_path):
        save_index(tiny_index, tmp_path)
        with pytest.raises(RetrievalError, match="Rebuild the index"):
            load_index(tmp_path, expected_model="some-other-model")

    def test_a_missing_index_explains_how_to_build_one(self, tmp_path):
        with pytest.raises(RetrievalError, match="ai-doctor index build"):
            load_index(tmp_path, expected_model=FakeEmbedder.model_name)

    def test_a_chunk_count_mismatch_is_detected(self, tiny_index, tmp_path):
        save_index(tiny_index, tmp_path)
        lines = (tmp_path / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
        (tmp_path / CHUNKS_FILE).write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        with pytest.raises(RetrievalError, match="inconsistent"):
            load_index(tmp_path, expected_model=FakeEmbedder.model_name)


class TestFaissRetriever:
    @pytest.fixture
    def retriever(self, tiny_index):
        return FaissRetriever(tiny_index, FakeEmbedder())

    def test_satisfies_the_retriever_protocol(self, retriever):
        assert isinstance(retriever, Retriever)

    @pytest.mark.parametrize(
        ("query", "expected_doc"),
        [
            ("my throat hurts when I swallow", "mplus-1001"),
            ("red sore skin after a day in the sun", "mplus-1002"),
            ("I twisted my ankle and it is swollen", "mplus-1003"),
            ("strong headache with nausea and light sensitivity", "mplus-1004"),
        ],
    )
    def test_an_obvious_query_finds_its_topic_first(self, retriever, query, expected_doc):
        results = retriever.retrieve_chunks(query, top_k=3)
        assert results[0].doc_id == expected_doc

    def test_results_are_sorted_by_score(self, retriever):
        scores = [r.score for r in retriever.retrieve_chunks("sore throat", top_k=5)]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_larger_than_the_index_returns_every_chunk_once(self, retriever, tiny_index):
        results = retriever.retrieve_chunks("throat", top_k=100)
        assert len(results) == len(tiny_index.chunks)
        assert len({r.chunk_id for r in results}) == len(results)

    @pytest.mark.parametrize("query", ["", "   "])
    def test_an_empty_query_returns_nothing(self, retriever, query):
        assert retriever.retrieve_chunks(query, top_k=3) == []

    def test_from_directory_loads_a_saved_index(self, tiny_index, tmp_path):
        save_index(tiny_index, tmp_path)
        retriever = FaissRetriever.from_directory(tmp_path, FakeEmbedder())
        assert retriever.retrieve_chunks("sunburn", top_k=1)[0].doc_id == "mplus-1002"


class TestIndexCli:
    @pytest.fixture(autouse=True)
    def fake_embedder(self, monkeypatch):
        monkeypatch.setattr(cli, "make_embedder", lambda model_name: FakeEmbedder())

    def test_build_then_info(self, tmp_path, capsys):
        out = tmp_path / "index"
        code = cli.main(
            [
                "index",
                "build",
                "--corpus",
                str(TINY_CORPUS),
                "--out",
                str(out),
                "--chunk-tokens",
                "60",
                "--overlap",
                "5",
            ]
        )
        assert code == cli.EXIT_OK
        assert "Loaded 4 English health topics" in capsys.readouterr().out
        assert read_manifest(out)["chunk_overlap"] == 5

        assert cli.main(["index", "info", "--dir", str(out)]) == cli.EXIT_OK
        assert json.loads(capsys.readouterr().out)["corpus"] == "mplus_tiny.xml"

    def test_build_with_a_missing_corpus_is_a_usage_error(self, tmp_path, capsys):
        code = cli.main(["index", "build", "--corpus", str(tmp_path / "nope.xml")])
        assert code == cli.EXIT_USAGE
        assert "file not found" in capsys.readouterr().err

    def test_info_without_an_index_is_an_error(self, tmp_path, capsys):
        assert cli.main(["index", "info", "--dir", str(tmp_path)]) == cli.EXIT_ERROR
        assert "ai-doctor index build" in capsys.readouterr().err

    def test_index_needs_a_subcommand(self):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["index"])

    def test_manifest_file_is_written(self, tmp_path):
        cli.main(["index", "build", "--corpus", str(TINY_CORPUS), "--out", str(tmp_path)])
        assert (tmp_path / MANIFEST_FILE).is_file()
