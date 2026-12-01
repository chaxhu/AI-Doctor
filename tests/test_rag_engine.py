"""Tests for retrieval inside the engine: the flag, the prompt, citations, API and UI.

Everything here is offline: FakeRetriever stands in for the FAISS index and
FakeChatClient for the LLM.
"""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ai_doctor.api.main import app, set_engine
from ai_doctor.config import Settings, get_settings
from ai_doctor.core.engine import DiagnosticEngine, build_retrieval_query
from ai_doctor.exceptions import RetrievalError
from ai_doctor.prompts import CONTEXT_BEGIN, CONTEXT_END, RAG_INSTRUCTION, SYSTEM_PROMPT
from ai_doctor.rag.base import RetrievedChunk
from ai_doctor.rag.citations import pop_cited_chunk_ids, resolve_citations
from ai_doctor.rag.corpus import MEDLINEPLUS_ATTRIBUTION
from ai_doctor.schemas import DiagnosisReport, Source
from tests.conftest import FIXTURES, VALID_PAYLOAD, FakeChatClient, FakeRetriever, FakeTranscriber

# The exact messages the engine sent before retrieval was wired in, recorded
# from commit c1702c7 with the same inputs as GOLDEN_CASES below.
GOLDEN_MESSAGES = json.loads((FIXTURES / "messages_before_rag.json").read_text(encoding="utf-8"))

GOLDEN_IMAGE = Image.new("RGB", (64, 48), (210, 120, 110))
GOLDEN_CASES = {
    "text": {"text": "my throat hurts and I have a fever"},
    "text_and_audio": {"text": "typed detail", "audio": b"audio-bytes"},
    "image_and_text": {"text": "rash on my back", "image": GOLDEN_IMAGE},
    "image_only": {"image": GOLDEN_IMAGE},
}
GOLDEN_TRANSCRIPT = "my back has been itchy for three days"


def make_chunk(chunk_id: str, title: str, text: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.rsplit("-", 1)[0],
        title=title,
        url=f"https://medlineplus.gov/{title.lower().replace(' ', '')}.html",
        licence="Public domain",
        text=f"{title}\n\n{text}",
        score=score,
    )


SORE_THROAT = make_chunk("mplus-1001-0", "Sore Throat", "Most sore throats are caused by viruses.")
STREP = make_chunk("mplus-2002-0", "Strep Throat", "Strep throat is a bacterial infection.", 0.8)


def make_settings(*, rag_enabled: bool, top_k: int = 4) -> Settings:
    return Settings(
        groq_api_key="test-key-not-real",
        elevenlabs_api_key=None,
        rag_enabled=rag_enabled,
        rag_top_k=top_k,
        _env_file=None,  # type: ignore[call-arg]
    )


def make_engine(
    *,
    rag_enabled: bool,
    chunks: list[RetrievedChunk] | None = None,
    payload: dict | None = None,
    top_k: int = 4,
) -> tuple[DiagnosticEngine, FakeChatClient, FakeRetriever]:
    client = FakeChatClient(payload)
    retriever = FakeRetriever([SORE_THROAT, STREP] if chunks is None else chunks)
    engine = DiagnosticEngine(
        settings=make_settings(rag_enabled=rag_enabled, top_k=top_k),
        client=client,
        transcriber=FakeTranscriber(GOLDEN_TRANSCRIPT),
        retriever=retriever,
    )
    return engine, client, retriever


def payload_citing(*chunk_ids: str) -> dict:
    return {**VALID_PAYLOAD, "cited_chunk_ids": list(chunk_ids)}


@pytest.fixture
def citation_log(caplog):
    """Capture the citations logger even after configure_logging() stopped propagation."""
    logger = logging.getLogger("ai_doctor.rag.citations")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="ai_doctor.rag.citations")
    yield caplog
    logger.removeHandler(caplog.handler)


class TestRagOff:
    @pytest.mark.parametrize("case", sorted(GOLDEN_CASES))
    def test_messages_are_exactly_what_they_were_before_rag(self, case):
        engine, client, _retriever = make_engine(rag_enabled=False)
        engine.diagnose(**GOLDEN_CASES[case])
        assert client.last_messages == GOLDEN_MESSAGES[case]

    def test_the_retriever_is_never_called(self):
        engine, _client, retriever = make_engine(rag_enabled=False)
        engine.diagnose(text="my throat hurts")
        assert retriever.queries == []

    def test_no_index_is_loaded(self, settings, fake_client, fake_transcriber):
        engine = DiagnosticEngine(
            settings=settings, client=fake_client, transcriber=fake_transcriber
        )
        engine.diagnose(text="my throat hurts")
        assert engine._retriever is None

    def test_sources_are_none(self):
        engine, _client, _retriever = make_engine(rag_enabled=False, payload=payload_citing("x"))
        assert engine.diagnose(text="my throat hurts").sources is None

    def test_rag_is_off_by_default(self, settings):
        assert settings.rag_enabled is False


class TestImageOnly:
    def test_skips_retrieval_and_leaves_sources_none(self, sample_image):
        engine, client, retriever = make_engine(rag_enabled=True, payload=payload_citing("x"))
        result = engine.diagnose_with_details(image=sample_image)
        assert retriever.queries == []
        assert result.retrieved_chunks is None
        assert result.report.sources is None
        assert CONTEXT_BEGIN not in json.dumps(client.last_messages)

    def test_messages_match_the_pre_rag_golden(self):
        engine, client, _retriever = make_engine(rag_enabled=True)
        engine.diagnose(**GOLDEN_CASES["image_only"])
        assert client.last_messages == GOLDEN_MESSAGES["image_only"]

    def test_image_with_text_still_retrieves_using_the_text(self, sample_image):
        engine, _client, retriever = make_engine(rag_enabled=True)
        engine.diagnose(text="rash on my back", image=sample_image)
        assert retriever.queries == [("rash on my back", 4)]


class TestRetrievalQuery:
    @pytest.mark.parametrize(
        ("text", "transcript", "expected"),
        [
            ("sore throat", None, "sore throat"),
            (None, "it hurts to swallow", "it hurts to swallow"),
            ("  sore throat ", " it hurts ", "sore throat\nit hurts"),
            ("   ", None, ""),
            (None, None, ""),
        ],
    )
    def test_combines_typed_text_and_transcript(self, text, transcript, expected):
        assert build_retrieval_query(text=text, transcript=transcript) == expected

    def test_engine_searches_with_text_and_transcript_and_top_k(self):
        engine, _client, retriever = make_engine(rag_enabled=True, top_k=2)
        engine.diagnose(text="typed detail", audio=b"audio-bytes")
        assert retriever.queries == [(f"typed detail\n{GOLDEN_TRANSCRIPT}", 2)]


class TestPromptWithContext:
    def test_system_prompt_gains_the_citation_rules(self):
        engine, client, _retriever = make_engine(rag_enabled=True)
        engine.diagnose(text="my throat hurts")
        system = client.last_messages[0]["content"]
        assert system == SYSTEM_PROMPT + RAG_INSTRUCTION
        assert "cited_chunk_ids" in system

    def test_user_turn_has_a_marked_context_block_with_ids(self):
        engine, client, _retriever = make_engine(rag_enabled=True)
        engine.diagnose(text="my throat hurts")
        user = client.last_messages[1]["content"]
        assert user.startswith(CONTEXT_BEGIN)
        assert f"[{SORE_THROAT.chunk_id}]\n{SORE_THROAT.text}" in user
        assert f"[{STREP.chunk_id}]\n{STREP.text}" in user
        # The context comes before the patient's words, and is closed first.
        assert user.index(CONTEXT_END) < user.index('Patient (typed): "my throat hurts"')

    def test_context_goes_in_the_text_part_of_an_image_turn(self, sample_image):
        engine, client, _retriever = make_engine(rag_enabled=True)
        engine.diagnose(text="rash on my back", image=sample_image)
        text_part, image_part = client.last_messages[1]["content"]
        assert CONTEXT_BEGIN in text_part["text"]
        assert image_part["type"] == "image_url"

    def test_nothing_retrieved_means_the_prompt_is_unchanged(self):
        engine, client, _retriever = make_engine(rag_enabled=True, chunks=[])
        report = engine.diagnose(**GOLDEN_CASES["text"])
        assert client.last_messages == GOLDEN_MESSAGES["text"]
        assert report.sources == []


class TestPopCitedChunkIds:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (["a", "b"], ["a", "b"]),
            (" a ", ["a"]),
            (["a", "a", " a "], ["a"]),
            (["a", "", None, 3, "b"], ["a", "b"]),
            ({"id": "a"}, []),
            (None, []),
        ],
    )
    def test_cleans_what_the_model_sent(self, raw, expected):
        payload = {"diagnosis": "x", "cited_chunk_ids": raw}
        assert pop_cited_chunk_ids(payload) == expected
        assert "cited_chunk_ids" not in payload

    def test_missing_key_gives_no_ids(self):
        assert pop_cited_chunk_ids({"diagnosis": "x"}) == []


class TestResolveCitations:
    def test_valid_ids_become_sources_in_cited_order(self):
        sources = resolve_citations([STREP.chunk_id, SORE_THROAT.chunk_id], [SORE_THROAT, STREP])
        assert sources == [
            Source(chunk_id=STREP.chunk_id, title=STREP.title, url=STREP.url),
            Source(chunk_id=SORE_THROAT.chunk_id, title=SORE_THROAT.title, url=SORE_THROAT.url),
        ]

    def test_unknown_ids_are_dropped_and_logged(self, citation_log):
        sources = resolve_citations(["mplus-1001-0", "mplus-9999-7"], [SORE_THROAT])
        assert [s.chunk_id for s in sources] == ["mplus-1001-0"]
        assert "mplus-9999-7" in citation_log.text
        assert citation_log.records[0].levelno == logging.WARNING

    def test_no_warning_when_every_id_is_valid(self, citation_log):
        resolve_citations(["mplus-1001-0"], [SORE_THROAT])
        assert citation_log.records == []


class TestEngineCitations:
    def test_end_to_end_keeps_valid_and_drops_hallucinated_ids(self, citation_log):
        engine, _client, _retriever = make_engine(
            rag_enabled=True, payload=payload_citing("mplus-1001-0", "mplus-9999-7")
        )
        result = engine.diagnose_with_details(text="my throat hurts")

        assert [s.chunk_id for s in result.report.sources or []] == ["mplus-1001-0"]
        # The raw list, before validation, is kept for the eval.
        assert result.cited_chunk_ids == ["mplus-1001-0", "mplus-9999-7"]
        assert result.retrieved_chunks == [SORE_THROAT, STREP]
        assert "mplus-9999-7" in citation_log.text

    def test_cited_chunk_ids_is_not_on_the_report(self):
        engine, _client, _retriever = make_engine(
            rag_enabled=True, payload=payload_citing("mplus-1001-0")
        )
        dumped = engine.diagnose(text="my throat hurts").model_dump()
        assert "cited_chunk_ids" not in dumped
        assert "cited_chunk_ids" not in DiagnosisReport.model_fields

    def test_citing_nothing_gives_an_empty_list(self):
        engine, _client, _retriever = make_engine(rag_enabled=True, payload=payload_citing())
        assert engine.diagnose(text="my throat hurts").sources == []

    def test_sources_from_the_model_are_ignored(self):
        payload = {**payload_citing(), "sources": [{"chunk_id": "made-up", "title": "x"}]}
        engine, _client, _retriever = make_engine(rag_enabled=True, payload=payload)
        assert engine.diagnose(text="my throat hurts").sources == []

    def test_the_clients_payload_is_not_mutated(self):
        payload = payload_citing("mplus-1001-0")
        engine, _client, _retriever = make_engine(rag_enabled=True, payload=payload)
        engine.diagnose(text="my throat hurts")
        assert payload["cited_chunk_ids"] == ["mplus-1001-0"]

    def test_a_missing_index_raises_retrieval_error(self, tmp_path):
        settings = make_settings(rag_enabled=True).model_copy(update={"rag_index_dir": tmp_path})
        engine = DiagnosticEngine(
            settings=settings, client=FakeChatClient(), transcriber=FakeTranscriber()
        )
        with pytest.raises(RetrievalError, match="ai-doctor index build"):
            engine.diagnose(text="my throat hurts")


class TestSourcesMarkdown:
    def test_sources_section_lists_links_and_attribution(self):
        report = DiagnosisReport(
            sources=[Source(chunk_id="mplus-1001-0", title="Sore Throat", url="https://m.gov/st")]
        )
        markdown = report.to_markdown()
        assert "**Sources:**" in markdown
        assert "[Sore Throat](https://m.gov/st) (`mplus-1001-0`)" in markdown
        assert MEDLINEPLUS_ATTRIBUTION in markdown

    @pytest.mark.parametrize("sources", [None, []])
    def test_no_sources_section_without_sources(self, sources):
        markdown = DiagnosisReport(sources=sources).to_markdown()
        assert "Sources" not in markdown
        assert MEDLINEPLUS_ATTRIBUTION not in markdown


class TestApiWithRag:
    @pytest.fixture
    def rag_client(self):
        engine, _client, _retriever = make_engine(
            rag_enabled=True, payload=payload_citing("mplus-1001-0", "mplus-9999-7")
        )
        set_engine(engine)
        app.dependency_overrides[get_settings] = lambda: engine.settings
        with TestClient(app) as test_client:
            yield test_client
        app.dependency_overrides.clear()
        set_engine(None)

    def test_response_has_validated_sources_only(self, rag_client):
        response = rag_client.post("/diagnose", data={"text": "my throat hurts"})
        assert response.status_code == 200
        body = response.json()
        assert body["report"]["sources"] == [
            {
                "chunk_id": "mplus-1001-0",
                "title": "Sore Throat",
                "url": "https://medlineplus.gov/sorethroat.html",
            }
        ]
        assert "cited_chunk_ids" not in response.text
        assert "mplus-9999-7" not in response.text
        assert "**Sources:**" in body["markdown"]

    def test_json_endpoint_has_sources_too(self, rag_client):
        response = rag_client.post("/diagnose/json", json={"text": "my throat hurts"})
        assert [s["chunk_id"] for s in response.json()["report"]["sources"]] == ["mplus-1001-0"]
        assert "cited_chunk_ids" not in response.text

    def test_health_reports_rag_enabled(self, rag_client):
        assert rag_client.get("/health").json()["rag_enabled"] is True

    def test_a_missing_index_is_503(self, tmp_path):
        settings = make_settings(rag_enabled=True).model_copy(update={"rag_index_dir": tmp_path})
        set_engine(
            DiagnosticEngine(
                settings=settings, client=FakeChatClient(), transcriber=FakeTranscriber()
            )
        )
        try:
            response = TestClient(app).post("/diagnose", data={"text": "sore throat"})
        finally:
            set_engine(None)
        assert response.status_code == 503
        assert "ai-doctor index build" in response.json()["detail"]


class TestUiWithRag:
    def test_ui_shows_sources_and_keeps_its_three_outputs(self):
        from ai_doctor.ui.app import UIController

        engine, _client, _retriever = make_engine(
            rag_enabled=True, payload=payload_citing("mplus-1001-0")
        )
        markdown, payload, speech = UIController(engine=engine, settings=engine.settings).diagnose(
            text="my throat hurts"
        )
        assert "[Sore Throat](https://medlineplus.gov/sorethroat.html)" in markdown
        assert payload is not None
        assert [s["chunk_id"] for s in payload["sources"]] == ["mplus-1001-0"]
        assert "cited_chunk_ids" not in payload
        assert speech
