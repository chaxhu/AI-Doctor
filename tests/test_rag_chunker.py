"""Tests for splitting documents into overlapping chunks."""

from __future__ import annotations

import pytest

from ai_doctor.rag.chunker import chunk_document, chunk_documents, count_words
from ai_doctor.rag.corpus import Document, Section, load_medlineplus_xml
from tests.conftest import TINY_CORPUS


def make_document(*sections: Section, title: str = "Topic") -> Document:
    return Document(
        doc_id="mplus-1",
        title=title,
        url="https://example.org/topic",
        licence="test",
        sections=list(sections),
    )


def numbered_sentences(count: int, words_per_sentence: int = 10, start: int = 0) -> str:
    """Sentences like 'S0 w w w ... w.' so every one is unique and easy to find."""
    filler = " ".join(["word"] * (words_per_sentence - 1))
    return " ".join(f"S{start + i} {filler}." for i in range(count))


def chunk(document: Document, max_tokens: int = 50, overlap_tokens: int = 10):
    return chunk_document(
        document, max_tokens=max_tokens, overlap_tokens=overlap_tokens, count_tokens=count_words
    )


class TestSizes:
    def test_every_chunk_is_within_max_tokens(self):
        document = make_document(Section(None, [numbered_sentences(40)]))
        chunks = chunk(document, max_tokens=50, overlap_tokens=10)
        assert len(chunks) > 1
        assert all(count_words(c.text) <= 50 for c in chunks)

    def test_a_small_document_is_one_chunk(self):
        document = make_document(Section(None, ["Just one short sentence."]))
        chunks = chunk(document)
        assert len(chunks) == 1
        assert chunks[0].text == "Topic\n\nJust one short sentence."

    def test_every_chunk_starts_with_the_title(self):
        document = make_document(Section(None, [numbered_sentences(40)]), title="Sunburn")
        assert all(c.text.startswith("Sunburn\n\n") for c in chunk(document))

    def test_an_over_long_sentence_is_cut_into_word_windows(self):
        long_sentence = " ".join(f"w{i}" for i in range(200))  # no full stops at all
        document = make_document(Section(None, [long_sentence]))
        chunks = chunk(document, max_tokens=50, overlap_tokens=0)
        assert len(chunks) > 1
        assert all(count_words(c.text) <= 50 for c in chunks)
        # Nothing is lost: every word appears in some chunk.
        joined = " ".join(c.text for c in chunks)
        assert all(f"w{i}" in joined.split() for i in range(200))


class TestOverlap:
    def test_neighbouring_chunks_share_their_boundary_sentence(self):
        document = make_document(Section(None, [numbered_sentences(20)]))
        first, second = chunk(document, max_tokens=50, overlap_tokens=10)[:2]
        last_sentence_of_first = first.text.split(". ")[-1].rstrip(".")
        assert last_sentence_of_first in second.text

    def test_zero_overlap_repeats_nothing(self):
        document = make_document(Section(None, [numbered_sentences(20)]))
        chunks = chunk(document, max_tokens=50, overlap_tokens=0)
        seen = [s for c in chunks for s in c.text.split() if s.startswith("S")]
        assert len(seen) == len(set(seen)) == 20

    def test_no_overlap_across_a_heading(self):
        document = make_document(
            Section(None, [numbered_sentences(4)]),
            Section("Treatment", [numbered_sentences(4, start=100)]),
        )
        chunks = chunk(document, max_tokens=50, overlap_tokens=10)
        assert len(chunks) == 2
        assert chunks[1].text.startswith("Topic\n\nTreatment\nS100")


class TestHeadings:
    def test_a_heading_stays_with_its_first_sentence(self):
        document = make_document(
            Section(None, ["Intro sentence."]),
            Section("Symptoms", ["Swelling and pain."]),
        )
        assert "Symptoms\nSwelling and pain." in chunk(document)[0].text

    def test_small_sections_are_packed_together(self):
        document = make_document(
            Section(None, ["Intro."]),
            Section("A", ["Short."]),
            Section("B", ["Also short."]),
        )
        assert len(chunk(document)) == 1

    def test_paragraphs_are_separated_by_a_blank_line(self):
        document = make_document(Section(None, ["First paragraph.", "Second paragraph."]))
        assert "First paragraph.\n\nSecond paragraph." in chunk(document)[0].text


class TestEdgeCases:
    def test_a_document_with_no_sections_gives_no_chunks(self):
        assert chunk(make_document()) == []

    @pytest.mark.parametrize("overlap", [50, 60])
    def test_overlap_must_be_smaller_than_max(self, overlap):
        with pytest.raises(ValueError, match="overlap_tokens"):
            chunk(make_document(Section(None, ["x."])), max_tokens=50, overlap_tokens=overlap)

    def test_max_tokens_must_be_positive(self):
        with pytest.raises(ValueError, match="max_tokens"):
            chunk(make_document(Section(None, ["x."])), max_tokens=0, overlap_tokens=0)

    def test_a_title_longer_than_max_tokens_is_rejected(self):
        document = make_document(Section(None, ["x."]), title="very " * 60)
        with pytest.raises(ValueError, match="title"):
            chunk(document, max_tokens=50, overlap_tokens=0)


class TestIdsAndMetadata:
    def test_chunk_ids_are_stable_and_sequential(self):
        document = make_document(Section(None, [numbered_sentences(20)]))
        ids = [c.chunk_id for c in chunk(document)]
        assert ids == [f"mplus-1-{i}" for i in range(len(ids))]
        assert ids == [c.chunk_id for c in chunk(document)]  # same input, same ids

    def test_chunks_carry_the_document_metadata(self):
        documents = load_medlineplus_xml(TINY_CORPUS)
        chunks = chunk_documents(
            documents, max_tokens=50, overlap_tokens=10, count_tokens=count_words
        )
        assert {c.doc_id for c in chunks} == {d.doc_id for d in documents}
        assert all(c.url.startswith("https://medlineplus.gov/") for c in chunks)
