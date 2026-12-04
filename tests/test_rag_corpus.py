"""Tests for loading MedlinePlus XML into documents."""

from __future__ import annotations

from ai_doctor.rag.corpus import MEDLINEPLUS_LICENCE, load_medlineplus_xml, parse_summary_html
from tests.conftest import TINY_CORPUS


class TestParseSummaryHtml:
    def test_paragraphs_and_list_items_become_separate_paragraphs(self):
        sections = parse_summary_html("<p>First.</p><ul><li>One.</li><li>Two.</li></ul>")
        assert len(sections) == 1
        assert sections[0].heading is None
        assert sections[0].paragraphs == ["First.", "One.", "Two."]

    def test_headings_start_new_sections(self):
        sections = parse_summary_html("<p>Intro.</p><h3>Treatment</h3><p>Rest.</p>")
        assert [s.heading for s in sections] == [None, "Treatment"]
        assert sections[1].paragraphs == ["Rest."]

    def test_inline_tags_do_not_split_text(self):
        sections = parse_summary_html('<p>Caused by <a href="x">colds</a> and <b>flu</b>.</p>')
        assert sections[0].paragraphs == ["Caused by colds and flu."]

    def test_whitespace_is_collapsed(self):
        sections = parse_summary_html("<p>  lots \n\n of   space </p>")
        assert sections[0].paragraphs == ["lots of space"]

    def test_empty_html_gives_no_sections(self):
        assert parse_summary_html("") == []

    def test_a_heading_with_no_text_under_it_is_dropped(self):
        sections = parse_summary_html("<p>Intro.</p><h3>Empty heading</h3>")
        assert [s.heading for s in sections] == [None]


class TestLoadMedlinePlusXml:
    def test_loads_only_english_topics_with_a_summary(self):
        documents = load_medlineplus_xml(TINY_CORPUS)
        assert [d.title for d in documents] == [
            "Sore Throat",
            "Sunburn",
            "Ankle Sprain",
            "Migraine",
        ]

    def test_records_id_url_and_licence(self):
        sore_throat = load_medlineplus_xml(TINY_CORPUS)[0]
        assert sore_throat.doc_id == "mplus-1001"
        assert sore_throat.url == "https://medlineplus.gov/sorethroat.html"
        assert sore_throat.licence == MEDLINEPLUS_LICENCE

    def test_keeps_heading_sections(self):
        sore_throat = load_medlineplus_xml(TINY_CORPUS)[0]
        assert [s.heading for s in sore_throat.sections] == [None, "Treatment"]
        assert "Gargle with warm salt water." in sore_throat.sections[1].paragraphs

    def test_can_load_another_language(self):
        documents = load_medlineplus_xml(TINY_CORPUS, language="Spanish")
        assert [d.title for d in documents] == ["Dolor de garganta"]
