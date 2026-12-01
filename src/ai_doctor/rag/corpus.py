"""Load MedlinePlus health-topic summaries from NLM's bulk XML file.

Download the file from https://medlineplus.gov/xml.html (``mplus_topics_<date>.xml``).
Only the health-topic summaries are used: NLM states they are in the public domain.
The A.D.A.M. encyclopedia and drug monographs on MedlinePlus are copyrighted and
are not part of this file.

Each ``<health-topic>`` holds its summary as escaped HTML in ``<full-summary>``.
We turn that HTML into sections (an optional heading plus its paragraphs), so the
chunker can keep a heading together with the text under it.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

MEDLINEPLUS_LICENCE = "Public domain (MedlinePlus, U.S. National Library of Medicine)"
MEDLINEPLUS_ATTRIBUTION = "Source: MedlinePlus, National Library of Medicine"

HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Tags that start a new block of text. Inline tags such as <a> and <strong> do not.
BLOCK_TAGS = HEADING_TAGS | {"p", "li", "td", "th", "div", "br"}


@dataclass
class Section:
    """A heading (None for the opening text) and the paragraphs under it."""

    heading: str | None
    paragraphs: list[str] = field(default_factory=list)


@dataclass
class Document:
    """One health topic, ready to be chunked."""

    doc_id: str
    title: str
    url: str
    licence: str
    sections: list[Section]


class _SummaryParser(HTMLParser):
    """Splits summary HTML into sections of plain-text paragraphs."""

    def __init__(self) -> None:
        super().__init__()
        self.sections: list[Section] = [Section(heading=None)]
        self._buffer: list[str] = []
        self._in_heading = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in BLOCK_TAGS:
            self._flush()
            self._in_heading = tag in HEADING_TAGS

    def handle_endtag(self, tag: str) -> None:
        if tag in BLOCK_TAGS:
            self._flush()
            self._in_heading = False

    def handle_data(self, data: str) -> None:
        self._buffer.append(data)

    def close(self) -> None:
        super().close()
        self._flush()

    def _flush(self) -> None:
        text = " ".join("".join(self._buffer).split())  # collapse all whitespace
        self._buffer = []
        if not text:
            return
        if self._in_heading:
            self.sections.append(Section(heading=text))
        else:
            self.sections[-1].paragraphs.append(text)


def parse_summary_html(html: str) -> list[Section]:
    """Turn one ``<full-summary>`` HTML string into non-empty sections."""
    parser = _SummaryParser()
    parser.feed(html)
    parser.close()
    return [section for section in parser.sections if section.paragraphs]


def load_medlineplus_xml(path: Path, *, language: str = "English") -> list[Document]:
    """Read every health topic in ``language`` that has a non-empty summary."""
    root = ET.parse(path).getroot()
    documents: list[Document] = []
    for topic in root.iter("health-topic"):
        if topic.get("language") != language:
            continue
        summary = topic.findtext("full-summary") or ""
        sections = parse_summary_html(summary)
        if not sections:
            continue
        documents.append(
            Document(
                doc_id=f"mplus-{topic.get('id', '')}",
                title=topic.get("title", "").strip(),
                url=topic.get("url", "").strip(),
                licence=MEDLINEPLUS_LICENCE,
                sections=sections,
            )
        )
    return documents
