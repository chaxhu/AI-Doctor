"""Split documents into overlapping chunks that fit the embedding model.

How it works:

1. Break each document into sentences, remembering where each paragraph and
   each heading section starts. A section's heading is glued to its first
   sentence, so a heading never ends up in a different chunk from its text.
2. Pack sentences into a chunk until the next one would not fit.
3. Start the next chunk with the last few sentences of the previous one (the
   overlap), unless the new chunk starts a new heading section.

Why about 350 tokens with 50 of overlap: MedlinePlus summaries are short (the
median English topic is about 190 words), so most topics become one or two
chunks and a chunk rarely mixes two subjects. 350 tokens stays well under the
512-token input limit of bge-small, so nothing is silently truncated when it is
embedded. The overlap means a fact that straddles a boundary still appears whole
in at least one chunk.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from ai_doctor.rag.base import Chunk
from ai_doctor.rag.corpus import Document

TokenCounter = Callable[[str], int]

# A sentence ends at . ! or ? followed by whitespace and then a capital letter,
# digit, quote or bracket. Simple, and good enough for plain health text.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def count_words(text: str) -> int:
    """A tokenizer-free stand-in for token counts, used by tests."""
    return len(text.split())


@dataclass
class _Sentence:
    text: str
    tokens: int
    starts_paragraph: bool
    starts_section: bool


def chunk_document(
    document: Document,
    *,
    max_tokens: int,
    overlap_tokens: int,
    count_tokens: TokenCounter,
) -> list[Chunk]:
    """Split one document into chunks of at most ``max_tokens`` tokens each.

    Every chunk starts with the document title, because a passage such as
    "Treatment includes rest and fluids" is unsearchable without knowing which
    condition it is about.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must be at least 0 and smaller than max_tokens.")

    title_line = f"{document.title}\n\n"
    budget = max_tokens - count_tokens(title_line)
    if budget <= 0:
        raise ValueError(f"The title of {document.doc_id} alone exceeds max_tokens.")

    sentences = _split_into_sentences(document, budget, count_tokens)
    groups = _pack_sentences(sentences, budget, overlap_tokens)
    return [
        Chunk(
            chunk_id=f"{document.doc_id}-{index}",
            doc_id=document.doc_id,
            title=document.title,
            url=document.url,
            licence=document.licence,
            text=title_line + _join_sentences(group),
        )
        for index, group in enumerate(groups)
    ]


def chunk_documents(
    documents: list[Document],
    *,
    max_tokens: int,
    overlap_tokens: int,
    count_tokens: TokenCounter,
) -> list[Chunk]:
    """Chunk every document, keeping document order."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                count_tokens=count_tokens,
            )
        )
    return chunks


def _split_into_sentences(
    document: Document, budget: int, count_tokens: TokenCounter
) -> list[_Sentence]:
    """Flatten a document into sentences, marking paragraph and section starts."""
    sentences: list[_Sentence] = []
    for section in document.sections:
        for paragraph_index, paragraph in enumerate(section.paragraphs):
            pieces = SENTENCE_BOUNDARY.split(paragraph)
            if section.heading and paragraph_index == 0:
                pieces[0] = f"{section.heading}\n{pieces[0]}"
            for piece_index, piece in enumerate(pieces):
                for part_index, part in enumerate(_fit_to_budget(piece, budget, count_tokens)):
                    is_first = piece_index == 0 and part_index == 0
                    sentences.append(
                        _Sentence(
                            text=part,
                            tokens=count_tokens(part),
                            starts_paragraph=is_first,
                            starts_section=is_first and paragraph_index == 0,
                        )
                    )
    return sentences


def _fit_to_budget(sentence: str, budget: int, count_tokens: TokenCounter) -> list[str]:
    """Return the sentence unchanged, or cut it into word windows if it is too long.

    This only happens for unusually long sentences, such as a run-on list. It is
    the last resort, because cutting mid-sentence can separate related words.
    """
    if count_tokens(sentence) <= budget:
        return [sentence]
    parts: list[str] = []
    window: list[str] = []
    for word in sentence.split():
        if window and count_tokens(" ".join([*window, word])) > budget:
            parts.append(" ".join(window))
            window = []
        window.append(word)
    if window:
        parts.append(" ".join(window))
    return parts


def _pack_sentences(
    sentences: list[_Sentence], budget: int, overlap_tokens: int
) -> list[list[_Sentence]]:
    """Group sentences into chunks of at most ``budget`` tokens, with overlap."""
    groups: list[list[_Sentence]] = []
    current: list[_Sentence] = []
    for sentence in sentences:
        if current and _should_start_new_chunk(current, sentence, budget):
            groups.append(current)
            # No overlap across a heading: the previous section is a different subject.
            current = [] if sentence.starts_section else _overlap_tail(current, overlap_tokens)
            if _total_tokens(current) + sentence.tokens > budget:
                current = []
        current.append(sentence)
    if current:
        groups.append(current)
    return groups


def _should_start_new_chunk(current: list[_Sentence], sentence: _Sentence, budget: int) -> bool:
    """Close the chunk when the sentence would overflow it.

    Also close it at a new heading once the chunk is at least half full, so that
    chunks tend to line up with sections without leaving lots of tiny chunks.
    """
    used = _total_tokens(current)
    if used + sentence.tokens > budget:
        return True
    return sentence.starts_section and used >= budget // 2


def _overlap_tail(group: list[_Sentence], overlap_tokens: int) -> list[_Sentence]:
    """The trailing sentences of ``group`` that fit within ``overlap_tokens``."""
    tail: list[_Sentence] = []
    used = 0
    for sentence in reversed(group):
        if used + sentence.tokens > overlap_tokens:
            break
        tail.insert(0, sentence)
        used += sentence.tokens
    return tail


def _total_tokens(group: list[_Sentence]) -> int:
    return sum(sentence.tokens for sentence in group)


def _join_sentences(group: list[_Sentence]) -> str:
    """Rebuild readable text: paragraphs separated by a blank line, sentences by a space."""
    text = ""
    for index, sentence in enumerate(group):
        if index > 0:
            text += "\n\n" if sentence.starts_paragraph else " "
        text += sentence.text
    return text
