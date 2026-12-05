"""Pack the paragraphs of a section into overlapping chunks with stable ids."""

import re
from bisect import bisect_left
from collections.abc import Iterator
from uuid import NAMESPACE_URL, uuid5

from ledgerlens.models import Chunk, Section

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_BREAK = re.compile(r"(?<=\.)\s+")

Span = tuple[int, int]  # [start, end) offsets into the section text


def chunk_id(accession: str, item: str, start_char: int, strategy: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{accession}|{item}|{start_char}|{strategy}"))


def chunk_section(
    section: Section,
    max_chars: int = 2000,
    overlap_chars: int = 300,
    strategy: str = "fixed500",
) -> list[Chunk]:
    """Split a section into chunks of at most `max_chars` (2000 chars is about 500 tokens).

    Whole paragraphs are packed together. Each chunk after the first starts by
    repeating up to `overlap_chars` of trailing sentences from the previous one,
    or fewer when more would push it over `max_chars`.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must not be negative")

    units, sentence_starts = _split(section.text, max_chars)
    chunks: list[Chunk] = []
    start = end = -1
    i = 0
    while i < len(units):
        unit_start, unit_end = units[i]
        new_start = unit_start
        if chunks:
            # Earliest sentence of the previous chunk that is within the overlap,
            # leaves room for the next unit and still moves forward.
            earliest = max(end - overlap_chars, unit_end - max_chars, start + 1)
            k = bisect_left(sentence_starts, earliest)
            if k < len(sentence_starts) and sentence_starts[k] < end:
                new_start = sentence_starts[k]
        start = new_start
        while i < len(units) and units[i][1] - start <= max_chars:
            end = units[i][1]
            i += 1
        chunks.append(
            Chunk(
                id=chunk_id(section.accession, section.item, start, strategy),
                accession=section.accession,
                ticker=section.ticker,
                fiscal_year=section.fiscal_year,
                item=section.item,
                title=section.title,
                url=section.url,
                text=section.text[start:end],
                start_char=start,
                end_char=end,
                strategy=strategy,
            )
        )
    return chunks


def _split(text: str, max_chars: int) -> tuple[list[Span], list[int]]:
    """Return the units to pack (each at most `max_chars`) and all sentence starts.

    A unit is a paragraph; a paragraph that is too long becomes its sentences, and
    a sentence that is still too long is hard-cut.
    """
    units: list[Span] = []
    sentence_starts: list[int] = []
    for start, end in _spans(text, _PARAGRAPH_BREAK, 0, len(text)):
        sentences = list(_spans(text, _SENTENCE_BREAK, start, end))
        sentence_starts.extend(s for s, _ in sentences)
        if end - start <= max_chars:
            units.append((start, end))
            continue
        for s, e in sentences:
            for cut in range(s, e, max_chars):
                piece = _trim(text, cut, min(cut + max_chars, e))
                if piece:
                    units.append(piece)
    return units, sentence_starts


def _spans(text: str, separator: re.Pattern[str], start: int, end: int) -> Iterator[Span]:
    """Non-blank spans of `text[start:end]` between matches of `separator`."""
    for match in separator.finditer(text, start, end):
        if span := _trim(text, start, match.start()):
            yield span
        start = match.end()
    if span := _trim(text, start, end):
        yield span


def _trim(text: str, start: int, end: int) -> Span | None:
    """Shrink a span past surrounding whitespace; None if nothing is left."""
    piece = text[start:end]
    stripped = piece.strip()
    if not stripped:
        return None
    start += len(piece) - len(piece.lstrip())
    return start, start + len(stripped)
