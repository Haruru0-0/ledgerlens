"""Pack the paragraphs of a section into overlapping chunks with stable ids."""

import re
from bisect import bisect_left
from collections.abc import Callable, Iterator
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
    fits: Callable[[str], bool] | None = None,
) -> list[Chunk]:
    """Split a section into chunks of at most `max_chars` (2000 chars is about 500 tokens).

    Whole paragraphs are packed together. Each chunk after the first starts by
    repeating up to `overlap_chars` of trailing sentences from the previous one,
    or fewer when more would push it over `max_chars`.

    `fits` says whether the embedding model reads all of a text. If given, every
    chunk satisfies it too: text with many tokens, such as tables, gets shorter chunks.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must not be negative")

    fits = fits or _no_limit
    units, sentence_starts = _split(section.text, max_chars, fits)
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
            while k < len(sentence_starts) and sentence_starts[k] < end:
                if fits(section.text[sentence_starts[k] : unit_end]):
                    new_start = sentence_starts[k]
                    break
                k += 1
        start = new_start
        # The last unit within `max_chars`, then back to the last one that still fits.
        last = i
        while last + 1 < len(units) and units[last + 1][1] - start <= max_chars:
            last += 1
        while last > i and not fits(section.text[start : units[last][1]]):
            last -= 1
        end = units[last][1]
        i = last + 1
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


def _no_limit(text: str) -> bool:
    return True


def _split(text: str, max_chars: int, fits: Callable[[str], bool]) -> tuple[list[Span], list[int]]:
    """Return the units to pack and all sentence starts.

    Each unit is at most `max_chars` and satisfies `fits`. A unit is a paragraph; a
    paragraph that is too big becomes its sentences, and a sentence that is still too
    big is cut.
    """
    units: list[Span] = []
    sentence_starts: list[int] = []
    for start, end in _spans(text, _PARAGRAPH_BREAK, 0, len(text)):
        sentences = list(_spans(text, _SENTENCE_BREAK, start, end))
        sentence_starts.extend(s for s, _ in sentences)
        if end - start <= max_chars and fits(text[start:end]):
            units.append((start, end))
            continue
        for s, e in sentences:
            for cut in range(s, e, max_chars):
                piece = _trim(text, cut, min(cut + max_chars, e))
                if piece:
                    units.extend(_shrink(text, piece, fits))
    return units, sentence_starts


def _shrink(text: str, span: Span, fits: Callable[[str], bool]) -> Iterator[Span]:
    """`span`, halved until each piece fits: between lines if it can be, else words."""
    start, end = span
    if end - start < 2 or fits(text[start:end]):
        yield span
        return
    middle = (start + end) // 2
    cut = middle
    for separator in ("\n", " "):
        found = text.rfind(separator, start + 1, middle + 1)
        if found < 0:
            found = text.find(separator, middle, end - 1)
        if found >= 0:
            cut = found
            break
    for half in (_trim(text, start, cut), _trim(text, cut, end)):
        if half:
            yield from _shrink(text, half, fits)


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
