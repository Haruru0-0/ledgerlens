"""Turn gold quotes into character spans of the section text they come from.

Quotes in the question file are written by people, so they may differ from the source
in whitespace, curly versus straight quotes, dashes and case. `locate` compares a
normalised form of both and maps the match back to offsets in the original text.
"""

from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

from ragprobe.questions import Question

SectionText = Callable[[str, str], str | None]
"""Returns the text of `(doc_id, section)`, or None when there is no such section."""

FUZZY_MIN_LENGTH = 40
FUZZY_MIN_RATIO = 0.9

_CHAR_MAP = {
    "‘": "'",
    "’": "'",
    "‛": "'",
    "“": '"',
    "”": '"',
    "„": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "–": "-",
    "—": "-",
    "−": "-",
}


@dataclass(frozen=True)
class Span:
    """Characters `[start, end)` of one section's text."""

    doc_id: str
    section: str
    start: int
    end: int


class EvidenceNotFound(ValueError):
    """Raised when one or more gold quotes cannot be found in their section."""


def _normalise(text: str) -> tuple[str, list[int]]:
    """Return the normalised text and, for each of its characters, the original offset.

    Every normalised character comes from exactly one original character, so offsets
    map back exactly. A whitespace run becomes one space at the run's first character.
    """
    chars: list[str] = []
    offsets: list[int] = []
    for index, char in enumerate(text):
        if char.isspace():
            if chars and chars[-1] == " ":
                continue
            out = " "
        else:
            out = _CHAR_MAP.get(char, char)
            lower = out.lower()
            if len(lower) == 1:
                out = lower
        chars.append(out)
        offsets.append(index)
    return "".join(chars), offsets


def _to_original(offsets: list[int], start: int, end: int) -> tuple[int, int]:
    """Map normalised `[start, end)` (non-empty) to original offsets."""
    return offsets[start], offsets[end - 1] + 1


def _fuzzy(quote: str, text: str) -> tuple[int, int] | None:
    """Find the window of `text` most like `quote`, if it is similar enough.

    The window has the quote's length and is placed so the longest block the two share
    lines up with the same block in the quote.
    """
    matcher = SequenceMatcher(None, quote, text, autojunk=False)
    block = matcher.find_longest_match(0, len(quote), 0, len(text))
    if block.size == 0:
        return None
    start = max(0, block.b - block.a)
    end = min(len(text), start + len(quote))
    start = max(0, end - len(quote))
    # Leading and trailing spaces are not part of the match.
    while start < end and text[start] == " ":
        start += 1
    while end > start and text[end - 1] == " ":
        end -= 1
    if start == end:
        return None
    window = text[start:end]
    if SequenceMatcher(None, quote, window, autojunk=False).ratio() < FUZZY_MIN_RATIO:
        return None
    return start, end


def locate(quote: str, text: str) -> list[tuple[int, int]]:
    """Return every place `quote` occurs in `text`, as `[start, end)` original offsets.

    Matching ignores case and differences in whitespace, quote marks and dashes. All
    non-overlapping exact matches are returned in order. If there are none and the quote
    is at least 40 normalised characters long, one fuzzy match may be returned instead.
    """
    norm_quote, _ = _normalise(quote.strip())
    norm_quote = norm_quote.strip()
    if not norm_quote:
        return []
    norm_text, offsets = _normalise(text)

    spans: list[tuple[int, int]] = []
    position = norm_text.find(norm_quote)
    while position != -1:
        spans.append(_to_original(offsets, position, position + len(norm_quote)))
        position = norm_text.find(norm_quote, position + len(norm_quote))
    if spans or len(norm_quote) < FUZZY_MIN_LENGTH:
        return spans

    match = _fuzzy(norm_quote, norm_text)
    return [_to_original(offsets, *match)] if match else []


def resolve_evidence(
    questions: list[Question], section_text: SectionText
) -> dict[str, list[list[Span]]]:
    """Find the gold spans of every `text` question.

    Returns `{question_id: groups}`, where each group holds every span its passages were
    found at. Other question types are skipped. Raises `EvidenceNotFound` listing every
    quote that could not be found (including quotes whose section does not exist).
    """
    resolved: dict[str, list[list[Span]]] = {}
    failures: list[str] = []
    for question in questions:
        if question.type != "text":
            continue
        groups: list[list[Span]] = []
        for group in question.evidence:
            spans: list[Span] = []
            for passage in group:
                text = section_text(passage.doc_id, passage.section)
                found = locate(passage.quote, text) if text is not None else []
                if not found:
                    failures.append(f"{question.id}: {passage.quote[:40]!r}")
                for start, end in found:
                    span = Span(passage.doc_id, passage.section, start, end)
                    if span not in spans:
                        spans.append(span)
            groups.append(spans)
        resolved[question.id] = groups
    if failures:
        raise EvidenceNotFound(
            f"{len(failures)} quote(s) not found in their section:\n  " + "\n  ".join(failures)
        )
    return resolved
