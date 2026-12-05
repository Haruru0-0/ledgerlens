import re
from itertools import pairwise
from uuid import NAMESPACE_URL, uuid5

import pytest

from ledgerlens.chunking import chunk_id, chunk_section
from ledgerlens.models import Chunk, Section


def make_section(text: str) -> Section:
    return Section(
        accession="0000320193-24-000123",
        ticker="AAPL",
        fiscal_year=2024,
        item="1A",
        title="Risk Factors",
        text=text,
        url="https://example.com/10k.htm",
    )


@pytest.fixture
def section_5000_chars() -> Section:
    paragraphs = [
        f"Paragraph {n:02d} opens here. " + "Revenue may fluctuate over time. " * 5 + "End."
        for n in range(25)
    ]
    return make_section("\n\n".join(paragraphs))


def assert_invariants(section: Section, chunks: list[Chunk], max_chars: int) -> None:
    for c in chunks:
        assert 0 < len(c.text) <= max_chars
        assert c.text.strip()
        assert c.text == section.text[c.start_char : c.end_char]
    for a, b in pairwise(chunks):
        assert a.start_char < b.start_char
        assert a.end_char < b.end_char
    assert len({c.id for c in chunks}) == len(chunks)
    covered = set()
    for c in chunks:
        covered.update(range(c.start_char, c.end_char))
    assert all(i in covered for i, ch in enumerate(section.text) if not ch.isspace())


def test_chunks_respect_size_and_offsets(section_5000_chars):
    chunks = chunk_section(section_5000_chars)
    assert len(chunks) >= 3
    for c in chunks:
        assert len(c.text) <= 2000
        assert c.text == section_5000_chars.text[c.start_char : c.end_char]
    assert chunks[0].start_char == 0 and chunks[-1].end_char == len(section_5000_chars.text)
    assert_invariants(section_5000_chars, chunks, 2000)


def test_consecutive_chunks_overlap(section_5000_chars):
    a, b = chunk_section(section_5000_chars)[:2]
    assert b.start_char < a.end_char <= b.start_char + 300 + 2000
    assert a.end_char - b.start_char <= 300


def test_ids_are_stable_and_unique(section_5000_chars):
    ids1 = [c.id for c in chunk_section(section_5000_chars)]
    ids2 = [c.id for c in chunk_section(section_5000_chars)]
    assert ids1 == ids2 and len(set(ids1)) == len(ids1)


def test_chunk_id_formula():
    expected = str(uuid5(NAMESPACE_URL, "acc|7|42|fixed500"))
    assert chunk_id("acc", "7", 42, "fixed500") == expected


def test_chunk_carries_section_metadata_and_strategy():
    section = make_section("One short paragraph.")
    [c] = chunk_section(section, strategy="other")
    assert c == Chunk(
        id=chunk_id(section.accession, section.item, 0, "other"),
        accession=section.accession,
        ticker="AAPL",
        fiscal_year=2024,
        item="1A",
        title="Risk Factors",
        url=section.url,
        text="One short paragraph.",
        start_char=0,
        end_char=20,
        strategy="other",
    )


def test_giant_paragraph_is_split():
    s = make_section("Word. " * 1000)  # one 6000-char paragraph
    chunks = chunk_section(s)
    assert all(len(c.text) <= 2000 for c in chunks)
    assert all(c.text.startswith("Word.") and c.text.endswith("Word.") for c in chunks)
    assert chunks[1].start_char < chunks[0].end_char
    assert_invariants(s, chunks, 2000)


def test_paragraphs_are_kept_whole():
    s = make_section("\n\n".join(["a" * 40, "b" * 40, "c" * 40]))
    chunks = chunk_section(s, max_chars=90, overlap_chars=0)
    assert [c.text for c in chunks] == ["a" * 40 + "\n\n" + "b" * 40, "c" * 40]


def test_overlap_repeats_trailing_sentences_of_a_long_paragraph():
    first = "Alpha sentence is here. " * 8 + "Tail one. Tail two."
    s = make_section(first + "\n\n" + "z" * 100)
    a, b = chunk_section(s, max_chars=220, overlap_chars=25)[:2]
    assert a.text == first
    assert b.text == "Tail one. Tail two.\n\n" + "z" * 100


def test_overlap_is_dropped_when_it_would_exceed_max_chars():
    s = make_section("Aaaa. " * 10 + "\n\n" + "z" * 100)
    chunks = chunk_section(s, max_chars=100, overlap_chars=50)
    assert chunks[-1].text == "z" * 100
    assert_invariants(s, chunks, 100)


def test_overlap_is_trimmed_to_fit_max_chars():
    s = make_section("Aaaa. " * 10 + "\n\n" + "z" * 80)
    chunks = chunk_section(s, max_chars=100, overlap_chars=50)
    assert chunks[-1].text == "Aaaa. Aaaa. Aaaa. \n\n" + "z" * 80
    assert_invariants(s, chunks, 100)


def test_paragraph_without_sentence_ends_is_hard_cut():
    s = make_section("x" * 5000)
    chunks = chunk_section(s)
    assert [(c.start_char, c.end_char) for c in chunks] == [(0, 2000), (2000, 4000), (4000, 5000)]
    assert_invariants(s, chunks, 2000)


@pytest.mark.parametrize("text", ["", " ", "\n\n\n", " \t\n \n\n  "])
def test_empty_or_blank_text_gives_no_chunks(text):
    assert chunk_section(make_section(text)) == []


def test_surrounding_whitespace_is_not_chunked():
    [c] = chunk_section(make_section("\n\n  Body text. \n\n"))
    assert c.text == "Body text." and c.start_char == 4


@pytest.mark.parametrize("overlap", [0, 50, 100, 5000])
def test_any_overlap_terminates_and_keeps_invariants(overlap):
    text = (
        "Short one. Another.\n\n"
        + "y" * 350
        + "\n \t\n"
        + "Many words here. " * 40
        + "x"
        + " " * 400
        + "y.\n\n\n\n"
        + "Line ends.\nNext line.\r\n\r\nLast"
    )
    s = make_section(text)
    chunks = chunk_section(s, max_chars=100, overlap_chars=overlap)
    assert_invariants(s, chunks, 100)


def test_tiny_max_chars():
    s = make_section("Ab. Cd.\n\nEf")
    assert_invariants(s, chunk_section(s, max_chars=1, overlap_chars=10), 1)


@pytest.mark.parametrize(("max_chars", "overlap"), [(0, 0), (-1, 0), (10, -1)])
def test_invalid_sizes_are_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_section(make_section("text"), max_chars=max_chars, overlap_chars=overlap)


def test_large_section_is_chunked():
    s = make_section(("Sentence number one. " * 30 + "\n\n") * 500 + "q" * 100_000)
    chunks = chunk_section(s)
    assert all(c.text == s.text[c.start_char : c.end_char] for c in chunks)
    assert all(len(c.text) <= 2000 for c in chunks)
    assert chunks[-1].end_char == len(s.text)


def within(limit: int):
    """A model limit of `limit` tokens, where every digit and every word is a token."""
    return lambda text: len(re.findall(r"\d|[^\d\s]+", text)) <= limit


TABLE = "\n".join(f"Row {n:03d} | 123456789 | 987654321" for n in range(60))


def test_a_loose_token_limit_changes_nothing(section_5000_chars):
    assert chunk_section(section_5000_chars, fits=within(10_000)) == chunk_section(
        section_5000_chars
    )


def test_every_chunk_fits_the_token_limit(section_5000_chars):
    fits = within(120)
    chunks = chunk_section(section_5000_chars, fits=fits)
    assert all(fits(c.text) for c in chunks)
    assert len(chunks) > len(chunk_section(section_5000_chars))
    assert_invariants(section_5000_chars, chunks, 2000)


def test_a_dense_table_without_sentences_is_cut_between_lines():
    section = make_section(f"The table.\n\n{TABLE}\n\nAfter the table.")
    fits = within(100)
    chunks = chunk_section(section, fits=fits)
    assert all(fits(c.text) for c in chunks)
    assert_invariants(section, chunks, 2000)
    for c in chunks:  # whole rows
        assert c.end_char == len(section.text) or section.text[c.end_char] == "\n"


def test_text_without_any_space_is_cut_to_fit():
    section = make_section("7" * 1000)
    fits = within(64)
    chunks = chunk_section(section, fits=fits)
    assert all(fits(c.text) for c in chunks)
    assert_invariants(section, chunks, 2000)


def test_overlap_is_shortened_to_fit_the_token_limit():
    sentence = "Sales rose in every region this year."  # 7 tokens
    text = " ".join([sentence] * 4) + "\n\n" + " ".join([sentence] * 3)
    chunks = chunk_section(make_section(text), fits=within(30))
    assert [len(c.text.split(".")) - 1 for c in chunks] == [4, 4]  # one repeated, not four
