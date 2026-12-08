import pytest
import ragprobe
from ragprobe.evidence import EvidenceNotFound, Span, locate, resolve_evidence
from ragprobe.metrics import MIN_OVERLAP, is_relevant, score
from ragprobe.questions import Passage, Question

# --- locate ---------------------------------------------------------------------------


def test_locate_ignores_whitespace_quotes_dashes_and_case() -> None:
    text = "x The company’s “supply\n\nchain” — a  risk y"
    spans = locate('The company\'s "supply chain" - a risk', text)
    assert len(spans) == 1
    start, end = spans[0]
    piece = text[start:end]
    assert piece.startswith("The")
    assert piece.endswith("risk")
    assert piece == "The company’s “supply\n\nchain” — a  risk"


def test_locate_is_case_insensitive() -> None:
    text = "Intro. NET SALES INCREASED in fiscal 2024."
    assert locate("net sales increased", text) == [(7, 26)]


def test_locate_returns_every_occurrence_in_order() -> None:
    text = "Revenue grew. Other words here. Revenue  grew. End."
    spans = locate("revenue grew", text)
    assert len(spans) == 2
    assert [text[s:e] for s, e in spans] == ["Revenue grew", "Revenue  grew"]
    assert spans[0][0] < spans[1][0]


def test_locate_handles_nbsp_and_unicode_line_breaks() -> None:
    text = "start Total net sales\u0085rose−sharply end"
    spans = locate("total net sales rose-sharply", text)
    assert len(spans) == 1
    start, end = spans[0]
    assert text[start:end] == "Total net sales\u0085rose−sharply"


def test_locate_treats_unicode_hyphens_as_dashes() -> None:
    # Short quotes (under 40 characters) get no fuzzy fallback, so these must match exactly.
    for hyphen in ("\u2010", "\u2011", "\u2012"):
        text = f"Total long{hyphen}term debt rose."
        spans = locate("long-term debt", text)
        assert spans == [(6, 20)]
        assert text[6:20] == f"long{hyphen}term debt"


def test_locate_strips_the_quote_and_never_includes_trailing_whitespace() -> None:
    text = "a  Operating income rose.   b"
    spans = locate("  Operating income rose.\n", text)
    assert spans == [(3, 25)]
    assert text[3:25] == "Operating income rose."


def test_locate_offsets_map_back_after_expanding_lowercase() -> None:
    # "İ".lower() is two characters; the original character is kept so offsets stay exact.
    text = "İstanbul office; Our Supply chain is global."
    spans = locate("our supply chain", text)
    assert len(spans) == 1
    start, end = spans[0]
    assert text[start:end] == "Our Supply chain"


QUOTE_100 = (
    "Our results depend on the continued demand for cloud services and on our ability "
    "to scale data centers."
)


def test_fuzzy_match_finds_a_quote_with_two_changed_characters() -> None:
    assert len(QUOTE_100) >= 100
    changed = QUOTE_100.replace("demand", "dXmand").replace("scale", "scaYe")
    filler = "Unrelated material about leases and pensions. " * 20
    text = filler + changed + " " + filler
    spans = locate(QUOTE_100, text)
    assert len(spans) == 1
    start, end = spans[0]
    found = text[start:end]
    assert "dXmand" in found
    assert "scaYe" in found
    assert len(found) >= len(QUOTE_100) - 5


def test_unrelated_quote_returns_nothing() -> None:
    text = "Unrelated material about leases and pensions. " * 20
    assert locate(QUOTE_100, text) == []


def test_short_quote_gets_no_fuzzy_fallback() -> None:
    text = "Net sales increased by eight percent."
    assert locate("Net sales increased by nine percent.", text) == []


# --- is_relevant ----------------------------------------------------------------------


def span(start: int, end: int, doc_id: str = "D", section: str = "S") -> Span:
    return Span(doc_id=doc_id, section=section, start=start, end=end)


def test_min_overlap_is_40() -> None:
    assert MIN_OVERLAP == 40


def test_other_doc_or_section_is_not_relevant() -> None:
    gold = span(0, 100)
    assert not is_relevant(span(0, 100, doc_id="OTHER"), gold)
    assert not is_relevant(span(0, 100, section="OTHER"), gold)


def test_overlap_threshold() -> None:
    gold = span(100, 200)
    assert not is_relevant(span(161, 300), gold)  # 39 characters
    assert is_relevant(span(160, 300), gold)  # 40 characters
    assert not is_relevant(span(0, 139), gold)
    assert is_relevant(span(0, 140), gold)


def test_short_gold_span_fully_covered_is_relevant() -> None:
    gold = span(50, 80)
    assert is_relevant(span(0, 200), gold)
    assert not is_relevant(span(0, 79), gold)


def test_no_overlap_is_not_relevant() -> None:
    assert not is_relevant(span(0, 100), span(100, 200))


# --- score ----------------------------------------------------------------------------


def miss(i: int) -> Span:
    return span(10_000 + i * 1000, 10_000 + i * 1000 + 500)


GOLD_A = span(0, 100)
GOLD_B = span(1000, 1100)
GOLD_A_ALT = span(5000, 5100, section="S2")


def ranked(hits: dict[int, Span], length: int = 12) -> list[Span]:
    return [hits.get(rank, miss(rank)) for rank in range(1, length + 1)]


def test_score_recall_and_rr() -> None:
    retrieved = ranked({2: span(0, 60), 7: span(1050, 1200)})
    result = score(retrieved, [[GOLD_A], [GOLD_B]])
    assert result == {"recall@5": 0.5, "recall@10": 1.0, "rr": 0.5}


def test_either_alternative_covers_its_group() -> None:
    groups = [[GOLD_A, GOLD_A_ALT], [GOLD_B]]
    retrieved = ranked({1: span(5000, 5100, section="S2"), 3: GOLD_B})
    assert score(retrieved, groups) == {"recall@5": 1.0, "recall@10": 1.0, "rr": 1.0}


def test_nothing_relevant_scores_zero() -> None:
    result = score(ranked({}), [[GOLD_A], [GOLD_B]])
    assert result == {"recall@5": 0.0, "recall@10": 0.0, "rr": 0.0}


def test_hit_only_at_rank_11_scores_zero() -> None:
    result = score(ranked({11: GOLD_A}), [[GOLD_A]])
    assert result == {"recall@5": 0.0, "recall@10": 0.0, "rr": 0.0}


def test_empty_retrieval_scores_zero() -> None:
    assert score([], [[GOLD_A]]) == {"recall@5": 0.0, "recall@10": 0.0, "rr": 0.0}


def test_zero_groups_raise() -> None:
    with pytest.raises(ValueError):
        score(ranked({}), [])


# --- resolve_evidence -----------------------------------------------------------------

SECTION = (
    "Item 7 text. Research and development expense was $13.6 billion in fiscal 2024. "
    "Some other words. Revenue grew eight percent, driven by strong demand in the cloud "
    "segment. More words. Research and development expense was $13.6 billion in fiscal 2024."
)
GOOD = "Research and development expense was $13.6 billion in fiscal 2024."
GOOD_2 = "Revenue grew eight percent, driven by strong demand in the cloud segment."
BAD = "This sentence about dividends and buybacks is not in the section text at all."


def section_text(doc_id: str, section: str) -> str | None:
    if (doc_id, section) == ("MSFT-2024", "Item 7"):
        return SECTION
    return None


def text_question(qid: str, groups: list[list[Passage]]) -> Question:
    return Question(id=qid, type="text", question="?", answer="a", evidence=groups)


def p(quote: str, section: str = "Item 7") -> Passage:
    return Passage(doc_id="MSFT-2024", section=section, quote=quote)


def test_resolve_evidence_returns_spans_per_group() -> None:
    q = text_question("q1", [[p(GOOD)]])
    q2 = text_question("q2", [[p(GOOD)], [p(GOOD_2)]])
    result = resolve_evidence([q, q2], section_text)
    assert set(result) == {"q1", "q2"}
    # GOOD occurs twice, so its one passage gives two spans in the group.
    assert len(result["q1"]) == 1
    assert len(result["q1"][0]) == 2
    for s in result["q1"][0]:
        assert (s.doc_id, s.section) == ("MSFT-2024", "Item 7")
        assert SECTION[s.start : s.end] == GOOD
    assert len(result["q2"]) == 2
    (only,) = result["q2"][1]
    assert SECTION[only.start : only.end] == GOOD_2


def test_resolve_evidence_group_is_union_of_alternatives() -> None:
    q = text_question("q1", [[p(GOOD), p(GOOD_2)]])
    result = resolve_evidence([q], section_text)
    assert len(result["q1"]) == 1
    assert len(result["q1"][0]) == 3


def test_resolve_evidence_names_every_bad_question() -> None:
    bad_1 = text_question("bad-one", [[p(BAD)]])
    bad_2 = text_question("bad-two", [[p(GOOD)], [p(GOOD_2, section="Item 99")]])
    good = text_question("good", [[p(GOOD)]])
    with pytest.raises(EvidenceNotFound) as info:
        resolve_evidence([bad_1, good, bad_2], section_text)
    message = str(info.value)
    assert "bad-one" in message
    assert "bad-two" in message
    assert BAD[:40] in message
    assert GOOD_2[:40] in message
    assert "good:" not in message
    assert isinstance(info.value, ValueError)


def test_resolve_evidence_skips_non_text_questions() -> None:
    numbers = Question(id="n", type="numbers", question="?", sql="SELECT 1", expected=1.0)
    unanswerable = Question(id="u", type="unanswerable", question="?")
    multi = Question(
        id="m",
        type="multi_step",
        question="?",
        answer="a",
        required_facts=["x", "y"],
        evidence=[[p(BAD)]],
    )
    good = text_question("good", [[p(GOOD_2)]])
    result = resolve_evidence([numbers, unanswerable, multi, good], section_text)
    assert set(result) == {"good"}


def test_package_exports_new_names() -> None:
    for name in (
        "Span",
        "SectionText",
        "EvidenceNotFound",
        "locate",
        "resolve_evidence",
        "MIN_OVERLAP",
        "is_relevant",
        "score",
    ):
        assert name in ragprobe.__all__
        assert hasattr(ragprobe, name)
