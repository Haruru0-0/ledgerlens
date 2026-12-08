import pytest

from ledgerlens.agent.answer import (
    NO_EVIDENCE,
    CheckedClaim,
    Claim,
    SubmittedAnswer,
    check_claims,
    check_gaps,
    render,
)
from ledgerlens.agent.evidence import EvidenceStore
from ledgerlens.agent.sql import SqlResult
from ledgerlens.models import Chunk, SearchHit

SQL = "SELECT value FROM facts WHERE ticker = 'AAPL' AND fiscal_year = 2022"
URL = "https://www.sec.gov/Archives/edgar/data/320193/aapl-20230930.htm"
TITLE = "Management's Discussion and Analysis"


def _store() -> EvidenceStore:
    """Q1: revenue 394,328,000,000; S1: a chunk with $383,285 million; C1: 0.07794."""
    store = EvidenceStore()
    store.add_sql(SQL, SqlResult(columns=["value"], rows=[[394_328_000_000.0]], truncated=False))
    text = "Total net sales of $383,285 million decreased 3% or $11.0 billion during 2023."
    chunk = Chunk(
        id="c1",
        accession="0000320193-23-000106",
        ticker="AAPL",
        fiscal_year=2023,
        item="7",
        title=TITLE,
        url=URL,
        text=text,
        start_char=0,
        end_char=len(text),
        strategy="section",
    )
    store.add_chunk(SearchHit(chunk=chunk, score=0.9), "Apple")
    store.add_calc("(394328000000 - 365817000000) / 365817000000", 0.07794)
    return store


def _check(text: str, sources: list[str], store: EvidenceStore | None = None) -> CheckedClaim:
    answer = SubmittedAnswer(claims=[Claim(text=text, sources=sources)])
    [checked] = check_claims(answer, store or _store())
    return checked


# --- check_claims ---------------------------------------------------------------------


def test_sql_figure_rounded_to_billions_is_supported() -> None:
    checked = _check("Apple's revenue was $394.3 billion in fiscal 2022.", ["Q1"])
    assert checked.supported
    assert checked.problem is None


def test_number_not_in_sources_is_unsupported() -> None:
    checked = _check("Apple's revenue was $400 billion in fiscal 2022.", ["Q1"])
    assert not checked.supported
    assert checked.problem is not None
    assert "400" in checked.problem


def test_calculation_alone_is_not_enough() -> None:
    checked = _check("Revenue grew 7.8%.", ["C1"])
    assert not checked.supported
    assert checked.problem is not None
    assert "calculation" in checked.problem


def test_calculation_with_its_figures_is_supported() -> None:
    assert _check("Revenue grew 7.8%.", ["C1", "Q1"]).supported


def test_unknown_ids_dropped_and_markers_stripped() -> None:
    checked = _check("Net sales were $383.3 billion [S1].", ["S1", "S9"])
    assert checked.supported
    assert checked.sources == ["S1"]
    assert checked.text == "Net sales were $383.3 billion."


def test_claim_without_checked_numbers_is_supported() -> None:
    assert _check("In fiscal 2023, Item 7 describes three segments.", ["S1"]).supported


def test_claim_with_only_unknown_sources_is_unsupported() -> None:
    checked = _check("Net sales were $383.3 billion.", ["S9"])
    assert not checked.supported
    assert checked.sources == []
    assert checked.problem is not None


def test_duplicate_ids_kept_once() -> None:
    assert _check("Revenue was $394.3 billion.", ["Q1", "Q1", "S1", "Q1"]).sources == ["Q1", "S1"]


def test_negative_claim_matches_parenthesised_source() -> None:
    store = _store()
    store.add_sql("SELECT change", SqlResult(columns=["c"], rows=[[-3.2]], truncated=False))
    assert _check("Sales changed by -3.2%.", ["Q2"], store).supported


def test_percent_written_in_chunk_matches() -> None:
    assert _check("Net sales decreased 3% in 2023.", ["S1"]).supported


def test_small_number_with_scale_word_is_checked() -> None:
    checked = _check("Revenue was 5 billion.", ["Q1"])
    assert not checked.supported


def test_empty_claims_list() -> None:
    assert check_claims(SubmittedAnswer(claims=[]), _store()) == []


@pytest.mark.parametrize(
    ("value", "claim", "supported"),
    [
        (0.07794, "7.8%", True),
        (0.07794, "7.79%", True),
        (0.07794, "7.7%", False),
        (394_328_000_000.0, "$394.3 billion", True),
        (394_328_000_000.0, "$394 billion", True),
        (394_328_000_000.0, "$394.33 billion", True),
        (394_328_000_000.0, "$394,328 million", True),
        (394_328_000_000.0, "$394.4 billion", False),
        (0.125, "12.5%", True),
        (2.5, "$2.5", True),
    ],
)
def test_scale_matching(value: float, claim: str, supported: bool) -> None:
    store = EvidenceStore()
    store.add_sql("SELECT v", SqlResult(columns=["v"], rows=[[value]], truncated=False))
    assert _check(f"The figure was {claim}.", ["Q1"], store).supported is supported


# --- check_gaps -----------------------------------------------------------------------


def test_gaps_with_figures_are_dropped() -> None:
    gaps = ["Amazon does not report R&D expense for 2023.", "Revenue was 5 billion."]
    assert check_gaps(gaps) == ["Amazon does not report R&D expense for 2023."]


# --- render ---------------------------------------------------------------------------


def test_render_numbers_sources_by_first_use() -> None:
    store = _store()
    claims = [
        CheckedClaim(text="Net sales were $383.3 billion.", sources=["S1"], supported=True),
        CheckedClaim(text="Revenue was $400 billion.", sources=["S1"], supported=False),
        CheckedClaim(
            text="Revenue grew 7.8% to $394.3 billion.", sources=["C1", "Q1", "S1"], supported=True
        ),
    ]
    text, sources = render(claims, ["R&D is not reported."], store)
    assert [s.id for s in sources] == ["S1", "C1", "Q1"]
    assert text == (
        "Net sales were $383.3 billion. [1] Revenue grew 7.8% to $394.3 billion. [2] [3] [1]\n"
        "\n"
        "Sources:\n"
        f"[1] Apple FY2023, Item 7 ({TITLE}): {URL}\n"
        "[2] Calculation: (394328000000 - 365817000000) / 365817000000 = 0.07794\n"
        f"[3] Financial figures (SEC XBRL, DuckDB): {SQL}\n"
        "\n"
        "R&D is not reported."
    )
    assert "$400" not in text


def test_render_nothing_supported_gives_gaps() -> None:
    claims = [CheckedClaim(text="Revenue was $400 billion.", sources=["Q1"], supported=False)]
    text, sources = render(claims, ["R&D is not reported."], _store())
    assert text == "R&D is not reported."
    assert sources == []


def test_render_nothing_at_all_gives_no_evidence() -> None:
    assert render([], [], _store()) == (NO_EVIDENCE, [])
