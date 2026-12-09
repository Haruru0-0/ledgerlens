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
    """Q1: revenue 394,328,000,000 and 365,817,000,000; S1: a chunk with $383,285
    million; C1: 0.07794, worked out from the two Q1 figures."""
    store = EvidenceStore()
    rows = [[394_328_000_000.0], [365_817_000_000.0]]
    store.add_sql(SQL, SqlResult(columns=["value"], rows=rows, truncated=False))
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


# --- calculations grounded in their cited figures -----------------------------------------


def _aapl_2023() -> EvidenceStore:
    """Q1: Apple FY2023 revenue 383,285,000,000 and FY2022 revenue 394,328,000,000."""
    store = EvidenceStore()
    rows = [["AAPL", 2023, 383_285_000_000.0], ["AAPL", 2022, 394_328_000_000.0]]
    store.add_sql(
        "SELECT ticker, fiscal_year, value FROM facts",
        SqlResult(columns=["ticker", "fiscal_year", "value"], rows=rows, truncated=False),
    )
    return store


def test_calculation_from_invented_numbers_is_removed() -> None:
    store = EvidenceStore()
    store.add_sql(
        "SELECT value FROM facts",
        SqlResult(columns=["value"], rows=[[383_285_000_000.0]], truncated=False),
    )
    store.add_calc("(500-400)/400*100", 25.0)
    checked = _check("Apple's revenue grew 25.0% in fiscal 2023.", ["Q1", "C1"], store)
    assert not checked.supported
    assert checked.problem == "calculation C1 uses figures not in its cited sources: 500, 400"


def test_calculation_from_cited_rows_is_kept() -> None:
    store = _aapl_2023()
    store.add_calc("(383285000000 - 394328000000) / 394328000000 * 100", -2.8004)
    assert _check("Apple's revenue fell 2.8% in fiscal 2023.", ["Q1", "C1"], store).supported


def test_calculation_inputs_rounded_to_billions_are_kept() -> None:
    store = _aapl_2023()
    store.add_calc("(383.3 - 394.3) / 394.3 * 100", -2.7897)
    assert _check("Apple's revenue fell 2.8% in fiscal 2023.", ["Q1", "C1"], store).supported


def test_calculation_inputs_split_across_sources_are_kept() -> None:
    store = _store()  # S1 holds 383,285 (million); Q1 holds 394,328,000,000
    store.add_calc("(383285 - 394328000000 / 1e6) / (394328000000 / 1e6) * 100", -2.8004)
    assert _check("Revenue fell 2.8%.", ["S1", "Q1", "C2"], store).supported


def test_calculation_input_missing_from_cited_sources_is_named() -> None:
    store = _store()  # the 365,817,000,000 figure is in Q1, not in S1
    store.add_calc("(383285 - 365817) / 365817 * 100", 4.775)
    checked = _check("Revenue grew 4.8%.", ["S1", "C2"], store)
    assert not checked.supported
    assert checked.problem == "calculation C2 uses figures not in its cited sources: 365817"


def test_calculation_negative_and_scientific_inputs_are_checked() -> None:
    store = _aapl_2023()
    store.add_calc("-(3.83285e11 - 3.94328e11) / 3.94328e11 * 100", 2.8004)
    assert _check("Revenue fell 2.8%.", ["Q1", "C1"], store).supported
    store.add_calc("-(5e11 - 4e11) / 4e11 * 100", -25.0)
    checked = _check("Revenue grew 25%.", ["Q1", "C2"], store)
    assert not checked.supported
    assert checked.problem is not None
    assert "500000000000" in checked.problem


def test_calculation_percent_input_matches_fraction_source() -> None:
    store = EvidenceStore()
    store.add_sql(
        "SELECT margin, revenue FROM facts",
        SqlResult(columns=["m", "r"], rows=[[0.441, 383_285_000_000.0]], truncated=False),
    )
    store.add_calc("383285000000 * 44.1 / 100", 169_028_685_000.0)
    assert _check("Gross margin was about $169.0 billion.", ["Q1", "C1"], store).supported


def test_calculation_with_made_up_small_numbers_is_removed() -> None:
    store = _aapl_2023()
    store.add_calc("(50 - 40) / 40 * 100", 25.0)
    checked = _check("Revenue grew 25%.", ["Q1", "C1"], store)
    assert not checked.supported
    assert checked.problem == "calculation C1 uses figures not in its cited sources: 50, 40"


def test_calculation_of_only_constants_is_removed() -> None:
    store = _nvda(60_922_000_000.0)
    store.add_calc("(5 - 3) / 3 * 100", 66.67)
    checked = _check("Revenue grew 66.7%.", ["Q1", "C1"], store)
    assert not checked.supported
    assert checked.problem == "calculation C1 uses no figure from its cited sources"


def test_calculation_of_matched_small_constants_only_is_removed() -> None:
    store = EvidenceStore()
    store.add_sql("SELECT v", SqlResult(columns=["v"], rows=[[4.0], [2.0]], truncated=False))
    store.add_calc("(4 - 2) / 2 * 100", 100.0)
    checked = _check("It grew 100%.", ["Q1", "C1"], store)
    assert not checked.supported
    assert checked.problem == (
        "calculation C1 uses no cited figure other than small constants (1-12, 100, 1e3, ...)"
    )


def _nvda(*figures: float) -> EvidenceStore:
    store = EvidenceStore()
    rows = [[f] for f in figures]
    store.add_sql(
        "SELECT value FROM facts", SqlResult(columns=["value"], rows=rows, truncated=False)
    )
    return store


def test_remembered_small_figure_is_not_a_constant() -> None:
    store = _nvda(60_922_000_000.0)  # FY2024 only; FY2023 (27 billion) from memory
    store.add_calc("(60.922 - 27) / 27 * 100", 125.6)
    checked = _check("NVIDIA revenue grew 125.6%.", ["Q1", "C1"], store)
    assert not checked.supported
    assert checked.problem == "calculation C1 uses figures not in its cited sources: 27"


def test_made_up_factor_is_removed() -> None:
    store = _aapl_2023()
    store.add_calc("383.285 * 25 / 100", 95.82)
    checked = _check("Operating income was $95.8 billion.", ["Q1", "C1"], store)
    assert not checked.supported
    assert checked.problem == "calculation C1 uses figures not in its cited sources: 25"


def test_small_whole_figures_from_a_chunk_are_kept() -> None:
    store = EvidenceStore()
    text = "Revenue was $61 billion, up from $27 billion. Gross margin was 46% in 2024 compared to 43% in 2023."
    chunk = Chunk(
        id="n1",
        accession="0001045810-24-000029",
        ticker="NVDA",
        fiscal_year=2024,
        item="7",
        title=TITLE,
        url=URL,
        text=text,
        start_char=0,
        end_char=len(text),
        strategy="section",
    )
    store.add_chunk(SearchHit(chunk=chunk, score=0.9), "NVIDIA")
    store.add_calc("(61 - 27) / 27 * 100", 125.93)
    store.add_calc("46 - 43", 3.0)
    assert _check("Revenue grew 125.9%.", ["S1", "C1"], store).supported
    assert _check("Gross margin rose 3 points, to 46%.", ["S1", "C2"], store).supported


def test_small_whole_figures_rounded_from_sql_are_kept() -> None:
    store = _nvda(60_922_000_000.0, 26_974_000_000.0)
    store.add_calc("(61 - 27) / 27 * 100", 125.93)
    assert _check("NVIDIA revenue grew 125.9%.", ["Q1", "C1"], store).supported


def test_cagr_expression_is_kept() -> None:
    store = EvidenceStore()
    rows = [[383_285.0], [274_515.0]]
    store.add_sql("SELECT v", SqlResult(columns=["v"], rows=rows, truncated=False))
    store.add_calc("((383285/274515)**(1/3) - 1)*100", 11.77)
    assert _check("Revenue grew 11.8% a year.", ["Q1", "C1"], store).supported


@pytest.mark.parametrize("unit", ["100", "1e3", "1e6", "1e9", "1e12", "1000000", "2", "12"])
def test_unit_constants_need_no_source(unit: str) -> None:
    store = _aapl_2023()
    value = 383_285_000_000.0 / float(unit)
    store.add_calc(f"383285000000 / {unit}", value)
    assert _check("Revenue was $383.3 billion.", ["Q1", "C1"], store).supported


@pytest.mark.parametrize("constant", ["101", "1.5", "0.25", "1e4", "13", "25", "50"])
def test_other_constants_need_a_source(constant: str) -> None:
    store = _aapl_2023()
    store.add_calc(f"383285000000 * {constant}", 383_285_000_000.0 * float(constant))
    checked = _check("Revenue was $383.3 billion.", ["Q1", "C1"], store)
    assert not checked.supported


def test_chained_calculation_with_grounded_inputs_is_kept() -> None:
    store = _aapl_2023()
    store.add_calc("383285000000 - 394328000000", -11_043_000_000.0)
    store.add_calc("11043000000 / 394328000000 * 100", 2.8004)
    assert _check("Revenue fell 2.8%.", ["Q1", "C1", "C2"], store).supported


def test_chained_calculation_needs_its_input_calculation_cited() -> None:
    store = _aapl_2023()
    store.add_calc("383285000000 - 394328000000", -11_043_000_000.0)
    store.add_calc("11043000000 / 394328000000 * 100", 2.8004)
    checked = _check("Revenue fell 2.8%.", ["Q1", "C2"], store)
    assert not checked.supported
    assert checked.problem == "calculation C2 uses figures not in its cited sources: 11043000000"


def test_chained_calculation_on_an_ungrounded_one_is_removed() -> None:
    store = _aapl_2023()
    store.add_calc("500 - 400", 100.0)
    store.add_calc("383285000000 / 100", 3_832_850_000.0)
    checked = _check("A figure of $3.8 billion.", ["Q1", "C1", "C2"], store)
    assert not checked.supported
    assert checked.problem == "calculation C1 uses figures not in its cited sources: 500, 400"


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


@pytest.mark.parametrize(
    "figure", ["5bn", "5BN", "5B", "5 bn", "5m", "5M", "5k", "5T", "5 billion"]
)
def test_small_number_with_short_scale_is_checked(figure: str) -> None:
    checked = _check(f"Revenue of {figure} in fiscal 2022.", ["Q1"])
    assert not checked.supported
    assert checked.problem == "not found in its cited sources: 5"


@pytest.mark.parametrize("figure", ["5bn", "5B", "5 billion"])
def test_small_number_with_short_scale_matches(figure: str) -> None:
    store = EvidenceStore()
    store.add_sql("SELECT v", SqlResult(columns=["v"], rows=[[5_000_000_000.0]], truncated=False))
    assert _check(f"Revenue of {figure}.", ["Q1"], store).supported


def test_item_and_part_letters_are_not_scales() -> None:
    assert _check("Item 1B lists no unresolved staff comments.", ["S1"]).supported
    assert _check("Part 2 B of the report.", ["S1"]).supported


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
