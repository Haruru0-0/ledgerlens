import warnings
from datetime import date
from pathlib import Path

import pytest

from ledgerlens.models import FilingRecord
from ledgerlens.sec.sections import html_to_text, split_10k

FIXTURE = Path(__file__).parents[1] / "fixtures" / "mini_10k.html"
BODY = "This sentence is filler body text for a section of the filing. " * 5


@pytest.fixture
def record():
    return FilingRecord(
        ticker="AAPL",
        company="Apple Inc.",
        cik="320193",
        fiscal_year=2024,
        period_end=date(2024, 9, 28),
        accession="0000320193-24-000001",
        url="https://example.test/2024",
        html_path="raw/AAPL/2024_0000320193-24-000001.html",
    )


def test_split_finds_body_sections_not_toc(record):
    secs = split_10k(FIXTURE.read_text(encoding="utf-8"), record)
    assert [s.item for s in secs] == ["1", "1A", "7"]
    assert "MARKER-RISK" in secs[1].text and "MARKER-BUSINESS" not in secs[1].text
    assert secs[1].title.lower().startswith("risk factors")
    assert all(
        s.accession == record.accession and s.fiscal_year == record.fiscal_year for s in secs
    )
    assert all(s.ticker == record.ticker and s.url == record.url for s in secs)


def test_table_cells_become_pipe_rows(record):
    mda = split_10k(FIXTURE.read_text(encoding="utf-8"), record)[2]
    assert "Revenue | 100 | 120" in mda.text
    assert "2023 | 2024" in mda.text


def test_cross_reference_inside_a_paragraph_does_not_start_a_section(record):
    secs = split_10k(FIXTURE.read_text(encoding="utf-8"), record)
    assert "see Item 7 of this report" in secs[1].text
    assert "Cybersecurity incidents" in secs[1].text


def test_html_to_text_handles_nbsp():
    assert "Item 1A" in html_to_text("<p>Item&nbsp;1A</p>")


def test_html_to_text_drops_script_style_and_ix_header():
    html = (
        "<html><head><style>.x{}</style><script>var a;</script></head><body>"
        "<div style='display:none'><ix:header><ix:hidden>0000320193</ix:hidden></ix:header></div>"
        "<!-- note --><p>Visible</p></body></html>"
    )
    assert html_to_text(html) == "Visible"


def test_html_to_text_breaks_lines_only_at_block_elements():
    html = "<body>lead<div>one <b>two</b>\n<i>three</i><br>four</div><ul><li>five</li></ul></body>"
    assert [line for line in html_to_text(html).split("\n") if line] == [
        "lead",
        "one two three",
        "four",
        "five",
    ]


def test_html_to_text_keeps_nested_table_rows_apart():
    html = (
        "<table><tr><td><table><tr><td>a</td><td>1</td></tr><tr><td>b</td><td>2</td></tr>"
        "</table></td><td>side</td></tr></table>"
    )
    assert [line for line in html_to_text(html).split("\n") if line] == ["a | 1", "b | 2", "side"]


def test_inline_xbrl_document_parses_without_warnings():
    html = '<?xml version="1.0" encoding="utf-8"?><html><body><p>Text</p></body></html>'
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert html_to_text(html) == "Text"


@pytest.mark.parametrize(
    "heading",
    [
        "<p>ITEM 1A. RISK FACTORS</p>",
        "<p>Item 1A: Risk Factors</p>",
        "<p>Item&nbsp;1A. Risk Factors</p>",
        "<p>Item 1A\u2014Risk Factors</p>",
        "<p>Item 1A. \u2013 Risk Factors</p>",
        "<div><span>Item</span><span> 1A.</span><span> Risk Factors</span></div>",
        "<div><span>I</span><span>tem\n1A.</span> <font>Risk Factors</font></div>",
        "<table><tr><td><div>Item 1A.</div></td><td><div>Risk Factors</div></td></tr></table>",
    ],
)
def test_heading_variants(record, heading):
    (section,) = split_10k(f"<body>{heading}<p>{BODY}</p></body>", record)
    assert section.item == "1A"
    assert section.title.lower() == "risk factors"
    assert section.text == BODY.strip()


def test_two_digit_items_are_not_read_as_item_1(record):
    html = f"<p>Item 10. Directors</p><p>{BODY}</p><p>Item 15. Exhibits</p><p>{BODY}</p>"
    assert [(s.item, s.title) for s in split_10k(html, record)] == [
        ("10", "Directors"),
        ("15", "Exhibits"),
    ]


def test_bare_heading_gets_default_title(record):
    html = f"<p>Item 1A.</p><p>{BODY}</p><p>ITEM 7</p><p>{BODY}</p>"
    assert [s.title for s in split_10k(html, record)] == [
        "Risk Factors",
        "Management's Discussion and Analysis",
    ]


def test_short_sections_are_dropped(record):
    html = f"<p>Item 1B. Unresolved Staff Comments</p><p>None.</p><p>Item 2. P</p><p>{BODY}</p>"
    assert [s.item for s in split_10k(html, record)] == ["2"]


def test_sections_are_in_document_order(record):
    html = f"<p>Item 8. Statements</p><p>{BODY}</p><p>Item 7A. Market Risk</p><p>{BODY}</p>"
    assert [s.item for s in split_10k(html, record)] == ["8", "7A"]


def test_document_without_headings_has_no_sections(record):
    assert split_10k(f"<p>{BODY}</p>", record) == []


def _page(item_heading: str, marker: str, part: str = "PART I") -> str:
    return f"<div>{part}</div><div>{item_heading}</div><p>{marker} {BODY}</p>"


def test_running_page_headers_are_merged_into_one_section(record):
    html = (
        _page("Item 1A", "PAGE-ONE")
        + _page("ITEM 1A. RISK FACTORS", "PAGE-TWO")
        + _page("Item 1A", "PAGE-THREE")
        + _page("Item 2. Properties", "PROPS", part="PART II")
    )
    risk, props = split_10k(html, record)
    assert (risk.item, risk.title, props.item) == ("1A", "RISK FACTORS", "2")
    assert all(marker in risk.text for marker in ("PAGE-ONE", "PAGE-TWO", "PAGE-THREE"))
    assert "PART" not in risk.text


@pytest.mark.parametrize(
    "reference",
    [
        "Item 1A of this Form 10-K under the heading Risk Factors.",
        "Item 1A, Risk Factors, describes these matters.",
        "Item 1A; see also the notes.",
        "Item 1A in Part I discusses these matters.",
    ],
)
def test_cross_reference_at_block_start_does_not_start_a_section(record, reference):
    html = (
        f"<p>Item 1A. Risk Factors</p><p>RISK {BODY}</p>"
        f"<p>Item 7. Discussion</p><p>BEFORE {BODY}</p><p>{reference}</p><p>AFTER {BODY * 3}</p>"
    )
    risk, mda = split_10k(html, record)
    assert (risk.item, mda.item) == ("1A", "7")
    assert risk.text.startswith("RISK") and "AFTER" not in risk.text
    assert reference in mda.text and "AFTER" in mda.text


def _toc(*items: str) -> str:
    rows = "".join(f"<tr><td>Item {item}. Entry</td><td>90</td></tr>" for item in items)
    return f"<table>{rows}</table>"


def test_last_toc_entry_does_not_win_over_a_tiny_final_item(record):
    html = (
        _toc("1", "1A", "7", "16")
        + f"<p>Forward-looking statements. {BODY * 4}</p>"
        + f"<p>Item 1. Business</p><p>{BODY}</p><p>Item 1A. Risk Factors</p><p>{BODY}</p>"
        + f"<p>Item 7. Discussion</p><p>{BODY}</p><p>Item 16. Form 10-K Summary</p><p>None.</p>"
    )
    assert [s.item for s in split_10k(html, record)] == ["1", "1A", "7"]


def test_short_body_items_do_not_hide_the_long_item_after_them(record):
    html = "".join(f"<p>Item {i}. Entry</p><p>None.</p>" for i in ("1B", "2", "3", "4"))
    html += f"<p>Item 5. Market</p><p>{BODY}</p>"
    assert [s.item for s in split_10k(html, record)] == ["5"]


def test_toc_page_headers_and_cross_references_together(record):
    html = (
        _toc("1", "1A", "7", "16")
        + f"<p>Cover and front matter. {BODY * 8}</p>"
        + _page("Item 1. Business", "BUS-ONE")
        + _page("Item 1", "BUS-TWO")
        + _page("Item 1A. Risk Factors", "RISK-ONE")
        + _page("Item 1A", "RISK-TWO")
        + _page("Item 7. Discussion", "MDA-ONE", part="PART II")
        + "<p>Item 1A of this Form 10-K under the heading Risk Factors.</p>"
        + _page("Item 7", "MDA-TWO", part="PART II")
        + "<div>PART IV</div><p>Item 16. Form 10-K Summary</p><p>None.</p>"
    )
    secs = split_10k(html, record)
    assert [(s.item, s.title) for s in secs] == [
        ("1", "Business"),
        ("1A", "Risk Factors"),
        ("7", "Discussion"),
    ]
    business, risk, mda = (s.text for s in secs)
    assert "BUS-ONE" in business and "BUS-TWO" in business and "front matter" not in business
    assert "RISK-ONE" in risk and "RISK-TWO" in risk
    assert "MDA-ONE" in mda and "MDA-TWO" in mda and "under the heading" in mda


def _tiny(*items: str) -> str:
    return "".join(f"<p>Item {item}. Entry</p><p>None.</p>" for item in items)


@pytest.mark.parametrize(
    "before",
    ["", _toc("1", "1B", "2", "3", "4", "5") + f"<p>Item 1. Business</p><p>{BODY}</p>"],
    ids=["headings-start-with-tiny-items", "after-toc-and-body"],
)
def test_long_item_after_tiny_items_survives_a_later_repeat(record, before):
    html = (
        before
        + _tiny("1B", "2", "3", "4")
        + f"<p>Item 5. Market</p><p>MARKET {BODY}</p><p>Item 6. Reserved</p><p>{BODY}</p>"
        + "<p>Item 5 Market information is incorporated here.</p>"
    )
    market = {s.item: s for s in split_10k(html, record)}["5"]
    assert market.text.startswith("MARKET")


def test_trailing_cross_reference_index_does_not_hide_long_items(record):
    html = (
        f"<p>Item 1. Business</p><p>{BODY}</p>"
        + _tiny("1B", "2", "3", "4")
        + f"<p>Item 5. Market</p><p>MARKET {BODY}</p>"
        + _tiny("6")
        + f"<p>Item 7. Discussion</p><p>MDA {BODY}</p>"
        + _toc("1", "5", "7")
    )
    secs = {s.item: s.text for s in split_10k(html, record)}
    assert secs["5"].startswith("MARKET") and secs["7"].startswith("MDA")


@pytest.mark.parametrize(
    "after",
    [_toc("1", "5", "7"), "<p>Item 1 Business is incorporated here.</p>"],
    ids=["trailing-index", "later-line-start-repeat"],
)
def test_first_body_item_right_after_the_toc_survives_a_later_heading(record, after):
    html = (
        _toc("1", "5", "7", "16")
        + "<p>Short front matter.</p>"
        + f"<p>Item 1. Business</p><p>BUSINESS {BODY}</p>"
        + f"<p>Item 5. Market</p><p>MARKET {BODY}</p>"
        + f"<p>Item 7. Discussion</p><p>MDA {BODY}</p>"
        + after
    )
    secs = split_10k(html, record)
    assert [s.item for s in secs] == ["1", "5", "7"]
    assert secs[0].text.startswith("BUSINESS")


# Some filers put MD&A and the statements in a financial section after the last Item,
# and answer Items 7 and 8 with a pointer to it (JPMorgan, Exxon Mobil).
LONG = BODY * 40  # longer than any pointer, and than the least MD&A or statements

_AUDITOR = "Report of Independent Registered Public Accounting Firm"
_MDNA = "MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS"


def _lines(*lines: str) -> str:
    return "".join(f"<p>{line}</p>" for line in lines)


def _pointers(host: str = "16", statements: str = "") -> str:
    return _lines(
        "Item 1. Business",
        f"BUSINESS {BODY}",
        "Item 7. Management’s Discussion",
        "Reference is made to the Financial Section of this report.",
        "Item 8. Financial Statements",
        statements or f"Reference is made to the Financial Section of this report. {BODY}",
        f"Item {host}. Last Entry",
        "None.",
    )


def _financial_section(mdna: str = _MDNA, income: str = "CONSOLIDATED STATEMENT OF INCOME") -> str:
    index = "<table><tr><td>Functional Earnings</td><td>39</td></tr></table>"
    return (
        _lines("FINANCIAL SECTION", "TABLE OF CONTENTS", mdna)  # its own table of contents
        + index
        + _lines("BUSINESS PROFILE", f"PROFILE {BODY}")
        + _lines(mdna, f"MDNA-ONE {LONG}", mdna, f"MDNA-TWO {LONG}")  # running page header
        + _lines(_AUDITOR, f"AUDIT-OPINION {BODY}", income)
        + "<table><tr><td>Revenue</td><td>100</td></tr></table>"
        + _lines("NOTES TO CONSOLIDATED FINANCIAL STATEMENTS", f"NOTES {LONG}")
        + _lines("SIGNATURES", f"SIGNED {BODY}")
    )


@pytest.mark.parametrize(
    ("mdna", "income"),
    [
        (_MDNA, "CONSOLIDATED STATEMENT OF INCOME"),
        ("Management’s discussion and analysis", "Consolidated statements of income"),
        ("Management's Discussion and Analysis", "Consolidated Statements of Operations"),
    ],
)
def test_separate_financial_section_is_labelled_items_7_and_8(record, mdna, income):
    secs = split_10k(_pointers() + _financial_section(mdna, income), record)
    assert [s.item for s in secs] == ["1", "16", "7", "8"]
    _, last, discussion, statements = secs
    assert discussion.title == "Management’s Discussion"
    assert statements.title == "Financial Statements"
    assert "MDNA-ONE" in discussion.text and "MDNA-TWO" in discussion.text
    assert "AUDIT-OPINION" not in discussion.text and "PROFILE" not in discussion.text
    assert statements.text.startswith(_AUDITOR)
    assert "Revenue | 100" in statements.text and "NOTES" in statements.text
    assert "SIGNED" not in statements.text and "Reference is made" not in discussion.text
    assert "PROFILE" in last.text and "SIGNED" in last.text and "MDNA" not in last.text


def test_statements_without_an_auditor_report_start_at_the_income_statement(record):
    html = _pointers("15") + _financial_section().replace(_AUDITOR, "Opinion")
    secs = {s.item: s.text for s in split_10k(html, record)}
    assert secs["8"].startswith("CONSOLIDATED STATEMENT OF INCOME")
    assert "AUDIT-OPINION" in secs["7"]


def _unchanged(html: str, record: FilingRecord) -> bool:
    secs = split_10k(html, record)
    return [s.item for s in secs if s.item != "8"] == ["1", "16"] and "MDNA-ONE" in secs[-1].text


@pytest.mark.parametrize(
    "section",
    [
        _financial_section(mdna="Discussion of results"),
        _financial_section(income="Statement of Income"),
        _financial_section(mdna="See Management’s Discussion and Analysis"),
    ],
    ids=["no-mdna-heading", "no-income-heading", "mdna-only-mentioned"],
)
def test_financial_section_without_both_headings_is_left_alone(record, section):
    assert _unchanged(_pointers() + section, record)


def test_headings_close_together_are_an_index_and_left_alone(record):
    index = _lines(_MDNA, "Consolidated Statement of Income", f"MDNA-ONE {LONG * 2}")
    assert _unchanged(_pointers() + index, record)


def test_financial_section_is_left_alone_unless_items_7_and_8_are_both_pointers(record):
    html = _pointers(statements=f"STATEMENTS {LONG}") + _financial_section()
    secs = {s.item: s.text for s in split_10k(html, record)}
    assert sorted(secs) == ["1", "16", "8"]
    assert secs["8"].startswith("STATEMENTS") and "MDNA-ONE" in secs["16"]


def test_financial_section_needs_item_7_and_8_headings(record):
    html = _lines("Item 1. Business", BODY, "Item 16. Last Entry", "None.")
    secs = split_10k(html + _financial_section(), record)
    assert [s.item for s in secs] == ["1", "16"]
