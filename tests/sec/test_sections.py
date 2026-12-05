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
