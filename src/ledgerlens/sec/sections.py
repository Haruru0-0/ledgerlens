"""Split the HTML of a 10-K into its Item sections."""

import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from bs4.element import CData, NavigableString, PageElement, Tag

from ledgerlens.models import FilingRecord, Section

MIN_BODY_CHARS = 200

_SKIPPED_TAGS = {"script", "style", "ix:header"}
_BLOCK_TAGS = {"p", "div", "table", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
_SOURCE_WHITESPACE = re.compile(r"[ \t\r\n\f]+")  # not \xa0, which is content until the end

# The lookahead stops "Item 10" from matching as item 1. Whitespace never crosses a line.
_HEADING = re.compile(
    r"^[^\S\n]*item[^\S\n]*(1[abc]|7a|9[abc]|1[0-6]|[1-9])(?![0-9a-z])"
    r"[^\S\n]*[.:\-—–]?(.*)$",
    re.IGNORECASE | re.MULTILINE,
)
_TITLE_PADDING = " \t|.:-—–"

_DEFAULT_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity",
    "6": "Selected Financial Data",
    "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership of Certain Beneficial Owners and Management",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules",
    "16": "Form 10-K Summary",
}


def html_to_text(html: str) -> str:
    """Return the text of an HTML filing, one line per block element or table row."""
    with warnings.catch_warnings():
        # Inline XBRL filings are XHTML with an XML declaration; the HTML parser is intended.
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    parts: list[str] = []
    _render(soup, parts)
    text = "".join(parts).replace("\u200b", "").replace("\xa0", " ")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_10k(html: str, record: FilingRecord) -> list[Section]:
    """Return the Item sections of a 10-K, in document order.

    An item number usually has several headings (table of contents, body); the one
    followed by the most text wins. Sections with very little text are dropped.
    """
    text = html_to_text(html)
    headings = list(_HEADING.finditer(text))
    ends = [h.start() for h in headings[1:]] + [len(text)]
    longest: dict[str, tuple[int, str, str]] = {}  # item -> (position, title, body)
    for heading, end in zip(headings, ends, strict=False):  # no headings: `ends` is longer
        item = heading[1].upper()
        body = text[heading.end() : end].strip()
        if item not in longest or len(body) > len(longest[item][2]):
            title = heading[2].strip(_TITLE_PADDING) or _DEFAULT_TITLES[item]
            longest[item] = (heading.start(), title, body)
    return [
        Section(
            accession=record.accession,
            ticker=record.ticker,
            fiscal_year=record.fiscal_year,
            item=item,
            title=title,
            text=body,
            url=record.url,
        )
        for item, (_, title, body) in sorted(longest.items(), key=lambda kv: kv[1][0])
        if len(body) >= MIN_BODY_CHARS
    ]


def _render(node: PageElement, parts: list[str]) -> None:
    """Append the text of `node` to `parts`. Only block elements add line breaks."""
    if isinstance(node, Tag):
        if node.name in _SKIPPED_TAGS:
            return
        block = node.name in _BLOCK_TAGS
        if block:
            parts.append("\n")
        if node.name == "tr":
            parts.append(_row_text(node))
        else:
            for child in node.children:
                _render(child, parts)
        if block or node.name == "br":
            parts.append("\n")
    elif type(node) in (NavigableString, CData):  # excludes comments, doctypes and the like
        parts.append(_SOURCE_WHITESPACE.sub(" ", str(node)))


def _row_text(row: Tag) -> str:
    """Join the non-empty cells of a table row with " | ", on one line.

    A row holding a nested table keeps its line breaks, so the inner rows stay apart.
    """
    cells = []
    for child in row.children:
        parts: list[str] = []
        _render(child, parts)
        cell = "".join(parts).strip()
        if cell:
            cells.append(cell)
    if row.find("table") is not None:
        return "\n".join(cells)
    return " | ".join(" ".join(cell.split()) for cell in cells)
