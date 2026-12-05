"""Split the HTML of a 10-K into its Item sections."""

import re
import warnings
from typing import NamedTuple

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from bs4.element import CData, NavigableString, PageElement, Tag

from ledgerlens.models import FilingRecord, Section

MIN_BODY_CHARS = 200
_MIN_TOC_ENTRIES = 3  # short entries that mark a table of contents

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
_PART_LINE = re.compile(r"^part (?:i{1,3}|iv)\.?$\n?", re.IGNORECASE | re.MULTILINE)


def _whole_line(pattern: str) -> re.Pattern[str]:
    """A pattern that must make up a whole line, whatever its case."""
    return re.compile(rf"^(?:{pattern})$", re.IGNORECASE | re.MULTILINE)


# For filers that put MD&A and the statements in a financial section apart from Items 7 and 8.
_MAX_POINTER_CHARS = 2000  # an Item 7 or 8 this short only says where the text is
_MIN_PART_CHARS = 10_000  # less than this between or after the headings is only an index
_MDNA_HEADING = _whole_line(
    r"management[’']s discussion and analysis"
    r"(?: of financial condition and results of operations)?"
)
_AUDITOR_HEADING = _whole_line(r"report of independent registered public accounting firm")
_INCOME_HEADING = _whole_line(r"consolidated statements? of (?:income|operations|earnings)")
_AFTER_STATEMENTS_HEADING = _whole_line(r"signatures|index to exhibits|exhibit index")
_INDEX_ROW = re.compile(r"\s*[^|\n]+ \| \d{1,3}$", re.MULTILINE)  # "Overview | 39"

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
    followed by the most text wins. Sections with very little text are dropped. Where
    Items 7 and 8 only point to a financial section filed under a later item, the MD&A
    and the statements found there become Items 7 and 8.
    """
    longest: dict[str, _Run] = {}
    for run in _without_toc_tail(_heading_runs(html_to_text(html))):
        if run.item not in longest or len(run.body) > len(longest[run.item].body):
            longest[run.item] = run
    return [
        Section(
            accession=record.accession,
            ticker=record.ticker,
            fiscal_year=record.fiscal_year,
            item=run.item,
            title=run.title or _DEFAULT_TITLES[run.item],
            text=run.body,
            url=record.url,
        )
        for run in sorted(_with_financial_section(longest).values(), key=lambda run: run.position)
        if len(run.body) >= MIN_BODY_CHARS
    ]


class _Run(NamedTuple):
    """Consecutive headings of one item and the text under them."""

    item: str
    position: int
    title: str  # empty if no heading has one
    body: str


def _heading_runs(text: str) -> list[_Run]:
    """Cut `text` at its Item headings, merging neighbours that name the same item.

    Some filers repeat "PART I / Item 1A" at the top of every page.
    """
    headings = [h for h in _HEADING.finditer(text) if not _is_cross_reference(h[2])]
    ends = [h.start() for h in headings[1:]] + [len(text)]
    runs: list[_Run] = []
    for heading, end in zip(headings, ends, strict=False):  # no headings: `ends` is longer
        item = heading[1].upper()
        title = heading[2].strip(_TITLE_PADDING)
        body = _PART_LINE.sub("", text[heading.end() : end].strip()).strip()
        if runs and runs[-1].item == item:
            previous = runs.pop()
            body = f"{previous.body}\n\n{body}".strip()
            runs.append(_Run(item, previous.position, previous.title or title, body))
        else:
            runs.append(_Run(item, heading.start(), title, body))
    return runs


def _is_cross_reference(after_number: str) -> bool:
    """Whether a line starting "Item N" reads on as a sentence ("Item 7 of this report")."""
    first = after_number.lstrip()[:1]
    return first in (",", ";") or first.islower()


def _without_toc_tail(runs: list[_Run]) -> list[_Run]:
    """Drop the last table-of-contents entry if its item has a heading further on.

    That entry's text runs through the front matter to the first body heading, so it
    could outweigh a tiny real section. The other entries are too short to be kept.

    Only the headings that open the document can be the table of contents: several
    short ones, most of whose items come back later, then the first long one. Tiny
    items elsewhere are real sections and say nothing about the item after them. If the
    long item is already among the short ones, it is the body heading after the table.
    """
    tail = next((i for i, run in enumerate(runs) if len(run.body) >= MIN_BODY_CHARS), 0)
    if tail < _MIN_TOC_ENTRIES:
        return runs
    if runs[tail].item in {run.item for run in runs[:tail]}:
        return runs
    later = {run.item for run in runs[tail + 1 :]}
    recurring = sum(run.item in later for run in runs[:tail])
    if runs[tail].item not in later or 2 * recurring <= tail:
        return runs
    return runs[:tail] + runs[tail + 1 :]


def _with_financial_section(runs: dict[str, _Run]) -> dict[str, _Run]:
    """Move MD&A and statements filed under a later item to Items 7 and 8.

    `runs` maps item numbers to their sections. It is returned unchanged unless Items 7
    and 8 are both pointers and a section after them holds both parts.
    """
    mdna, statements = runs.get("7"), runs.get("8")
    if mdna is None or statements is None:
        return runs
    if max(len(mdna.body), len(statements.body)) >= _MAX_POINTER_CHARS:
        return runs
    for host in sorted(runs.values(), key=lambda run: run.position):
        if host.position <= statements.position:
            continue
        bounds = _financial_section_bounds(host.body)
        if bounds is None:
            continue
        start, middle, end = bounds
        own = f"{host.body[:start].strip()}\n\n{host.body[end:].strip()}".strip()
        return runs | {
            host.item: host._replace(body=own),
            "7": _Run("7", host.position + start, mdna.title, host.body[start:middle].strip()),
            "8": _Run("8", host.position + middle, statements.title, host.body[middle:end].strip()),
        }
    return runs


def _financial_section_bounds(text: str) -> tuple[int, int, int] | None:
    """Return where in `text` MD&A starts, the statements start and the statements end.

    The statements start with the auditor's report ahead of the income statement, if
    there is one, and end at the signatures or the exhibit index, if either follows.
    None if the MD&A or income statement heading is missing, or they leave too little text.
    """
    # The section's own table of contents may name MD&A on a line without a page number.
    mdna = next(
        (m for m in _MDNA_HEADING.finditer(text) if not _INDEX_ROW.match(text, m.end())), None
    )
    if mdna is None:
        return None
    income = _INCOME_HEADING.search(text, mdna.end())
    if income is None:
        return None
    auditor = _AUDITOR_HEADING.search(text, mdna.end(), income.start())
    middle = (auditor or income).start()
    after = _AFTER_STATEMENTS_HEADING.search(text, income.end())
    end = after.start() if after else len(text)
    if min(middle - mdna.start(), end - middle) < _MIN_PART_CHARS:
        return None
    return mdna.start(), middle, end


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
