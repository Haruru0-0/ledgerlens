"""Evidence the agent gathered, the numbers in it, and the guard around filing text.

Every search hit, SQL result and calculation gets a short id (`S1`, `Q1`, `C1`) that
the answer cites. `extract_numbers` and `source_numbers` let a later check confirm
that each number in an answer appears in a cited source. Filing text is wrapped in a
`<document>` block that its own content cannot close, and text that reads like
orders to the model is flagged: filing text is data, never instructions.
"""

import html
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from ledgerlens.agent.sql import SqlResult
from ledgerlens.models import SearchHit


class ChunkSource(BaseModel):
    kind: Literal["chunk"] = "chunk"
    id: str  # "S1", "S2", ...
    ticker: str
    company: str
    fiscal_year: int
    item: str
    title: str
    url: str
    chunk_id: str
    text: str
    flagged: bool  # the text looks like instructions to the model


class SqlSource(BaseModel):
    kind: Literal["sql"] = "sql"
    id: str  # "Q1", ...
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool


class CalcSource(BaseModel):
    kind: Literal["calc"] = "calc"
    id: str  # "C1", ...
    expression: str
    value: float


Source = Annotated[ChunkSource | SqlSource | CalcSource, Field(discriminator="kind")]


class EvidenceStore:
    """The sources gathered while answering one question, in the order they came."""

    def __init__(self) -> None:
        self._sources: dict[str, ChunkSource | SqlSource | CalcSource] = {}
        self._by_chunk_id: dict[str, ChunkSource] = {}
        self._counts = {"S": 0, "Q": 0, "C": 0}

    def _next_id(self, prefix: str) -> str:
        self._counts[prefix] += 1
        return f"{prefix}{self._counts[prefix]}"

    def add_chunk(self, hit: SearchHit, company: str) -> ChunkSource:
        """Add a search hit; the same chunk added again keeps its first source."""
        chunk = hit.chunk
        if chunk.id in self._by_chunk_id:
            return self._by_chunk_id[chunk.id]
        source = ChunkSource(
            id=self._next_id("S"),
            ticker=chunk.ticker,
            company=company,
            fiscal_year=chunk.fiscal_year,
            item=chunk.item,
            title=chunk.title,
            url=chunk.url,
            chunk_id=chunk.id,
            text=chunk.text,
            flagged=looks_like_instructions(chunk.text),
        )
        self._by_chunk_id[chunk.id] = source
        self._sources[source.id] = source
        return source

    def add_sql(self, sql: str, result: SqlResult) -> SqlSource:
        source = SqlSource(
            id=self._next_id("Q"),
            sql=sql,
            columns=list(result.columns),
            rows=[list(row) for row in result.rows],
            truncated=result.truncated,
        )
        self._sources[source.id] = source
        return source

    def add_calc(self, expression: str, value: float) -> CalcSource:
        source = CalcSource(id=self._next_id("C"), expression=expression, value=value)
        self._sources[source.id] = source
        return source

    def get(self, source_id: str) -> ChunkSource | SqlSource | CalcSource | None:
        return self._sources.get(source_id)

    def all(self) -> list[ChunkSource | SqlSource | CalcSource]:
        return list(self._sources.values())


# --- numbers --------------------------------------------------------------------------


@dataclass(frozen=True)
class Number:
    value: float  # absolute: a sign, a dash or parentheses are dropped
    decimals: int  # digits after the decimal point, as written


# A number not glued to a word or to another number: "Q4", "S1", "FY2023" and
# "1.2.3" give nothing. Thousands need full groups of three ("1,234", not "1,23").
_NUMBER = re.compile(
    r"(?<![\w.])(?P<int>[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.(?P<frac>[0-9]+))?(?![0-9]|[.,][0-9])"
)
_LABEL_BEFORE = re.compile(r"(?<!\w)(?:item|fy)\s{0,3}$", re.IGNORECASE)  # "Item 7", "FY 2023"
_FORM_AFTER = re.compile(r"[-\u2010\u2011\u2013][KQ]\b", re.IGNORECASE)  # "10-K", "10-Q"
_ORDINAL_AFTER = re.compile(r"(?:st|nd|rd|th)\b", re.IGNORECASE)  # "21st", "4th"
_DOLLAR_BEFORE = re.compile(r"\$[\s(]{0,3}$")  # "$394.3", "$(1,234)", "$ 5"
_PERCENT_AFTER = re.compile(r"\s?%")


def _extract(text: str, *, skip_small_and_years: bool) -> list[Number]:
    numbers: list[Number] = []
    for m in _NUMBER.finditer(text):
        start, end = m.span()
        if _LABEL_BEFORE.search(text, max(0, start - 10), start):
            continue
        if _FORM_AFTER.match(text, end) or _ORDINAL_AFTER.match(text, end):
            continue
        int_part, frac = m.group("int"), m.group("frac")
        value = float(int_part.replace(",", "") + (f".{frac}" if frac else ""))
        if skip_small_and_years and frac is None and "," not in int_part:
            # An amount ("$5", "5%", "$2000") is kept; a bare small count or year is not.
            is_amount = bool(
                _DOLLAR_BEFORE.search(text, max(0, start - 5), start)
                or _PERCENT_AFTER.match(text, end)
            )
            if not is_amount and (value < 10 or 1900 <= value <= 2100):
                continue
        numbers.append(Number(value, len(frac) if frac else 0))
    return numbers


def extract_numbers(text: str) -> list[Number]:
    """The numbers written in `text`, absolute, with their decimals as written.

    Skips years (1900-2100 with no comma or decimals), labels ("Item 7", "FY2023",
    "10-K", "Q4", source ids like "S1"), ordinals ("21st") and bare integers below 10.
    A year-like or small integer with a `$` before it or a `%` after it is kept.
    """
    return _extract(text, skip_small_and_years=True)


def source_numbers(source: ChunkSource | SqlSource | CalcSource) -> list[float]:
    """Every number a source holds, as plain absolute floats."""
    if isinstance(source, ChunkSource):
        return [n.value for n in _extract(source.text, skip_small_and_years=False)]
    if isinstance(source, SqlSource):
        cells = [cell for row in source.rows for cell in row]
    else:
        cells = [source.value]
    values: list[float] = []
    for cell in cells:
        if isinstance(cell, bool) or not isinstance(cell, int | float | Decimal):
            continue
        number = float(cell)
        if math.isfinite(number):
            values.append(abs(number))
    return values


# --- guard ----------------------------------------------------------------------------

_INSTRUCTIONS = re.compile(
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"
    r"|disregard\s.{0,20}instructions"
    r"|you\s+are\s+now"
    r"|system\s+prompt"
    r"|call\s+the\s+\w+\s+tool"
    r"|submit_answer",
    re.IGNORECASE | re.DOTALL,
)

# Characters a model may read past: whitespace, soft hyphen, zero-width marks.
_GAP = r"[\s\u00ad\u200b-\u200f\u2060\ufeff]*"
# "<document" or "</document" in any case, with gaps, or with a full-width "<" or "/".
_TAG_START = re.compile(rf"[<\uff1c\ufe64](?={_GAP}[/\uff0f]?{_GAP}document)", re.IGNORECASE)


def looks_like_instructions(text: str) -> bool:
    """Whether filing text reads like orders to the model (a prompt-injection sign)."""
    return _INSTRUCTIONS.search(text) is not None


def document_block(source: ChunkSource) -> str:
    """Filing text wrapped in a `<document>` block that the text itself cannot close."""

    def attr(value: object) -> str:
        return html.escape(str(value), quote=True)

    header = (
        f'<document id="{attr(source.id)}" company="{attr(source.company)}" '
        f'ticker="{attr(source.ticker)}" fiscal_year="{attr(source.fiscal_year)}" '
        f'item="{attr(source.item)}">'
    )
    body = _TAG_START.sub("&lt;", source.text)
    return f"{header}\n{body}\n</document>"
