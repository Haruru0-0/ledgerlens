"""Check the agent's final answer against its evidence, then render it with citations.

The agent submits its answer as a list of claims, each citing source ids. Every claim
is checked before it is shown: it must cite at least one filing chunk or SQL result
(a calculation alone is not enough: it must be cited with the figures it used), and
every number it states must match a number in the sources it cites. Claims that fail
are dropped. This is where "no invented numbers" is enforced.

A claim number matches a source number when the source number, divided by one of
`SCALES` and rounded to the claim's decimals, equals it: $394.3 billion matches
394,328,000,000, and 7.8% matches 0.07794 (a fraction shown as a percent).

Known limits:
- The scale word is not checked, so "12.2 million" passes for a source of 12.2
  billion. Only the digits must match.
- Numbers written as words ("five billion") are not checked.
"""

import re
from decimal import Decimal

from pydantic import BaseModel

from ledgerlens.agent.evidence import (
    CalcSource,
    ChunkSource,
    EvidenceStore,
    Number,
    Source,
    SqlSource,
    extract_numbers,
    source_numbers,
)


class Claim(BaseModel):
    text: str
    sources: list[str]


class SubmittedAnswer(BaseModel):
    claims: list[Claim]
    gaps: list[str] = []


class CheckedClaim(BaseModel):
    text: str
    sources: list[str]
    supported: bool
    problem: str | None = None


NO_EVIDENCE = "I could not find evidence for an answer in the reports or the financial figures."
SCALES = (0.01, 1.0, 1e3, 1e6, 1e9, 1e12)

# "[S1]", "[Q2, C1]" written into the claim text by the model.
_MARKER = re.compile(r"\s*\[\s*[SQC][0-9]+(?:\s*[,;]\s*[SQC][0-9]+)*\s*\]")
# A small whole number with a scale word ("5 billion") that `extract_numbers` skips as
# a bare count: it is still a figure.
_SCALED_SMALL = re.compile(
    r"(?<![\w.,])(?P<int>[0-9])\s+(?:thousand|million|billion|trillion)s?\b", re.IGNORECASE
)


def _numbers(text: str) -> list[Number]:
    numbers = extract_numbers(text)
    numbers += [Number(float(m.group("int")), 0) for m in _SCALED_SMALL.finditer(text)]
    return numbers


def _dec(value: float) -> Decimal:
    # The shortest decimal form of the float, so 0.07794 is exactly 0.07794.
    return Decimal(repr(float(value)))


_DEC_SCALES = tuple(_dec(m) for m in SCALES)


def _matches(number: Number, source_value: float) -> bool:
    """Whether `source_value`, at some scale, rounds to `number` as written."""
    claimed = _dec(number.value)
    # Half a unit in the last written place; a tie is accepted either way it rounds.
    half = Decimal(5).scaleb(-(number.decimals + 1))
    value = _dec(source_value)
    return any(abs(value / scale - claimed) <= half for scale in _DEC_SCALES)


def _format(number: Number) -> str:
    return f"{number.value:.{number.decimals}f}"


def _check(claim: Claim, evidence: EvidenceStore) -> CheckedClaim:
    text = _MARKER.sub("", claim.text).strip()
    known: list[ChunkSource | SqlSource | CalcSource] = []
    for source_id in dict.fromkeys(claim.sources):
        source = evidence.get(source_id)
        if source is not None:
            known.append(source)
    ids = [s.id for s in known]

    def result(problem: str | None) -> CheckedClaim:
        return CheckedClaim(text=text, sources=ids, supported=problem is None, problem=problem)

    if not known:
        return result("cites no known source")
    if not any(isinstance(s, ChunkSource | SqlSource) for s in known):
        return result("a calculation must be cited with the figures it used")
    values = [v for s in known for v in source_numbers(s)]
    missing = [n for n in _numbers(text) if not any(_matches(n, v) for v in values)]
    if missing:
        listed = ", ".join(dict.fromkeys(_format(n) for n in missing))
        return result(f"not found in its cited sources: {listed}")
    return result(None)


def check_claims(answer: SubmittedAnswer, evidence: EvidenceStore) -> list[CheckedClaim]:
    """Check each claim against the sources it cites, in order."""
    return [_check(claim, evidence) for claim in answer.claims]


def check_gaps(gaps: list[str]) -> list[str]:
    """Keep only gaps that state no figures: a gap cites nothing, so it can't hold one."""
    return [gap.strip() for gap in gaps if gap.strip() and not _numbers(gap)]


def _format_value(value: float) -> str:
    if value.is_integer() and abs(value) < 1e15:
        return f"{int(value):,}"
    return repr(value)


def _source_line(n: int, source: ChunkSource | SqlSource | CalcSource) -> str:
    if isinstance(source, ChunkSource):
        return (
            f"[{n}] {source.company} FY{source.fiscal_year}, Item {source.item} "
            f"({source.title}): {source.url}"
        )
    if isinstance(source, SqlSource):
        return f"[{n}] Financial figures (SEC XBRL, DuckDB): {source.sql}"
    return f"[{n}] Calculation: {source.expression} = {_format_value(source.value)}"


def render(
    claims: list[CheckedClaim], gaps: list[str], evidence: EvidenceStore
) -> tuple[str, list[Source]]:
    """The answer text with numbered citations, and the cited sources in number order.

    Only supported claims are shown. Sources are numbered by first citation. With no
    supported claim the text is the gaps, or `NO_EVIDENCE` if there are none.
    """
    numbers: dict[str, int] = {}
    cited: list[Source] = []
    sentences: list[str] = []
    for claim in claims:
        if not claim.supported:
            continue
        markers: list[str] = []
        for source_id in dict.fromkeys(claim.sources):
            source = evidence.get(source_id)
            if source is None:
                continue
            if source_id not in numbers:
                numbers[source_id] = len(numbers) + 1
                cited.append(source)
            markers.append(f" [{numbers[source_id]}]")
        sentences.append(claim.text + "".join(markers))

    gap_text = "\n".join(gaps)
    if not sentences:
        return (gap_text or NO_EVIDENCE), []

    lines = [_source_line(i, source) for i, source in enumerate(cited, start=1)]
    parts = [" ".join(sentences), "Sources:\n" + "\n".join(lines)]
    if gap_text:
        parts.append(gap_text)
    return "\n\n".join(parts), cited
