"""Check the agent's final answer against its evidence, then render it with citations.

The agent submits its answer as a list of claims, each citing source ids. Every claim
is checked before it is shown: it must cite at least one filing chunk or SQL result
(a calculation alone is not enough: it must be cited with the figures it used), and
every number it states must match a number in the sources it cites. A cited
calculation counts only if every number in its expression matches a figure in the
claim's other cited sources, or else is a free constant (a whole number 1-12, 100,
1e3, 1e6, 1e9, 1e12), and at least one number that is not a free constant matches;
so a calculation cannot launder remembered numbers. Claims that
fail are dropped. This is where "no invented numbers" is enforced.

A claim number matches a source number when the source number, divided by one of
`SCALES` and rounded to the claim's decimals, equals it: $394.3 billion matches
394,328,000,000, and 7.8% matches 0.07794 (a fraction shown as a percent).

Known limits:
- The scale word is not checked, so "12.2 million" passes for a source of 12.2
  billion. Only the digits must match.
- Numbers written as words ("five billion") are not checked.
- `query_financials` runs any SELECT, so `SELECT 612000000000 AS value` makes a SQL
  source holding a number the model wrote itself. A claim citing it passes.
- A claim with no numbers ("revenue declined sharply") passes on any valid citation.
- A chunk with many numbers can match a small claim number by chance ("$400 billion"
  against "400 employees").
- A free constant in a calculation is not checked, so a made-up whole number up to
  12 used as a factor ("* 3") passes. A calculation must still use at least one cited
  figure that is not a free constant.
- Free constants can be combined into any number ("4 * 100", "(36 * 10 + 5) * 1e9",
  "2 ** 10 / 10"), so a deliberate expression can still bring in a made-up figure.
"""

import ast
import re
from decimal import Decimal, InvalidOperation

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
# A small whole number with a scale ("5 billion", "5bn", "5B", "5m") that
# `extract_numbers` skips as a bare count: it is still a figure.
_SCALED_SMALL = re.compile(
    r"(?<![\w.,])(?P<int>[0-9])"
    r"(?:\s+(?:thousand|million|billion|trillion)s?|\s?(?:bn|[kmbt]))\b",
    re.IGNORECASE,
)
# "Item 1B", "Part 2 B": a label, not a scale.
_LABEL_BEFORE_SCALED = re.compile(r"(?<!\w)(?:items?|parts?)\s{0,3}$", re.IGNORECASE)


def _numbers(text: str) -> list[Number]:
    numbers = extract_numbers(text)
    numbers += [
        Number(float(m.group("int")), 0)
        for m in _SCALED_SMALL.finditer(text)
        if not _LABEL_BEFORE_SCALED.search(text, max(0, m.start() - 10), m.start())
    ]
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


# Numbers a calculation may use without a source, when they match no cited figure:
# unit changes and small counts ("* 100", "/ 1e9", "- 1", "/ 4", "/ 12", "round(x, 1)").
_FREE_CONSTANTS = frozenset({*(float(n) for n in range(1, 13)), 100.0, 1e3, 1e6, 1e9, 1e12})


def _is_free_constant(value: float) -> bool:
    return value in _FREE_CONSTANTS


def _literal(node: ast.Constant, value: float, expression: str) -> Number:
    """A number written in an expression, absolute, with its decimals as written."""
    written = (ast.get_source_segment(expression, node) or "").replace("_", "")
    try:
        exponent = Decimal(written).as_tuple().exponent
    except InvalidOperation:  # hex, octal or binary: a whole number
        exponent = 0
    decimals = -exponent if isinstance(exponent, int) and exponent < 0 else 0
    return Number(abs(value), decimals)


def _inputs(source: CalcSource) -> list[Number] | None:
    """The numbers a calculation was worked out from, or None if it cannot be read."""
    try:
        tree = ast.parse(source.expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    constants = [
        (node, float(node.value))
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ]
    # In the order they are written.
    constants.sort(key=lambda pair: (pair[0].lineno, pair[0].col_offset))
    return [_literal(node, value, source.expression) for node, value in constants]


def _calc_problem(calc: CalcSource, values: list[float]) -> str | None:
    """Why `calc` is not worked out from `values`, or None if it is.

    Every number in the expression must match one of `values` (like a claim number);
    one that matches nothing passes only if it is a free constant. At least one number
    outside the free constants must match, so a calculation of constants alone fails.
    """
    inputs = _inputs(calc)
    if inputs is None:
        return f"calculation {calc.id} cannot be read"
    matched = [n for n in inputs if any(_matches(n, v) for v in values)]
    unmatched = [n for n in inputs if n not in matched and not _is_free_constant(n.value)]
    if unmatched:
        listed = ", ".join(dict.fromkeys(_format(n) for n in unmatched))
        return f"calculation {calc.id} uses figures not in its cited sources: {listed}"
    if not any(not _is_free_constant(n.value) for n in matched):
        if matched:
            return (
                f"calculation {calc.id} uses no cited figure other than small constants "
                "(1-12, 100, 1e3, ...)"
            )
        return f"calculation {calc.id} uses no figure from its cited sources"
    return None


def _ungrounded_problem(known: list[ChunkSource | SqlSource | CalcSource]) -> str | None:
    """The problem of the first cited calculation not worked out from the claim's other
    cited figures, or None if every one is.

    A calculation may rest on the value of another cited calculation that is itself
    grounded in the cited chunks and SQL results.
    """
    values = [v for s in known if not isinstance(s, CalcSource) for v in source_numbers(s)]
    pending = [s for s in known if isinstance(s, CalcSource)]
    progress = True
    while pending and progress:  # a chained calculation may rest on another one
        progress = False
        for calc in list(pending):
            if _calc_problem(calc, values) is None:
                pending.remove(calc)
                values.extend(source_numbers(calc))
                progress = True
    if not pending:
        return None
    return _calc_problem(pending[0], values)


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
    problem = _ungrounded_problem(known)
    if problem is not None:
        return result(problem)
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
