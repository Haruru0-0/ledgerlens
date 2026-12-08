"""Check the test questions against the filings and the numbers database, and list
the unreviewed ones for a person to read."""

import math
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
from ragprobe.evidence import locate
from ragprobe.questions import Question

from ledgerlens.evaluation.corpus import Corpus

_REL_TOL = 1e-6
_CONTEXT_CHARS = 300  # surrounding text shown with a quote, split before and after it


def check_questions(questions: list[Question], corpus: Corpus, numbers_db: Path) -> list[str]:
    """Return every problem found, each starting with "<id>: ".

    Quotes must be found in their section; a `text` question must name its tickers and
    years in `metadata`, and its evidence must come from a filing of them; a `numbers`
    question's SQL must be a single SELECT giving one non-NULL value equal to `expected`,
    and must not depend on a figure with a note unless `metadata.allow_noted` is true.
    """
    problems: list[str] = []
    for q in questions:
        problems.extend(f"{q.id}: {p}" for p in _evidence_problems(q, corpus))
    numbers = [q for q in questions if q.type == "numbers" and q.sql is not None]
    if numbers:
        problems.extend(_numbers_problems(numbers, numbers_db))
    return problems


def _evidence_problems(q: Question, corpus: Corpus) -> list[str]:
    problems = []
    for group in q.evidence:
        for p in group:
            text = corpus.section_text(p.doc_id, p.section)
            if text is None:
                problems.append(f"no section Item {p.section} in filing {p.doc_id}")
            elif not locate(p.quote, text):
                problems.append(f"quote not found in {p.doc_id} Item {p.section}: {p.quote!r}")
    if q.type != "text":
        return problems
    tickers = [str(t).upper() for t in q.metadata.get("tickers") or []]
    try:
        years = [int(y) for y in q.metadata.get("years") or []]
    except (TypeError, ValueError):
        problems.append(f"metadata.years must be whole numbers, got {q.metadata['years']!r}")
        return problems
    if not tickers or not years:
        problems.append("a text question needs non-empty metadata.tickers and metadata.years")
        return problems
    for doc_id in dict.fromkeys(p.doc_id for group in q.evidence for p in group):
        record = corpus.record(doc_id)
        if record is None:
            problems.append(f"evidence filing {doc_id} is not in the manifest")
        elif record.ticker.upper() not in tickers or record.fiscal_year not in years:
            problems.append(
                f"evidence filing {doc_id} ({record.ticker} FY{record.fiscal_year}) is not "
                f"one of the question's tickers {tickers} and years {years}"
            )
    return problems


def _numbers_problems(questions: list[Question], numbers_db: Path) -> list[str]:
    if not numbers_db.exists():
        return [f"{q.id}: no numbers database at {numbers_db}" for q in questions]
    try:
        con = duckdb.connect(str(numbers_db), read_only=True)
        noted = _noted_copy(numbers_db)
    except duckdb.Error as error:
        return [
            f"{q.id}: cannot read the numbers database {numbers_db}: {error}" for q in questions
        ]
    problems = []
    with con, noted:
        for q in questions:
            problem = _sql_problem(q, con, noted)
            if problem:
                problems.append(f"{q.id}: {problem}")
    return problems


def _noted_copy(numbers_db: Path) -> duckdb.DuckDBPyConnection:
    """An in-memory copy of the database where every figure with a note is NULL."""
    con = duckdb.connect()
    path = str(numbers_db).replace("'", "''")
    con.execute(f"ATTACH '{path}' AS src (READ_ONLY)")
    tables = con.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = 'src'"
    ).fetchall()
    for (table,) in tables:
        con.execute(f'CREATE TABLE "{table}" AS SELECT * FROM src."{table}"')
    con.execute("DETACH src")
    con.execute("UPDATE facts SET value = NULL WHERE note IS NOT NULL")
    return con


def _sql_problem(
    q: Question, con: duckdb.DuckDBPyConnection, noted: duckdb.DuckDBPyConnection
) -> str | None:
    assert q.sql is not None
    sql = q.sql.strip()
    body = sql.removesuffix(";").rstrip()
    first = body.split(None, 1)[0].upper() if body else ""
    if ";" in body or first not in ("SELECT", "WITH"):
        return "sql must be a single SELECT statement"
    try:
        rows = con.execute(body).fetchall()
    except duckdb.Error as error:
        return f"sql failed: {error}"
    if len(rows) != 1 or len(rows[0]) != 1:
        columns = len(rows[0]) if rows else 0
        return f"sql must give 1 row and 1 column, gave {len(rows)} row(s) x {columns} column(s)"
    value = rows[0][0]
    if value is None:
        return "sql gives NULL"
    if not _same(value, q.expected):
        return f"sql gives {value!r}, expected {q.expected!r}"
    if q.metadata.get("allow_noted") is True:
        return None
    try:
        noted_rows = noted.execute(body).fetchall()
    except duckdb.Error:
        noted_rows = []
    noted_value = noted_rows[0][0] if len(noted_rows) == 1 and len(noted_rows[0]) == 1 else None
    if len(noted_rows) != 1 or not _same(value, noted_value):
        return (
            "the result depends on a figure with a note (not comparable across years or "
            "companies); set metadata.allow_noted only for a plain look-up of that figure"
        )
    return None


def _same(value: Any, expected: Any) -> bool:
    """Numbers match within a relative tolerance; anything else must be equal."""
    if value is None or expected is None:
        return value is None and expected is None
    if _is_number(value) and _is_number(expected):
        return math.isclose(float(value), float(expected), rel_tol=_REL_TOL)
    if isinstance(expected, str):
        return str(value) == expected
    return bool(value == expected)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float | Decimal) and not isinstance(value, bool)


def review_sheet(questions: list[Question], corpus: Corpus) -> str:
    """Return a Markdown sheet of the questions not yet reviewed, with their evidence."""
    todo = [q for q in questions if not q.reviewed]
    lines = [
        "# Questions to review",
        "",
        (
            f"{len(todo)} question(s) not yet reviewed. Approve good ones with "
            "`ledgerlens questions approve ID...`."
        ),
    ]
    for q in todo:
        lines += ["", f"## {q.id} ({q.type}{', dev' if q.dev else ''})", ""]
        lines.append(f"**Question:** {q.question}")
        if q.answer is not None:
            lines += ["", f"**Answer:** {q.answer}"]
        if q.expected is not None:
            unit = f" {q.unit}" if q.unit else ""
            lines += ["", f"**Expected:** {q.expected}{unit}"]
        if q.sql is not None:
            lines += ["", "**SQL:**", "", "```sql", q.sql, "```"]
        if q.required_facts:
            lines += ["", "**Required facts:**", ""]
            lines += [f"- {fact}" for fact in q.required_facts]
        for number, group in enumerate(q.evidence, start=1):
            either = " (any one is enough)" if len(group) > 1 else ""
            lines += ["", f"**Evidence {number}**{either}:", ""]
            for p in group:
                lines += _passage_lines(p.doc_id, p.section, p.quote, corpus)
        if q.metadata:
            lines += ["", f"Metadata: `{q.metadata}`"]
    return "\n".join(lines) + "\n"


def _passage_lines(doc_id: str, section: str, quote: str, corpus: Corpus) -> list[str]:
    record = corpus.record(doc_id)
    name = f"{record.ticker} FY{record.fiscal_year}, " if record else ""
    link = corpus.url(doc_id) or "(filing not in the manifest)"
    header = f"- {name}{doc_id}, Item {section}: {link}"
    text = corpus.section_text(doc_id, section)
    found = locate(quote, text) if text is not None else []
    if text is None or not found:
        return [header, f"  > **{_one_line(quote)}** (NOT FOUND in this section)"]
    start, end = found[0]
    half = _CONTEXT_CHARS // 2
    before = text[max(0, start - half) : start]
    after = text[end : end + half]
    lead = "..." if start > half else ""
    tail = "..." if end + half < len(text) else ""
    snippet = f"{lead}{_one_line(before)}**{_one_line(text[start:end])}**{_one_line(after)}{tail}"
    return [header, f"  > {snippet}"]


def _one_line(text: str) -> str:
    return " ".join(text.split("\n"))
