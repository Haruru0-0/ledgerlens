# LedgerLens Phase 3 (Plan 2: Test Set, `ragprobe`, Retrieval Baseline) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use tiered-powers:subagent-driven-development (recommended) or tiered-powers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** About 100 checked test questions, a reusable evaluation package `ragprobe`, and measured retrieval numbers (recall@5, recall@10, MRR) for four setups, after fixing four gaps left by phases 1-2.

**Architecture:** `ragprobe` is its own package under `packages/ragprobe/`: question file, passage location, metrics, runs, reports and run comparison. It knows nothing about LedgerLens. LedgerLens plugs in through two functions: "text of this section" and "retrieve for this question". Gold labels are quoted passages, turned into character spans at run time.

**Tech Stack:** Python 3.12, uv workspace, pydantic, DuckDB, qdrant-client, typer, pytest, ruff, mypy.

**Spec:** `docs/specs/2026-12-05-ledgerlens-design.md` (sections 5, 7.2, 8 and 9). Also read `docs/memory/gotchas.md`.

## Owner's decisions (5 December 2026)

- Johnson & Johnson: keep "latest filing wins", store a note on figures that are not comparable, and keep J&J growth from FY2020 out of scored number questions.
- Questions: the assistant drafts all ~100 with exact quotes (no Gemini quota); the owner approves, edits or rejects each one.
- Cohere cap reached during an evaluation: stop that setup. Never switch rerankers inside a run.
- Baseline setups: dense, hybrid, hybrid + Cohere, hybrid + local reranker.

## Planner's calls (change them in review if wrong)

- Retrieval is scored **with the question's company and fiscal-year filters** (10-Ks repeat each other across years, and the agent will pass these filters). `--no-filters` measures without them.
- A chunk is relevant if it overlaps a gold span by at least 40 characters (or the whole span, if shorter), so a one-character touch doesn't count.
- A fact stated in two places is one "evidence group" with two alternative passages; recall counts groups.
- The local reranker's scores are not cached (it costs no API calls, only time).
- Scoring of number, multi-step, unanswerable and answer quality is **not** in this plan (Plan 4). Their questions are written and checked now.

## Global Constraints

- Python 3.12. Dependencies through `uv` only. Plain Python: no LangChain or LlamaIndex.
- `ragprobe` imports nothing from `ledgerlens` and depends only on `pydantic` and the standard library.
- Unit tests make **no network calls**. Tests needing the running Qdrant are `@pytest.mark.integration` and delete only collections they created.
- The local Qdrant also holds `clinic_docs` and `staffmind`: **never touch them**. Don't run `docker compose up` on this machine.
- Every external API call goes through `DiskCache` (where reusable) and `RateLimiter`. Limits come from `Settings`.
- Qdrant URL is `http://127.0.0.1:6333`, never `localhost`.
- Question counts (spec 8.1): about 40 `text`, 30 `numbers`, 20 `multi_step`, 10 `unanswerable`, in `eval/questions.jsonl`. Dev set of about 30 (12 / 9 / 6 / 3).
- Metrics (spec 8.2): recall@5, recall@10, MRR on `text` questions.
- Only the owner may mark a question `reviewed`. No task or agent does it for them.
- A metric a company doesn't report is NULL, never 0.
- `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy` pass at every commit (before Task 5: `uv run mypy src`).

## Review Focus

1. **The Qdrant index is older than the parser** (splitter changed, not re-ingested): offsets no longer match, so evaluation stops and says to run `ingest --force`. *(Task 8)*
2. **A quote differs only in curly quotes, dashes, line breaks or spacing** from the filing text: it is still found. *(Task 6)*
3. **A quota or error stops a run halfway:** no half result file is written, finished setups keep theirs, exit code 1. *(Task 9)*
4. **A hand-edited question file has a broken line or duplicate id:** the error names the line. *(Task 5)*
5. **No question is approved yet:** evaluation says so; it never prints scores of 0.0. *(Task 9)*

## File Structure

```
packages/ragprobe/
  pyproject.toml  README.md
  src/ragprobe/   __init__.py  questions.py  evidence.py  metrics.py  runs.py  __main__.py  py.typed
  tests/          test_probe_questions.py  test_probe_evidence.py  test_probe_runs.py
src/ledgerlens/evaluation/
  __init__.py
  corpus.py       section text from the downloaded filings; the retrieval adapter
  checks.py       check questions against filings and DuckDB; review sheet
  cli.py          `ledgerlens questions ...` and `ledgerlens eval-retrieval`
tests/evaluation/ test_eval_corpus.py  test_eval_checks.py  test_eval_cli.py
eval/
  questions.jsonl            committed
  results/<setup>.json       committed
  results/baseline.md        committed
  review.md                  generated, git-ignored
```

---

### Task 1: `ingest --force`

**Files:** Modify `src/ledgerlens/ingest.py`, `src/ledgerlens/cli.py`; Test `tests/test_ingest.py`, `tests/test_cli.py`

**Tier:** sonnet — resume behaviour must stay right.

**Interfaces:**
- Produces: `IngestState.forget(accession: str, collection: str) -> None`; `ingest_filings(..., chunker=chunk_section, force: bool = False) -> IngestReport`; CLI flag `ledgerlens ingest --force`.

With `force`, **all** given records are forgotten before the first filing is processed. That way a forced run stopped halfway is finished by a plain `ingest`.

- [ ] **Step 1: Write failing tests** (reuse the fakes in `tests/test_ingest.py`):
  - `test_force_reingests_done_filings`: ingest, then ingest with `force=True` → `ingested == 2`, `skipped == 0`, store count unchanged (no duplicates).
  - `test_interrupted_force_run_is_finished_by_a_plain_run`: after a normal ingest of two filings, a forced run whose dense embedder raises `DailyQuotaExceeded` on the second filing; then a plain run → `ingested == 1`, `skipped == 1`.
  - `test_forget_is_per_collection`: forgetting in collection `a` leaves `b` done.
  - CLI: `ingest --force` passes `force=True`.
- [ ] **Step 2:** `uv run pytest tests/test_ingest.py tests/test_cli.py` → new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** same command → PASS.
- [ ] **Step 5:** Commit `feat: ingest --force redoes filings already ingested`.

### Task 2: Check a collection's vectors when opening it

**Files:** Modify `src/ledgerlens/store.py`, `src/ledgerlens/cli.py`; Test `tests/test_store_schema.py` (new, unit), `tests/test_cli.py`

**Tier:** sonnet — touches ingest and search paths.

**Interfaces:**
- Produces: `class CollectionMismatch(ValueError)` in `store.py`; `QdrantStore.check_schema() -> None`.

`check_schema` reads the collection and raises `CollectionMismatch` unless it has a dense vector named `dense` with size `self.dim` and cosine distance, and a sparse vector named `bm25`. `ensure_collection` calls it for an existing collection **before** creating any payload index. `search` calls it first. The CLI turns the error into its message and exit code 1. A missing collection keeps today's 404 message.

- [ ] **Step 1: Write failing tests** using `QdrantClient(":memory:")` (no server):

```python
def test_wrong_dim_is_refused():
    client = QdrantClient(":memory:")
    QdrantStore(client, "c", 4).ensure_collection()
    with pytest.raises(CollectionMismatch, match=r"4.*8"):
        QdrantStore(client, "c", 8).check_schema()

def test_foreign_collection_is_refused_and_left_alone():
    client = QdrantClient(":memory:")
    client.create_collection("other", vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE))
    with pytest.raises(CollectionMismatch, match="other"):
        QdrantStore(client, "other", 4).ensure_collection()
    assert client.count("other").count == 0
```

  Also: a matching collection passes; CLI `ingest` and `search` on a mismatch exit 1 and name the collection and `EMBED_DIM`.
- [ ] **Step 2:** `uv run pytest tests/test_store_schema.py tests/test_cli.py` → FAIL.
- [ ] **Step 3: Implement.** CLI fakes of the store may need a no-op `check_schema`.
- [ ] **Step 4:** `uv run pytest` and `uv run pytest -m integration` → PASS.
- [ ] **Step 5:** Commit `feat: refuse a Qdrant collection with the wrong vectors`.

### Task 3: Monthly cap for Cohere

**Files:** Modify `src/ledgerlens/ratelimit.py`, `src/ledgerlens/rerank.py`, `src/ledgerlens/config.py`, `.env.example`; Test `tests/test_ratelimit.py`, `tests/test_rerank.py`

**Tier:** sonnet — quota accounting.

**Interfaces:**
- Produces: `class MonthlyQuotaExceeded(DailyQuotaExceeded)`, message `monthly quota exceeded for '<name>'`; `RateLimiter(..., monthly_cap: int | None = None)`; `Settings.cohere_per_month: PositiveInt = 1000` (`# COHERE_PER_MONTH=1000` in `.env.example`).

The month's count is the sum of the stored day counts whose date starts with `YYYY-MM` of `today()`. The state file format does not change. Because the new error is a subclass, `with_retry` doesn't retry it and `CohereReranker` already turns it into `RerankQuotaExceeded`. The count is local: it can't see calls made with the key elsewhere, so a server 429 still applies.

- [ ] **Step 1: Write failing tests:** state `{"x": {"2026-11-30": 9, "2026-12-01": 2, "2026-12-04": 1}}`, `today` = 2026-12-05: `monthly_cap=3` raises `MonthlyQuotaExceeded` without sleeping; `monthly_cap=4` allows one call then raises; `today` = 2027-01-01 allows again. A capped `CohereReranker` raises `RerankQuotaExceeded` with 0 client calls, **but still returns cached results**. `from_settings` sets `monthly_cap == s.cohere_per_month`.
- [ ] **Step 2:** `uv run pytest tests/test_ratelimit.py tests/test_rerank.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** same → PASS.
- [ ] **Step 5:** Commit `feat: count Cohere calls against a monthly cap`.

### Task 4: Fix J&J figures and add notes

**Files:** Modify `config/metrics.yaml`, `src/ledgerlens/config.py`, `src/ledgerlens/numbers/facts.py`; Test `tests/numbers/test_facts.py`, `tests/test_config.py`

**Tier:** sonnet — wrong figures would poison the number questions.

**Interfaces:**
- Produces: `MetricDef.notes: dict[str, dict[int, str]]` (ticker → fiscal year → note, default empty); `FactRow.note: str | None = None` (last field); `facts` table column `note VARCHAR` (last).

Config changes, verbatim:

```yaml
  # under revenue
    notes:
      JNJ:
        2020: "As first reported, including the consumer health business separated in 2023; later years exclude it. Not comparable with later years."
  # under rd_expense
    overrides:
      # J&J's ResearchAndDevelopmentExpense tag holds only small acquired-research amounts (0 in FY2021-2022).
      JNJ: [ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost]
    notes:
      JNJ:
        2020: "As first reported, including the consumer health business separated in 2023; later years exclude it. Not comparable with later years."
```

- [ ] **Step 1: Write failing tests:** `extract_facts` puts the note on exactly the configured ticker and year (None elsewhere, and on a row with `value=None`); the DuckDB table has the `note` column; the real metric map gives JNJ only the `...ExcludingAcquiredInProcessCost` tag for `rd_expense`.
- [ ] **Step 2:** `uv run pytest tests/numbers tests/test_config.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** same → PASS.
- [ ] **Step 5: Reload real data:** `uv run ledgerlens load-numbers`, then query `data/numbers.duckdb`. Expected J&J `rd_expense` FY2020-2024 in billions: 12.159, 14.277, 14.135, 15.085, 17.232; revenue 82.584, 78.740, 79.990, 85.159, 88.821; notes on exactly two rows; 400 rows.
- [ ] **Step 6:** Commit `fix: use J&J's real R&D tag and note figures that are not comparable`.

### Task 5: `ragprobe` package and question file

**Files:** Create `packages/ragprobe/pyproject.toml`, `README.md`, `src/ragprobe/{__init__.py,questions.py,py.typed}`, `tests/test_probe_questions.py`; Modify root `pyproject.toml`, `.github/workflows/ci.yml`, `CLAUDE.md`, `uv.lock`

**Tier:** sonnet — workspace wiring.

**Interfaces:**
- Produces in `ragprobe.questions`:

```python
QuestionType = Literal["text", "numbers", "multi_step", "unanswerable"]

class Passage(BaseModel):        # extra="forbid" on both models
    doc_id: str
    section: str
    quote: str                   # 40 to 800 characters

class Question(BaseModel):
    id: str
    type: QuestionType
    question: str
    dev: bool = False
    reviewed: bool = False
    answer: str | None = None
    evidence: list[list[Passage]] = []   # groups; passages in a group are alternatives
    required_facts: list[str] = []
    sql: str | None = None
    expected: float | str | None = None
    unit: str | None = None
    metadata: dict[str, Any] = {}

def load_questions(path: Path) -> list[Question]
def save_questions(path: Path, questions: list[Question]) -> None   # one JSON per line, defaults omitted, atomic
def questions_digest(questions: list[Question]) -> str   # sha256 over id, question and evidence, order-independent
```

Required by type: `text` → `answer`, at least one non-empty evidence group; `numbers` → `sql`, `expected`; `multi_step` → `answer`, at least 2 `required_facts`; `unanswerable` → no `answer`, `evidence`, `sql` or `expected`.

Root `pyproject.toml`: add `ragprobe` to dependencies; add

```toml
[tool.uv.workspace]
members = ["packages/ragprobe"]

[tool.uv.sources]
ragprobe = { workspace = true }
```

set `testpaths = ["tests", "packages/ragprobe/tests"]` and mypy `files = ["src", "packages/ragprobe/src"]`. CI and `CLAUDE.md` run `uv run mypy` (no path). `ragprobe`'s `pyproject.toml`: name `ragprobe`, version `0.1.0`, `requires-python = ">=3.12"`, dependencies `["pydantic>=2"]`, same `uv_build` backend as the root.

- [ ] **Step 1: Write failing tests:** round trip save/load; each missing required field per type is rejected; a 39-character quote is rejected; unknown key rejected; `load_questions` on a file whose 3rd line is bad JSON raises `ValueError` mentioning `line 3`; duplicate id raises naming the id and line; blank lines are skipped; digest ignores `reviewed` and order but changes with a quote; `test_ragprobe_never_imports_ledgerlens` scans every `.py` in `src/ragprobe`.
- [ ] **Step 2:** `uv sync`, `uv run pytest packages/ragprobe/tests` → FAIL.
- [ ] **Step 3: Implement.** README: what it does, question format, a 10-line usage example.
- [ ] **Step 4:** `uv sync --locked`, `uv run pytest`, `uv run mypy` → PASS.
- [ ] **Step 5:** Commit `feat: ragprobe package with a checked question file`.

### Task 6: Finding quotes and scoring retrieval

**Files:** Create `packages/ragprobe/src/ragprobe/{evidence.py,metrics.py}`, `tests/test_probe_evidence.py`

**Tier:** sonnet — offset mapping and fuzzy matching.

**Interfaces:**
- Produces:

```python
# evidence.py
@dataclass(frozen=True)
class Span:  doc_id: str; section: str; start: int; end: int     # [start, end) in the section text
SectionText = Callable[[str, str], str | None]                   # (doc_id, section)
class EvidenceNotFound(ValueError): ...                          # message lists every failing question id and quote start
def locate(quote: str, text: str) -> list[tuple[int, int]]
def resolve_evidence(questions: list[Question], section_text: SectionText) -> dict[str, list[list[Span]]]

# metrics.py
MIN_OVERLAP = 40
def is_relevant(retrieved: Span, gold: Span) -> bool
def score(retrieved: list[Span], groups: list[list[Span]]) -> dict[str, float]   # keys "recall@5", "recall@10", "rr"
```

`locate` compares normalised text (whitespace runs → one space; curly quotes → straight; en/em dashes → `-`; case ignored) and returns **all** matches as offsets into the original text. If there are none, one fuzzy fallback with `difflib.SequenceMatcher(autojunk=False)`: anchor on the longest matching block, take the window of the quote's length around it, accept if `ratio() >= 0.9`; otherwise `[]`. A passage may resolve to several spans; they join its group.

- [ ] **Step 1: Write failing tests:**
  - `locate('The company\'s "supply chain" - a risk', 'x The company’s “supply\n\nchain” — a  risk y')` returns one span whose original slice starts `The` and ends `risk`.
  - A quote occurring twice returns two spans. A 100-character quote with 2 changed characters is found; an unrelated quote returns `[]`.
  - `is_relevant`: other doc or section → False; 39 characters of overlap with a 100-character gold span → False, 40 → True; a 30-character gold span fully covered → True.
  - `score`: groups A and B; A hit at rank 2, B at rank 7 → `recall@5 == 0.5`, `recall@10 == 1.0`, `rr == 0.5`. Either alternative covers its group. Nothing relevant → all 0. Hit only at rank 11 → all 0.
  - `resolve_evidence` raises `EvidenceNotFound` naming **both** of two bad questions; non-`text` questions without evidence are skipped; an unknown section counts as not found.
- [ ] **Step 2:** `uv run pytest packages/ragprobe/tests` → FAIL.
- [ ] **Step 3: Implement.** Keep an index list from each normalised character to its original offset.
- [ ] **Step 4:** same → PASS.
- [ ] **Step 5:** Commit `feat: ragprobe finds gold quotes and scores retrieval`.

### Task 7: Runs, reports and comparison

**Files:** Create `packages/ragprobe/src/ragprobe/{runs.py,__main__.py}`, `tests/test_probe_runs.py`; Modify `__init__.py`, `README.md`

**Tier:** sonnet — scoped module from a spec.

**Interfaces:**
- Consumes: Task 5 and 6 names.
- Produces in `ragprobe.runs`:

```python
class QuestionResult(BaseModel): id: str; scores: dict[str, float]; retrieved: list[Span]
class RunResult(BaseModel):
    name: str; config: dict[str, Any]; digest: str
    metrics: dict[str, float]            # "recall@5", "recall@10", "mrr": means over questions
    questions: list[QuestionResult]
Retrieve = Callable[[Question], list[Span]]
def run_retrieval(name: str, config: dict[str, Any], questions: list[Question],
                  retrieve: Retrieve, section_text: SectionText) -> RunResult
def save_run(run: RunResult, path: Path) -> None     # atomic
def load_run(path: Path) -> RunResult
def markdown_table(runs: list[RunResult]) -> str     # | Setup | Questions | recall@5 | recall@10 | MRR |, 3 decimals
class Change(BaseModel): id: str; metric: str; before: float; after: float
class Comparison(BaseModel): deltas: dict[str, float]; worse: list[Change]; better: list[Change]
def compare(base: RunResult, new: RunResult) -> Comparison
```

`run_retrieval` uses only `text` questions, raises `ValueError` if there are none, resolves **all** evidence before the first `retrieve` call (so a bad quote costs no quota), and lets errors from `retrieve` propagate. `compare` raises `ValueError` if digests differ. `python -m ragprobe compare BASE.json NEW.json` prints the deltas and the worse questions; exit 1 if any question got worse.

- [ ] **Step 1: Write failing tests** with a fake corpus and retriever: means are correct for 2 questions; no `text` questions raises; with one unfindable quote `retrieve` is never called; save/load round trip; table has one row per run; `compare` lists a question whose `rr` fell from 1.0 to 0.5 in `worse`; different digests raise; the CLI exit codes 0 and 1.
- [ ] **Step 2:** `uv run pytest packages/ragprobe/tests` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** `uv run pytest`, `uv run mypy` → PASS.
- [ ] **Step 5:** Commit `feat: ragprobe runs, report table and run comparison`.

### Task 8: Connect LedgerLens and check the questions

**Files:** Create `src/ledgerlens/evaluation/{__init__.py,corpus.py,checks.py,cli.py}`, `tests/evaluation/{test_eval_corpus.py,test_eval_checks.py}`; Modify `src/ledgerlens/cli.py` (register the commands), `.gitignore` (`eval/review.md`)

**Tier:** sonnet — multi-file integration.

**Interfaces:**
- Consumes: `read_manifest`, `split_10k`, `Retriever.search(query, filters, k, candidates)`, `Filters`, `facts.note` (Task 4), `ragprobe`.
- Produces:

```python
# corpus.py
class StaleIndex(RuntimeError): ...
class Corpus:
    def __init__(self, records: list[FilingRecord], data_dir: Path) -> None
    def section_text(self, accession: str, item: str) -> str | None      # parses a filing once, on first use
    def url(self, accession: str) -> str | None
def retrieval_function(retriever: Retriever, corpus: Corpus, *, use_filters: bool = True,
                       k: int = 10, candidates: int = 30) -> ragprobe.runs.Retrieve

# checks.py
def check_questions(questions: list[Question], corpus: Corpus, numbers_db: Path) -> list[str]   # problems, "<id>: ..."
def review_sheet(questions: list[Question], corpus: Corpus) -> str                              # unreviewed only
```

`retrieval_function` takes filters from `metadata["tickers"]` and `metadata["years"]`, maps each hit to `Span(chunk.accession, chunk.item, chunk.start_char, chunk.end_char)`, and raises `StaleIndex` (message names the filing and `ledgerlens ingest --force`) if `corpus.section_text(...)[start:end] != chunk.text`.

`check_questions` reports:
- a quote that `locate` can't find;
- a `text` question without non-empty `metadata.tickers` and `metadata.years`, or whose evidence filing is not of one of them;
- for `numbers`: `sql` that is not a single `SELECT` (DuckDB opened read-only), a result that isn't 1 row × 1 column or is NULL, or one that differs from `expected` (numbers: relative tolerance 1e-6; strings: equal);
- a **dependence on a noted figure**: run the SQL again on an in-memory copy of `facts` where `value` is NULL wherever `note` is set; if the result changes and `metadata.allow_noted` is not true, report it. (`allow_noted` is only for plain look-ups of that figure.)

Commands (typer group `questions`, file default `eval/questions.jsonl`):
- `ledgerlens questions check` — prints counts by type, dev and reviewed, then problems; exit 1 if any.
- `ledgerlens questions review` — writes `eval/review.md`: per unreviewed question its id, question, answer or expected value and SQL, required facts, and each quote in bold inside 300 characters of surrounding text with the filing link.
- `ledgerlens questions approve ID...` — sets `reviewed` on those ids; an unknown id changes nothing and exits 1.

- [ ] **Step 1: Write failing tests** with `tests/fixtures/mini_10k.html` and a temp DuckDB built by `load_facts_duckdb`:
  - `test_stale_chunk_raises`: a hit whose text differs from the parsed slice raises `StaleIndex` mentioning `--force`.
  - filters are passed from metadata, and are None with `use_filters=False`.
  - one problem each for: missing quote, evidence outside the question's years, wrong `expected`, `DELETE` statement, noted-figure dependence (and none with `allow_noted`).
  - review sheet contains the quote and URL and omits reviewed questions; `approve` behaviour.
- [ ] **Step 2:** `uv run pytest tests/evaluation` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** `uv run pytest`, `uv run mypy` → PASS.
- [ ] **Step 5:** Commit `feat: check and review test questions against the filings`.

### Task 9: `ledgerlens eval-retrieval`

**Files:** Modify `src/ledgerlens/evaluation/cli.py`, `src/ledgerlens/rerank.py`; Test `tests/evaluation/test_eval_cli.py`, `tests/test_rerank.py`

**Tier:** sonnet — error handling across several services.

**Interfaces:**
- Consumes: `build_retriever(s, cache, mode, rerank)`, `QdrantStore.check_schema`, `retrieval_function`, `run_retrieval`, `save_run`, `markdown_table`.
- Produces: `ledgerlens eval-retrieval [--setup NAME]... [--dev] [--no-filters] [--include-unreviewed] [--collection C] [--questions PATH] [--out eval/results]`.

Setups, in this order (`--setup` default: all four):

| name | mode | rerank |
|---|---|---|
| `dense` | dense | none |
| `hybrid` | hybrid | none |
| `hybrid-cohere` | hybrid | cohere |
| `hybrid-local` | hybrid | local |

Never `auto`: a run must use one reranker. Each setup writes `<out>/<file>.json`, where `<file>` is the setup name plus `-dev`, `-nofilter` and `-draft` (for `--include-unreviewed`) as used. `config` records mode, reranker and model names, embedding model, collection, filters, k=10, candidates=30. At the end, print the table and write it to `<out>/<same suffixes, base name baseline>.md` from the setups that succeeded.

A setup stopped by `RerankQuotaExceeded`, `DailyQuotaExceeded` or `ModelUnavailable` writes nothing, prints why and "re-run later: finished calls are cached", and the next setup runs; exit code 1 at the end. `StaleIndex`, `CollectionMismatch`, `EvidenceNotFound`, a missing Cohere key (only if a Cohere setup was asked for) and Qdrant errors stop the whole command with a message, not a traceback. No reviewed `text` question → exit 1 with "No approved text questions. Run `ledgerlens questions review`."

`LocalReranker` raises `ModelUnavailable` (from `embed.py`) when its model can't be loaded.

- [ ] **Step 1: Write failing tests** (fake `build_retriever`, as `tests/test_cli.py` does): four result files and a four-row table; Cohere quota on question 2 → no `hybrid-cohere.json`, the other three exist, exit 1; zero approved questions → exit 1, no files; `--dev --include-unreviewed` filenames end `-dev-draft`; `StaleIndex` → exit 1 with `--force` in the output; local model load failure raises `ModelUnavailable`.
- [ ] **Step 2:** `uv run pytest tests/evaluation tests/test_rerank.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy` → PASS.
- [ ] **Step 5:** Commit `feat: measure retrieval for four setups`.

### Task 10: Draft the questions

**Files:** Create `eval/questions.jsonl`

**Tier:** opus — question quality decides whether every later number means anything.

**Interfaces:**
- Consumes: the question format (Task 5), `Corpus.section_text`, `ledgerlens questions check` (Task 8), `data/numbers.duckdb`.

Rules:
- Ids `text-001`, `num-001`, `multi-001`, `none-001`. All `reviewed: false`.
- 40 `text` (4 per company, all 5 years covered, Items 1, 1A, 7, 7A and 8 all used, at most half from 1A); 30 `numbers` (about 10 look-ups, 10 growth/difference/ratio, 10 cross-company; all 8 metrics used); 20 `multi_step` (3 to 5 `required_facts` each); 10 `unanswerable` (company or year out of scope, a figure no filing gives, a NULL metric, a forecast).
- Dev set: 12 / 9 / 6 / 3, spread across companies.
- Every question names the company and fiscal year and has one clear answer. It must make sense to someone who hasn't seen the quote, and not copy the quote's wording.
- Quotes are copied from `section_text` output, never retyped from memory. If the same fact is stated elsewhere in the same filing, add it as an alternative in the same group.
- Draft from the filing text only. **Never run search or retrieval to pick or adjust questions** (that would bias the test toward what retrieval already finds).
- Cross-company number questions must say how missing values are treated, and that fiscal year ends differ.

- [ ] **Step 1:** Draft the 40 `text` questions; run `uv run ledgerlens questions check` → no problems. Commit `test: draft text questions`.
- [ ] **Step 2:** Draft the other 60; check → no problems; counts match the rules. Commit `test: draft number, multi-step and unanswerable questions`.
- [ ] **Step 3: Smoke run (not the baseline):** `uv run ledgerlens eval-retrieval --setup hybrid --include-unreviewed --out <scratch folder>` → runs without `StaleIndex`. Do not edit questions based on its scores.
- [ ] **Step 4:** `uv run ledgerlens questions review`, then hand `eval/review.md` to the owner and **stop**.

### Task 11: Owner review, baseline and write-up

**Files:** Modify `eval/questions.jsonl`, `README.md`, `docs/memory/{index,features-built,roadmap,decisions,gotchas}.md`; Create `eval/results/*.json`, `eval/results/baseline.md`

**Tier:** sonnet — run, report and explain.

- [ ] **Step 1 (owner, about 5-8 hours):** For each question in `eval/review.md`: approve (`uv run ledgerlens questions approve text-001`), ask for an edit, or reject. Rejected questions are replaced and reviewed again. The baseline needs all `text` questions reviewed; the rest may follow later.
- [ ] **Step 2:** `uv run ledgerlens questions check` → no problems. Commit `test: owner-reviewed questions`.
- [ ] **Step 3:** Run in the background: `uv run ledgerlens eval-retrieval`. The local reranker downloads about 1 GB the first time; if the download stalls, set `HF_HUB_DISABLE_XET=1`. Expected: four result files and `eval/results/baseline.md`. Cohere uses at most about 40 new calls.
- [ ] **Step 4:** Run it again → identical metrics, no new Cohere calls (count in `data/ratelimit.json` unchanged).
- [ ] **Step 5:** Put the table in the README with: question count, filters on, what changed between setups, which questions fail and why (read at least 5 misses), and how it compares with the target recall@10 ≥ 0.8. If a choice made no difference, say so. Update the memory notes.
- [ ] **Step 6:** Commit `docs: retrieval baseline results`.
