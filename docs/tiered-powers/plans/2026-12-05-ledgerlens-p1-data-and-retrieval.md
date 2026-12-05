# LedgerLens Phases 1–2 (Data + Retrieval) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use tiered-powers:subagent-driven-development (recommended) or tiered-powers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Download 50 SEC 10-K filings, load their key financial numbers into DuckDB, chunk and index their text in Qdrant with hybrid search and reranking, and expose it all through a `ledgerlens` CLI ending in `ledgerlens search "..."`.

**Architecture:** A plain-Python package `src/ledgerlens/` with one module per responsibility. SEC access, embeddings and reranking sit behind small protocols so tests use fakes and never touch the network. Every external call goes through one disk cache and one rate limiter, because the project runs on free tiers. Ingestion is resumable: stable chunk IDs plus a per-filing "done" record.

**Tech Stack:** Python 3.12, uv, edgartools, httpx, BeautifulSoup + lxml, DuckDB, google-genai (Gemini embeddings), fastembed (BM25 sparse + local `BAAI/bge-reranker-base` cross-encoder), cohere, qdrant-client, pydantic-settings, PyYAML, typer, pytest, ruff, mypy.

**Spec:** `docs/specs/2026-12-05-ledgerlens-design.md` (read sections 5, 6, 7.1, 7.2 and 8.3 before starting).

## Global Constraints

- Python 3.12. Dependencies are managed with `uv` only (`uv add`, `uv run`).
- **Free tiers only, for now.** Every API rate limit, model name and key comes from `Settings` (`.env`), never hard-coded. Switching to a paid key must be a `.env` change only.
- Every call to Gemini, Cohere or SEC goes through `DiskCache` (where results are reusable) and a `RateLimiter`.
- SEC: send `User-Agent` from `SEC_USER_AGENT` (name + email, from `.env`), and make at most 8 requests per second (SEC's limit is 10).
- Embeddings: `gemini-embedding-001`, `output_dimensionality=768`, `task_type` `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for queries.
- Data scope: tickers AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA, JPM, JNJ, XOM, WMT; fiscal years 2020–2024; form `10-K` only (no `10-K/A`).
- `fiscal_year` = the calendar year of the filing's period-of-report date (Apple FY ends Sep 2024 → 2024; Walmart FY ends Jan 2024 → 2024, matching Walmart's own naming).
- A metric a company doesn't report is stored as NULL, never 0.
- Retrieval, chunking and evaluation code is plain Python. No LangChain or LlamaIndex.
- Unit tests make **no network calls**. Tests that need a running Qdrant are marked `@pytest.mark.integration` and skipped by default.
- Secrets live only in `.env` (git-ignored). `.env.example` is committed with blank values.
- Qdrant ≥ 1.10 (the Query API with RRF fusion is required). Pin the current stable 1.x image tag in `docker-compose.yml`.
- `ruff check`, `ruff format --check`, `mypy src` and `pytest` must pass at every commit.

## Review Focus

1. **A filing is missing** for a company or year: download logs it, records it as missing, and continues. One gap never stops the run. *(test in Task 3)*
2. **A free-tier quota runs out mid-ingest** (HTTP 429, or the daily cap is reached): retries with backoff on 429. When the daily cap is reached, it stops cleanly with a message saying to re-run tomorrow, and nothing already stored is lost. *(tests in Tasks 2 and 10)*
3. **Ingest is interrupted and re-run:** no duplicate points in Qdrant, and finished filings are skipped. *(test in Task 10)*
4. **Table-of-contents duplicates and odd heading formats** (`ITEM 1A.`, `Item 1A:`, `Item&nbsp;1A`): the splitter returns the real body sections, not the table-of-contents lines. *(test in Task 4)*
5. **A metric that doesn't apply** (JPM R&D, JPM operating income): stored as NULL with no crash, and other metrics for that company still load. *(test in Task 5)*

---

## File Structure

```
pyproject.toml              deps, ruff/mypy/pytest config, `ledgerlens` script entry
.env.example  .gitignore  README.md
docker-compose.yml          qdrant service (volume ./qdrant_storage)
.github/workflows/ci.yml    lint + types + unit tests
config/companies.yaml       10 tickers + fiscal year range
config/metrics.yaml         metric → XBRL tags (+ per-ticker overrides)
src/ledgerlens/
  config.py                 Settings, load_companies(), load_metric_map()
  models.py                 FilingRecord, Section, Chunk, Filters, SearchHit
  cache.py                  DiskCache (SQLite)
  ratelimit.py              RateLimiter, DailyQuotaExceeded, with_retry()
  sec/download.py           FilingSource protocol, EdgarSource, download_filings()
  sec/sections.py           html_to_text(), split_10k()
  numbers/facts.py          extract_facts(), load_facts_duckdb()
  chunking.py               chunk_section()
  embed.py                  GeminiEmbedder, Bm25Embedder
  store.py                  QdrantStore
  rerank.py                 Reranker protocol, CohereReranker, LocalReranker, RerankQuotaExceeded
  retrieve.py               Retriever
  ingest.py                 IngestState, ingest_filings()
  cli.py                    typer app: download, load-numbers, ingest, search
tests/  (mirrors src; fixtures in tests/fixtures/)
data/   (git-ignored: raw/, cache.db, state.db, numbers.duckdb)
```

### Shared models (`src/ledgerlens/models.py`, created in Task 1, used everywhere)

```python
@dataclass(frozen=True)
class FilingRecord:
    ticker: str; company: str; cik: str
    fiscal_year: int; period_end: date
    accession: str; url: str; html_path: str   # relative to DATA_DIR

@dataclass(frozen=True)
class Section:
    accession: str; ticker: str; fiscal_year: int
    item: str          # normalised, e.g. "1A", "7"
    title: str         # e.g. "Risk Factors"
    text: str
    url: str

@dataclass(frozen=True)
class Chunk:
    id: str            # uuid5 string, see Task 6
    accession: str; ticker: str; fiscal_year: int
    item: str; title: str; url: str
    text: str
    start_char: int; end_char: int   # offsets into Section.text
    strategy: str                    # e.g. "fixed500"

@dataclass(frozen=True)
class Filters:
    tickers: list[str] | None = None
    years: list[int] | None = None
    items: list[str] | None = None

@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
```

---

### Task 1: Project skeleton, config and CI

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `README.md`, `docker-compose.yml`, `.github/workflows/ci.yml`, `config/companies.yaml`, `src/ledgerlens/__init__.py`, `src/ledgerlens/config.py`, `src/ledgerlens/models.py`
- Test: `tests/test_config.py`

**Tier:** sonnet — boilerplate across many files plus version choices.

**Interfaces:**
- Produces: `Settings` (pydantic-settings, reads `.env`), `get_settings() -> Settings` (cached), `Company(ticker: str, name: str)` dataclass, `load_companies(path: Path = Path("config/companies.yaml")) -> tuple[list[Company], range]`, and the models above.

`Settings` fields (env var names = upper-case field names), with defaults:
`gemini_api_key: str | None = None`, `cohere_api_key: str | None = None`, `sec_user_agent: str | None = None`, `qdrant_url = "http://localhost:6333"`, `data_dir = Path("data")`, `embed_model = "gemini-embedding-001"`, `embed_dim = 768`, `embed_batch = 100`, `embed_per_minute = 100`, `embed_per_day = 1000`, `cohere_model = "rerank-v3.5"`, `cohere_per_minute = 10`, `sec_per_second = 8`, `collection = "chunks_fixed500"`, `reranker: Literal["none","cohere","local","auto"] = "auto"`, `local_reranker_model = "BAAI/bge-reranker-base"`.

`config/companies.yaml`:
```yaml
fiscal_years: {first: 2020, last: 2024}
companies:
  - {ticker: AAPL, name: Apple}
  - {ticker: MSFT, name: Microsoft}
  - {ticker: GOOGL, name: Alphabet}
  - {ticker: AMZN, name: Amazon}
  - {ticker: NVDA, name: NVIDIA}
  - {ticker: TSLA, name: Tesla}
  - {ticker: JPM, name: JPMorgan Chase}
  - {ticker: JNJ, name: Johnson & Johnson}
  - {ticker: XOM, name: ExxonMobil}
  - {ticker: WMT, name: Walmart}
```

- [ ] **Step 1:** Run `git init`, `uv init --package --name ledgerlens --python 3.12`, then `uv add edgartools httpx beautifulsoup4 lxml duckdb google-genai fastembed cohere qdrant-client pydantic-settings pyyaml typer` and `uv add --dev pytest ruff mypy types-PyYAML`. Add the `[project.scripts] ledgerlens = "ledgerlens.cli:app"` entry, ruff (line length 100), mypy (`strict = true` for `src`), and pytest (`markers = ["integration: needs running Qdrant"]`, `addopts = "-m 'not integration'"`) config.
- [ ] **Step 2:** Write `.gitignore` (`.env`, `data/`, `qdrant_storage/`, `.venv/`, caches), `.env.example` (every `Settings` field that has no safe default, blank), `docker-compose.yml` (a single `qdrant` service, ports 6333/6334, volume `./qdrant_storage:/qdrant/storage`), and a stub `README.md` (one paragraph + "Setup" with `uv sync`, `docker compose up -d`, copy `.env.example` → `.env`).
- [ ] **Step 3: Write the failing tests** in `tests/test_config.py`:

```python
def test_load_companies_reads_ten_tickers_and_years():
    companies, years = load_companies()
    assert [c.ticker for c in companies][:3] == ["AAPL", "MSFT", "GOOGL"]
    assert len(companies) == 10
    assert list(years) == [2020, 2021, 2022, 2023, 2024]

def test_settings_defaults_without_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    s = Settings()
    assert s.embed_model == "gemini-embedding-001" and s.embed_dim == 768
    assert s.reranker == "auto" and s.gemini_api_key is None

def test_settings_reads_env(monkeypatch):
    monkeypatch.setenv("EMBED_PER_DAY", "5000")
    assert Settings().embed_per_day == 5000
```

- [ ] **Step 4:** Run `uv run pytest tests/test_config.py -v`. Expected: FAIL (import error).
- [ ] **Step 5:** Implement `config.py` and `models.py`. `load_companies` resolves the path relative to the repo root (the parent of `src/`) when it's relative, so the tests pass from any working directory.
- [ ] **Step 6:** Run `uv run pytest -v && uv run ruff check . && uv run ruff format --check . && uv run mypy src`. Expected: all pass.
- [ ] **Step 7:** Write `.github/workflows/ci.yml`: on push and pull_request, `astral-sh/setup-uv`, `uv sync`, then the four commands from Step 6.
- [ ] **Step 8: Commit** with the message `chore: project skeleton, config, CI`.

---

### Task 2: Disk cache and rate limiter

**Files:**
- Create: `src/ledgerlens/cache.py`, `src/ledgerlens/ratelimit.py`
- Test: `tests/test_cache.py`, `tests/test_ratelimit.py`

**Tier:** sonnet — timing logic and persisted counters.

**Interfaces:**
- Produces:
  - `DiskCache(path: Path)`, `get(namespace: str, key: dict[str, Any]) -> Any | None`, `set(namespace: str, key: dict[str, Any], value: Any) -> None`. SQLite table `(namespace, key_hash, value_json)`. `key_hash` = sha256 of `json.dumps(key, sort_keys=True)`. Values must be JSON-serialisable.
  - `RateLimiter(max_calls: int, period_s: float, daily_cap: int | None = None, state_path: Path | None = None, name: str = "default", clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep, today: Callable[[], date] = date.today)`, `acquire() -> None`. A sliding window: if `max_calls` calls happened in the last `period_s`, sleep until the oldest one leaves the window. The daily count is persisted in a JSON file at `state_path` (`{name: {date_iso: count}}`). When the count reaches `daily_cap`, `acquire()` raises `DailyQuotaExceeded(name)` without sleeping.
  - `with_retry(fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 2.0, is_retryable: Callable[[Exception], bool], sleep=time.sleep) -> T`. Exponential backoff (`base_delay * 2**i`). Re-raises the last error, or immediately when `is_retryable` is False. `DailyQuotaExceeded` is never retried.

- [ ] **Step 1: Write the failing tests:**

```python
def test_cache_roundtrip_and_key_order(tmp_path):
    c = DiskCache(tmp_path / "c.db")
    c.set("emb", {"model": "m", "text": "hi"}, [0.1, 0.2])
    assert c.get("emb", {"text": "hi", "model": "m"}) == [0.1, 0.2]
    assert c.get("emb", {"text": "other", "model": "m"}) is None
    assert DiskCache(tmp_path / "c.db").get("emb", {"model": "m", "text": "hi"}) == [0.1, 0.2]  # persists

def test_limiter_sleeps_when_window_full():
    t = [0.0]; slept = []
    rl = RateLimiter(2, 60, clock=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s)))
    rl.acquire(); rl.acquire(); rl.acquire()
    assert slept == [pytest.approx(60.0)]

def test_daily_cap_persists_and_raises(tmp_path):
    st = tmp_path / "rl.json"
    RateLimiter(100, 60, daily_cap=2, state_path=st, name="gemini").acquire()
    rl2 = RateLimiter(100, 60, daily_cap=2, state_path=st, name="gemini")
    rl2.acquire()
    with pytest.raises(DailyQuotaExceeded):
        rl2.acquire()

def test_with_retry_backs_off_then_succeeds():
    calls = []; slept = []
    def fn():
        calls.append(1)
        if len(calls) < 3: raise RuntimeError("429")
        return "ok"
    assert with_retry(fn, is_retryable=lambda e: "429" in str(e), sleep=slept.append) == "ok"
    assert slept == [2.0, 4.0]

def test_with_retry_does_not_retry_quota():
    def fn(): raise DailyQuotaExceeded("gemini")
    with pytest.raises(DailyQuotaExceeded):
        with_retry(fn, is_retryable=lambda e: True, sleep=lambda s: pytest.fail("slept"))
```

- [ ] **Step 2:** Run `uv run pytest tests/test_cache.py tests/test_ratelimit.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement both modules to the interfaces above.
- [ ] **Step 4:** Run the same tests plus ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: disk cache, rate limiter, retry`.

---

### Task 3: Download 10-K filings

**Files:**
- Create: `src/ledgerlens/sec/__init__.py`, `src/ledgerlens/sec/download.py`
- Test: `tests/sec/test_download.py`

**Tier:** sonnet — third-party API integration with a protocol seam.

**Interfaces:**
- Consumes: `Settings`, `Company`, `FilingRecord`, `RateLimiter`.
- Produces:
  - `class FilingSource(Protocol)`: `find_10k(ticker: str, fiscal_year: int) -> FilingMeta | None` and `fetch_html(meta: FilingMeta) -> str`. `FilingMeta` is a dataclass with `(ticker, company, cik, fiscal_year, period_end: date, accession, url)`.
  - `EdgarSource(user_agent: str, limiter: RateLimiter)`. It calls `edgar.set_identity(user_agent)`, then `edgar.Company(ticker).get_filings(form="10-K", amendments=False)`, and picks the filing whose `period_of_report` year equals `fiscal_year` (the latest filed, if there are several). `fetch_html` returns `filing.html()`. Call `limiter.acquire()` before each network call. Check the installed edgartools version's attribute names, because the API changes between versions.
  - `download_filings(companies: list[Company], years: range, data_dir: Path, source: FilingSource) -> DownloadReport`. `DownloadReport` has `downloaded: list[FilingRecord]`, `skipped: list[FilingRecord]` (already on disk) and `missing: list[tuple[str, int]]`. It writes HTML to `data_dir/raw/{ticker}/{fiscal_year}_{accession}.html` and appends records to `data_dir/raw/manifest.jsonl` (one JSON `FilingRecord` per line, no duplicates by accession). Also produces `read_manifest(data_dir: Path) -> list[FilingRecord]`.

- [ ] **Step 1: Write the failing tests** with a `FakeSource` that returns a `FilingMeta` for (AAPL, 2023) and (AAPL, 2024), `None` for (AAPL, 2022), and counts `fetch_html` calls:

```python
def test_download_writes_html_and_manifest(tmp_path):
    rep = download_filings([Company("AAPL", "Apple")], range(2022, 2025), tmp_path, FakeSource())
    assert {r.fiscal_year for r in rep.downloaded} == {2023, 2024}
    assert rep.missing == [("AAPL", 2022)]
    assert (tmp_path / rep.downloaded[0].html_path).read_text() == "<html>fake</html>"
    assert len(read_manifest(tmp_path)) == 2

def test_download_rerun_skips_existing(tmp_path):
    src = FakeSource()
    download_filings([Company("AAPL", "Apple")], range(2023, 2025), tmp_path, src)
    rep = download_filings([Company("AAPL", "Apple")], range(2023, 2025), tmp_path, src)
    assert rep.downloaded == [] and len(rep.skipped) == 2
    assert src.fetch_calls == 2
    assert len(read_manifest(tmp_path)) == 2
```

- [ ] **Step 2:** Run `uv run pytest tests/sec/test_download.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `download.py`. A `None` from `find_10k` and an exception from either method are both logged and added to `missing`, and the loop continues.
- [ ] **Step 4:** Run the tests, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: download 10-K filings via edgartools`.

---

### Task 4: Split a 10-K into Item sections

**Files:**
- Create: `src/ledgerlens/sec/sections.py`, `tests/fixtures/mini_10k.html`
- Test: `tests/sec/test_sections.py`

**Tier:** sonnet — parsing heuristics.

**Interfaces:**
- Consumes: `FilingRecord`, `Section`.
- Produces: `html_to_text(html: str) -> str` and `split_10k(html: str, record: FilingRecord) -> list[Section]`.

Approach:
- `html_to_text`: parse with BeautifulSoup and `lxml`, drop `script`, `style` and hidden `ix:header` elements, and put a newline after block elements (`p`, `div`, `tr`, `br`, `li`, `h1`–`h6`). Inside a table row, join cells with `" | "`. Replace `\xa0` with a space, collapse runs of spaces, and collapse 3+ newlines to 2.
- `split_10k`: find headings with a case-insensitive regex anchored at line start: `^\s*item\s*(1a|1b|1c|1|2|3|4|5|6|7a|7|8|9a|9b|9c|9|10|11|12|13|14|15|16)\s*[\.:\-—–]?\s*(.*)$`. Slice the text between consecutive matches. **For each item keep only the longest slice.** This drops table-of-contents entries. The title comes from the rest of the heading line, stripped, falling back to a built-in map (`"1A" → "Risk Factors"`, `"7" → "Management's Discussion and Analysis"`, etc.). Drop sections with fewer than 200 characters of body text.

`tests/fixtures/mini_10k.html`: a hand-written HTML file with a table of contents (`Item 1. Business ... 3`, `Item 1A. Risk Factors ... 10`, `Item 7. Management's Discussion ... 40` as table rows), then body headings in three different formats (`<p><b>ITEM 1. BUSINESS</b></p>`, `<p>Item&nbsp;1A: Risk Factors</p>`, `<div>Item 7. Management’s Discussion and Analysis</div>`). Each body section has ≥ 300 characters including a unique marker sentence (`MARKER-BUSINESS`, `MARKER-RISK`, `MARKER-MDA`), and Item 7 contains a small `<table>` with `Revenue | 100 | 120`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_split_finds_body_sections_not_toc(record):
    secs = split_10k(FIXTURE.read_text(encoding="utf-8"), record)
    assert [s.item for s in secs] == ["1", "1A", "7"]
    assert "MARKER-RISK" in secs[1].text and "MARKER-BUSINESS" not in secs[1].text
    assert secs[1].title.lower().startswith("risk factors")
    assert all(s.accession == record.accession and s.fiscal_year == record.fiscal_year for s in secs)

def test_table_cells_become_pipe_rows(record):
    mda = split_10k(FIXTURE.read_text(encoding="utf-8"), record)[2]
    assert "Revenue | 100 | 120" in mda.text

def test_html_to_text_handles_nbsp():
    assert "Item 1A" in html_to_text("<p>Item&nbsp;1A</p>")
```

- [ ] **Step 2:** Run `uv run pytest tests/sec/test_sections.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `sections.py` as described above.
- [ ] **Step 4:** Run the tests, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: split 10-K HTML into Item sections`.

---

### Task 5: XBRL financial facts into DuckDB

**Files:**
- Create: `config/metrics.yaml`, `src/ledgerlens/numbers/__init__.py`, `src/ledgerlens/numbers/facts.py`, `tests/fixtures/companyfacts_mini.json`
- Modify: `src/ledgerlens/config.py` (add `load_metric_map`)
- Test: `tests/numbers/test_facts.py`

**Tier:** sonnet — data-selection rules with real money figures.

**Interfaces:**
- Consumes: `Company`, `RateLimiter`, `DiskCache`, `Settings`.
- Produces:
  - `MetricDef(name: str, description: str, kind: Literal["duration","instant"], unit: str, tags: list[str], overrides: dict[str, list[str]])` and `load_metric_map(path=Path("config/metrics.yaml")) -> list[MetricDef]`.
  - `fetch_companyfacts(cik: str, user_agent: str, limiter: RateLimiter, cache: DiskCache) -> dict`. A GET to `https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:0>10}.json` with the `User-Agent` header, cached under namespace `companyfacts`.
  - `FactRow(ticker, company, fiscal_year: int, fiscal_year_end: date | None, metric, value: float | None, unit, source_accession: str | None, xbrl_tag: str | None)`.
  - `extract_facts(companyfacts: dict, company: Company, metrics: list[MetricDef], years: range) -> list[FactRow]`. Returns exactly `len(metrics) * len(years)` rows.
  - `load_facts_duckdb(rows: list[FactRow], metrics: list[MetricDef], db_path: Path) -> None`. Creates or replaces the tables `facts(ticker, company, fiscal_year, fiscal_year_end, metric, value, unit, source_accession, xbrl_tag, PRIMARY KEY (ticker, fiscal_year, metric))` and `metrics(metric, description, unit)`.

Selection rules for `extract_facts`, per metric and per year:
- Tags to try = `overrides[ticker]` if present, else `tags`, in order. The first tag that yields a value for that year wins.
- Use entries under `facts["us-gaap"][tag]["units"][unit]` with `form == "10-K"`.
- `duration` metrics need `start` and `end` 350–380 days apart. `instant` metrics have no `start`.
- `fiscal_year` = `end.year`.
- Several matching entries means the one with the latest `filed` wins (the restatement rule). Record its `accn` as `source_accession`.
- No match for any tag gives a row with `value=None`.

`config/metrics.yaml` metrics: `revenue` (duration, USD; tags `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`; override `JPM: [RevenuesNetOfInterestExpense]`), `net_income` (`NetIncomeLoss`), `operating_income` (`OperatingIncomeLoss`), `rd_expense` (`ResearchAndDevelopmentExpense`, `ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost`), `total_assets` (instant, `Assets`), `cash` (instant, `CashAndCashEquivalentsAtCarryingValue`), `total_liabilities` (instant, `Liabilities`), `operating_cash_flow` (`NetCashProvidedByUsedInOperatingActivities`). Each has a one-line `description`.

`tests/fixtures/companyfacts_mini.json`: a hand-written fixture for a fake ticker with `Revenues` FY2023 present twice (filed 2023-11-01 value 100, filed 2024-11-01 value 105, i.e. a restatement), a quarterly `Revenues` entry (90-day span, must be ignored), `Assets` instant for 2023, and no R&D tag at all.

- [ ] **Step 1: Write the failing tests:**

```python
def test_restated_value_latest_filed_wins():
    rows = extract_facts(FIX, CO, METRICS, range(2023, 2024))
    rev = next(r for r in rows if r.metric == "revenue")
    assert rev.value == 105 and rev.xbrl_tag == "Revenues"

def test_missing_metric_is_none_not_zero():
    rows = extract_facts(FIX, CO, METRICS, range(2023, 2024))
    rd = next(r for r in rows if r.metric == "rd_expense")
    assert rd.value is None
    assert len(rows) == len(METRICS)

def test_override_tags_used_for_jpm():
    m = next(m for m in load_metric_map() if m.name == "revenue")
    assert m.overrides["JPM"] == ["RevenuesNetOfInterestExpense"]

def test_duckdb_load_and_query(tmp_path):
    db = tmp_path / "n.duckdb"
    load_facts_duckdb(extract_facts(FIX, CO, METRICS, range(2023, 2024)), METRICS, db)
    con = duckdb.connect(str(db), read_only=True)
    assert con.execute("select value from facts where metric='revenue'").fetchone() == (105.0,)
    assert con.execute("select count(*) from facts where value is null").fetchone()[0] >= 1
```

- [ ] **Step 2:** Run `uv run pytest tests/numbers -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `facts.py` and `load_metric_map` following the rules above.
- [ ] **Step 4:** Run the tests, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: XBRL key metrics into DuckDB`.

---

### Task 6: Chunking

**Files:**
- Create: `src/ledgerlens/chunking.py`
- Test: `tests/test_chunking.py`

**Tier:** sonnet — packing algorithm with offset bookkeeping.

**Interfaces:**
- Consumes: `Section`, `Chunk`.
- Produces: `chunk_section(section: Section, max_chars: int = 2000, overlap_chars: int = 300, strategy: str = "fixed500") -> list[Chunk]` (2000 chars ≈ 500 tokens) and `chunk_id(accession: str, item: str, start_char: int, strategy: str) -> str` = `str(uuid5(NAMESPACE_URL, f"{accession}|{item}|{start_char}|{strategy}"))`.

Approach: split `section.text` into paragraphs on blank lines, keeping each paragraph's offsets. Pack whole paragraphs until adding the next would exceed `max_chars`. Split a paragraph longer than `max_chars` on sentence ends (`. `) first, then hard-cut if needed. Each new chunk starts by repeating trailing paragraphs/sentences of the previous chunk totalling ≤ `overlap_chars`. `text == section.text[start_char:end_char]` always holds. Chunks never cross the section, because the input is one section.

- [ ] **Step 1: Write the failing tests:**

```python
def test_chunks_respect_size_and_offsets(section_5000_chars):
    chunks = chunk_section(section_5000_chars)
    assert len(chunks) >= 3
    for c in chunks:
        assert len(c.text) <= 2000
        assert c.text == section_5000_chars.text[c.start_char:c.end_char]
    assert chunks[0].start_char == 0 and chunks[-1].end_char == len(section_5000_chars.text)

def test_consecutive_chunks_overlap(section_5000_chars):
    a, b = chunk_section(section_5000_chars)[:2]
    assert b.start_char < a.end_char <= b.start_char + 300 + 2000

def test_ids_are_stable_and_unique(section_5000_chars):
    ids1 = [c.id for c in chunk_section(section_5000_chars)]
    ids2 = [c.id for c in chunk_section(section_5000_chars)]
    assert ids1 == ids2 and len(set(ids1)) == len(ids1)

def test_giant_paragraph_is_split():
    s = make_section("Word. " * 1000)   # one 6000-char paragraph
    assert all(len(c.text) <= 2000 for c in chunk_section(s))
```

- [ ] **Step 2:** Run `uv run pytest tests/test_chunking.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement as described above.
- [ ] **Step 4:** Run the tests, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: paragraph-packing chunker with stable ids`.

---

### Task 7: Embedders (Gemini dense + BM25 sparse)

**Files:**
- Create: `src/ledgerlens/embed.py`
- Test: `tests/test_embed.py`

**Tier:** sonnet — external SDK, caching and batching.

**Interfaces:**
- Consumes: `Settings`, `DiskCache`, `RateLimiter`, `with_retry`.
- Produces:
  - `GeminiEmbedder(client: Any, model: str, dim: int, batch: int, cache: DiskCache, limiter: RateLimiter)`, with `embed_documents(texts: list[str]) -> list[list[float]]` and `embed_query(text: str) -> list[float]`. Uses `client.models.embed_content(model=..., contents=[...], config=types.EmbedContentConfig(task_type=..., output_dimensionality=dim))`. The cache key is `{"model", "dim", "task", "text"}`, so only texts not already cached are sent. Batches of size `batch`, one `limiter.acquire()` per request, and each request wrapped in `with_retry` (retryable when the error has status 429 or 5xx). Vectors are L2-normalised (Gemini output at dim < 3072 isn't normalised).
  - `GeminiEmbedder.from_settings(s: Settings, cache: DiskCache) -> GeminiEmbedder`. Raises `ValueError("GEMINI_API_KEY is not set")` if the key is missing.
  - `Bm25Embedder()` wrapping `fastembed.SparseTextEmbedding("Qdrant/bm25")`, with `embed_documents(texts) -> list[SparseVec]` and `embed_query(text) -> SparseVec`, where `SparseVec = tuple[list[int], list[float]]`.

- [ ] **Step 1: Write the failing tests** using a `FakeClient` whose `models.embed_content` records calls and returns vectors `[len(text), 1.0, 0.0, ...]` of length `dim`:

```python
def test_batches_and_caches(tmp_path):
    fc = FakeClient(); e = make_embedder(fc, tmp_path, batch=2)
    v = e.embed_documents(["a", "bb", "ccc"])
    assert len(v) == 3 and len(fc.calls) == 2           # 2 + 1
    e.embed_documents(["a", "bb", "ccc"])
    assert len(fc.calls) == 2                            # all cached

def test_vectors_are_normalised(tmp_path):
    v = make_embedder(FakeClient(), tmp_path).embed_query("hello")
    assert math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-6)

def test_query_and_document_use_different_task_types(tmp_path):
    fc = FakeClient(); e = make_embedder(fc, tmp_path)
    e.embed_query("x"); e.embed_documents(["x"])
    assert [c.task_type for c in fc.calls] == ["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]

def test_missing_key_message(tmp_path):
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiEmbedder.from_settings(Settings(gemini_api_key=None), DiskCache(tmp_path / "c.db"))

def test_bm25_returns_sparse():
    idx, vals = Bm25Embedder().embed_query("revenue growth")
    assert len(idx) == len(vals) > 0
```

(`test_bm25_returns_sparse` downloads the small BM25 model on first run. That's acceptable: it's a model download, not an API call.)

- [ ] **Step 2:** Run `uv run pytest tests/test_embed.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `embed.py`.
- [ ] **Step 4:** Run the tests, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: gemini dense + bm25 sparse embedders with cache`.

---

### Task 8: Qdrant store with hybrid search

**Files:**
- Create: `src/ledgerlens/store.py`
- Test: `tests/test_store.py` (integration)

**Tier:** sonnet — vector DB schema and query API.

**Interfaces:**
- Consumes: `Chunk`, `Filters`, `SearchHit`, `SparseVec`.
- Produces: `QdrantStore(client: QdrantClient, collection: str, dim: int)` with:
  - `ensure_collection() -> None`: named dense vector `"dense"` (size `dim`, cosine) and sparse vector `"bm25"` with `modifier=IDF`. Keyword payload indexes on `ticker`, `item` and `accession`, an integer index on `fiscal_year`. Idempotent.
  - `upsert(chunks: list[Chunk], dense: list[list[float]], sparse: list[SparseVec]) -> None`: point id = `chunk.id`, payload = all `Chunk` fields. Batches of 256.
  - `search(dense_q: list[float], sparse_q: SparseVec | None, filters: Filters | None, limit: int) -> list[SearchHit]`: if `sparse_q` is given, use `query_points` with two `Prefetch` (dense and bm25, each `limit=max(limit*3, 50)`, same filter) and `FusionQuery(fusion=Fusion.RRF)`; otherwise dense only. Filters map to `must` conditions (`MatchAny` for lists).
  - `count(accession: str | None = None) -> int` and `delete_accession(accession: str) -> None`.

- [ ] **Step 1: Write the failing integration tests** (`pytestmark = pytest.mark.integration`; each uses a unique throwaway collection, deleted in teardown; unit vectors chosen so the expected order is known):

```python
def test_upsert_is_idempotent(store, chunks3, vecs3, sparse3):
    store.upsert(chunks3, vecs3, sparse3); store.upsert(chunks3, vecs3, sparse3)
    assert store.count() == 3

def test_filters_by_ticker_and_year(store, loaded):
    hits = store.search(loaded.q_vec, None, Filters(tickers=["AAPL"], years=[2023]), 10)
    assert hits and all(h.chunk.ticker == "AAPL" and h.chunk.fiscal_year == 2023 for h in hits)

def test_unknown_ticker_returns_empty(store, loaded):
    assert store.search(loaded.q_vec, None, Filters(tickers=["ZZZZ"]), 10) == []

def test_hybrid_surfaces_keyword_match(store, loaded):
    hits = store.search(loaded.q_vec_far, loaded.sparse_for("cybersecurity"), None, 3)
    assert any("cybersecurity" in h.chunk.text for h in hits)
```

- [ ] **Step 2:** Run `docker compose up -d` and `uv run pytest -m integration tests/test_store.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `store.py`.
- [ ] **Step 4:** Run the integration tests plus the full unit suite, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: qdrant store with hybrid RRF search`.

---

### Task 9: Rerankers and Retriever

**Files:**
- Create: `src/ledgerlens/rerank.py`, `src/ledgerlens/retrieve.py`
- Test: `tests/test_rerank.py`, `tests/test_retrieve.py`

**Tier:** sonnet — fallback logic across providers.

**Interfaces:**
- Consumes: `QdrantStore`, `GeminiEmbedder`, `Bm25Embedder`, `DiskCache`, `RateLimiter`, `with_retry`, `SearchHit`, `Filters`.
- Produces:
  - `class Reranker(Protocol)`: `rerank(query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]`. Returns `top_k` hits whose `score` is the reranker's score, in descending order.
  - `CohereReranker(client: Any, model: str, cache: DiskCache, limiter: RateLimiter)`. Cache key `{"model", "query", "ids": [chunk ids]}`. Raises `RerankQuotaExceeded` when Cohere returns 429 after retries, or when the trial key's limit is reached (HTTP 429 with a body mentioning the trial or limit; check the actual error type in the installed `cohere` SDK).
  - `LocalReranker(model_name: str)` wrapping `fastembed.rerank.cross_encoder.TextCrossEncoder`.
  - `class QueryEmbedder(Protocol)`: `embed_query(text: str) -> list[float]`, and `class SparseQueryEmbedder(Protocol)`: `embed_query(text: str) -> SparseVec`. `GeminiEmbedder` and `Bm25Embedder` satisfy them.
  - `Retriever(store: QdrantStore, dense: QueryEmbedder, sparse: SparseQueryEmbedder | None, reranker: Reranker | None, fallback: Reranker | None = None)`, with `search(query: str, filters: Filters | None = None, k: int = 10, candidates: int = 30) -> list[SearchHit]`. It fetches `candidates` from the store (hybrid if `sparse` is set) and reranks to `k`. On `RerankQuotaExceeded` with a `fallback` it logs a warning once and uses the fallback from then on. With no reranker, it returns the first `k`.
  - `build_retriever(s: Settings, cache: DiskCache, mode: Literal["hybrid","dense"] = "hybrid", rerank: Literal["none","cohere","local","auto"] | None = None) -> Retriever`. `auto` means Cohere if `cohere_api_key` is set, with local as the fallback, otherwise local alone. `None` means use `s.reranker`.

- [ ] **Step 1: Write the failing tests** with fakes (`FakeStore` returns 30 hits with descending scores; `FakeReranker` reverses order; `QuotaReranker` always raises `RerankQuotaExceeded`):

```python
def test_retriever_reranks_to_k():
    r = Retriever(FakeStore(30), FakeDense(), None, FakeReranker())
    hits = r.search("q", k=5)
    assert len(hits) == 5 and hits[0].chunk.id == "c29"

def test_quota_falls_back_and_sticks(caplog):
    fb = FakeReranker(); r = Retriever(FakeStore(30), FakeDense(), None, QuotaReranker(), fallback=fb)
    r.search("q", k=5); r.search("q", k=5)
    assert fb.calls == 2 and caplog.text.count("falling back") == 1

def test_no_reranker_returns_first_k():
    assert [h.chunk.id for h in Retriever(FakeStore(30), FakeDense(), None, None).search("q", k=3)] == ["c0", "c1", "c2"]

def test_cohere_results_cached(tmp_path):
    fc = FakeCohere(); rr = make_cohere(fc, tmp_path)
    rr.rerank("q", HITS, 3); rr.rerank("q", HITS, 3)
    assert fc.calls == 1
```

- [ ] **Step 2:** Run `uv run pytest tests/test_rerank.py tests/test_retrieve.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement both modules.
- [ ] **Step 4:** Run the tests, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: cohere/local rerankers and retriever with fallback`.

---

### Task 10: Resumable ingest pipeline and CLI

**Files:**
- Create: `src/ledgerlens/ingest.py`, `src/ledgerlens/cli.py`
- Test: `tests/test_ingest.py`, `tests/test_cli.py`

**Tier:** sonnet — multi-module integration with resume semantics.

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `IngestState(path: Path)`, a SQLite table `done(accession, collection, n_chunks, finished_at)`, with `is_done(accession, collection) -> bool` and `mark_done(accession, collection, n_chunks) -> None`.
  - `ingest_filings(records: list[FilingRecord], data_dir: Path, store: QdrantStore, dense: GeminiEmbedder, sparse: Bm25Embedder, state: IngestState, collection: str) -> IngestReport`. `IngestReport` has `ingested: int`, `skipped: int`, `chunks: int` and `stopped_reason: str | None`. Per filing: skip if done → read the HTML → `split_10k` → `chunk_section` for each section → embed → `store.delete_accession` then `upsert` → `mark_done`. On `DailyQuotaExceeded`, stop the loop and set `stopped_reason` to `"Daily quota for <name> reached. Already-embedded chunks are cached; re-run tomorrow to continue."`. Other per-filing errors are logged, that filing is skipped (not marked done), and the loop continues.
  - CLI (typer), all reading `get_settings()`:
    - `ledgerlens download`: runs `download_filings` with `EdgarSource`, then prints counts and the missing list. Exits with code 2 and a clear message if `SEC_USER_AGENT` is unset.
    - `ledgerlens load-numbers`: reads CIKs from the manifest, then fetch → extract → `load_facts_duckdb` to `data_dir/numbers.duckdb`, and prints the number of NULL metrics per ticker.
    - `ledgerlens ingest [--collection NAME]`: runs `ingest_filings` and prints the report. It exits 0 even when stopped by quota, printing the stop reason.
    - `ledgerlens search QUERY [--ticker T]... [--year Y]... [--item I]... [-k 5] [--mode hybrid|dense] [--rerank none|cohere|local|auto]`: prints each hit as `[score] TICKER FY Item N — Title` plus the first 300 characters and the URL.

- [ ] **Step 1: Write the failing tests** (fakes for store and embedders, plus the `mini_10k.html` fixture written into a temp `data_dir` with a matching manifest record):

```python
def test_ingest_then_rerun_skips(tmp_path, env):
    r1 = ingest_filings(env.records, tmp_path, env.store, env.dense, env.sparse, env.state, "c")
    r2 = ingest_filings(env.records, tmp_path, env.store, env.dense, env.sparse, env.state, "c")
    assert r1.ingested == 1 and r1.chunks > 0
    assert r2.ingested == 0 and r2.skipped == 1
    assert env.store.count() == r1.chunks            # no duplicates

def test_quota_stops_cleanly_and_resumes(tmp_path, env_two_filings):
    env = env_two_filings; env.dense.raise_quota_after_calls = 1
    r1 = ingest_filings(env.records, tmp_path, env.store, env.dense, env.sparse, env.state, "c")
    assert r1.ingested == 1 and "re-run tomorrow" in (r1.stopped_reason or "")
    env.dense.raise_quota_after_calls = None
    r2 = ingest_filings(env.records, tmp_path, env.store, env.dense, env.sparse, env.state, "c")
    assert r2.ingested == 1 and r2.skipped == 1

def test_download_without_user_agent_exits_2(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    result = CliRunner().invoke(app, ["download"])
    assert result.exit_code == 2 and "SEC_USER_AGENT" in result.output
```

- [ ] **Step 2:** Run `uv run pytest tests/test_ingest.py tests/test_cli.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `ingest.py` and `cli.py`.
- [ ] **Step 4:** Run the full suite, ruff and mypy. Expected: PASS.
- [ ] **Step 5: Commit** with the message `feat: resumable ingest pipeline and CLI`.

---

### Task 11: Real data run and README

**Files:**
- Modify: `README.md`

**Tier:** sonnet — long real-world run where failures need judgment.

**Interfaces:**
- Consumes: the CLI from Task 10. It needs the owner's `.env` with `SEC_USER_AGENT`, `GEMINI_API_KEY` and optionally `COHERE_API_KEY`. **Stop and ask the owner to fill these in. Never invent or type them.**

- [ ] **Step 1:** Run `docker compose up -d` then `uv run ledgerlens download`. Expected: about 50 filings, and any missing ones listed. If more than 5 are missing, investigate before continuing.
- [ ] **Step 2:** Run `uv run ledgerlens load-numbers`. Expected: revenue, net income and total assets non-NULL for every ticker and year. Look at any unexpected NULLs and fix the tag map in `config/metrics.yaml` (not the code).
- [ ] **Step 3:** Run `uv run ledgerlens ingest`, in the background, because it may take hours or stop on the daily quota. Re-run it until the report shows all filings ingested. Record the total chunk count.
- [ ] **Step 4:** Spot-check five searches and paste their top results into the run notes: `"supply chain risks" --ticker AAPL --year 2023`, `"cybersecurity incidents"`, `"drivers of data center revenue growth" --ticker NVDA`, `"net interest income" --ticker JPM`, `"climate regulation" --ticker XOM --rerank local`. Expected: the top hits come from the right company, year and Item.
- [ ] **Step 5:** Update `README.md`: what LedgerLens is, setup (`.env` keys, `docker compose up -d`, the four CLI commands in order), a "Data" section with real counts (filings, sections, chunks, Qdrant size, NULL metrics) and free-tier notes (how long ingest took, how many quota stops).
- [ ] **Step 6: Commit** with the message `docs: data run results and setup`.

---

## Later plans (not in this plan)

Written when this plan is done, using what the real data shows:
- **Plan 2:** test set + `ragprobe` evaluation package + retrieval baseline (spec 8.1–8.4).
- **Plan 3:** LangGraph agent + tools + guardrails (spec 7.3).
- **Plan 4:** full eval, ablations, results table (spec 8.3).
- **Plan 5:** FastAPI, Streamlit, Langfuse, prebuilt data snapshot, CI eval replay, final README (spec 7.4–7.6, 8.5).
