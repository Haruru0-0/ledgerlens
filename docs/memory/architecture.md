# Architecture

Agentic RAG over SEC 10-K filings of 10 companies, fiscal years 2020-2024. A portfolio project for AI engineer roles. See [[roadmap]].

## Data flow (phases 1-2)

SEC EDGAR → `sec/download.py` → `sec/sections.py` (split by 10-K Item) → `chunking.py` → `embed.py` (local bge-base dense by default, Gemini optional, + BM25 sparse) → `store.py` (Qdrant hybrid search) → reranker → results.

SEC XBRL facts → `numbers/facts.py` → DuckDB.

## Shared pieces

- `config.py`: `Settings` from `.env`; company list and metric map in `config/`
- `models.py`: `FilingRecord`, `Section`, `Chunk`, `Filters`, `SearchHit`, `fiscal_year_of`
- `cache.py` + `ratelimit.py`: disk cache and rate limits for free API tiers

## Evaluation package (Plan 2, Tasks 5-7)

`packages/ragprobe/` is a separate uv workspace member: it depends only on pydantic and never imports `ledgerlens`.
- `questions.py`: question file (JSONL), checks per question type, `questions_digest` (ids, question text, gold evidence)
- `evidence.py`: finds gold quotes in section text (normalised exact match, fuzzy fallback) and turns them into character spans
- `metrics.py`: relevance (40+ characters of overlap), recall@5, recall@10, reciprocal rank
- `runs.py` + `__main__.py`: retrieval runs, saved results, Markdown table, `python -m ragprobe compare`

Not built yet: `src/ledgerlens/evaluation/` (Plan 2 Tasks 8-9), which connects LedgerLens to ragprobe.

## Planned later

LangGraph agent, FastAPI, Streamlit, Langfuse.
