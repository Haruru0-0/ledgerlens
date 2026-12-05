# Architecture

Agentic RAG over SEC 10-K filings of 10 companies, fiscal years 2020-2024. A portfolio project for AI engineer roles. See [[roadmap]].

## Data flow (phases 1-2)

SEC EDGAR → `sec/download.py` → `sec/sections.py` (split by 10-K Item) → `chunking.py` → `embed.py` (local bge-base dense by default, Gemini optional, + BM25 sparse) → `store.py` (Qdrant hybrid search) → reranker → results.

SEC XBRL facts → `numbers/facts.py` → DuckDB.

## Shared pieces

- `config.py`: `Settings` from `.env`; company list and metric map in `config/`
- `models.py`: `FilingRecord`, `Section`, `Chunk`, `Filters`, `SearchHit`, `fiscal_year_of`
- `cache.py` + `ratelimit.py`: disk cache and rate limits for free API tiers

## Planned later

LangGraph agent, evaluation package (working name `ragprobe`), FastAPI, Streamlit, Langfuse.
