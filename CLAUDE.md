# LedgerLens

Agentic RAG over SEC 10-K filings. Design: `docs/specs/2026-12-05-ledgerlens-design.md`.

## Commands

```powershell
uv sync
uv run pytest
uv run pytest -m integration
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

Integration tests need Qdrant on port 6333.

## Conventions

- Python 3.12, `uv` only. Plain Python for retrieval, chunking and evaluation (no LangChain or LlamaIndex).
- Free API tiers: every external call uses the disk cache (where reusable) and the rate limiter. Limits, models and keys come from `Settings`.
- Unit tests make no network API calls.
- Secrets live only in `.env`.
- The local Qdrant also holds other projects' collections (`clinic_docs`, `staffmind`): never touch them.
- Explain things to the owner in short, plain English.

## Memory and code map

- Read `docs/memory/index.md` at session start; save durable decisions there as Markdown.
- `graphify-out/GRAPH_REPORT.md` summarizes code structure; refresh with `graphify update .`.
