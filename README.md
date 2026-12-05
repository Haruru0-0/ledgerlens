# LedgerLens

LedgerLens is an agentic retrieval-augmented generation (RAG) project over SEC 10-K filings. It
covers ten large US companies (AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA, JPM, JNJ, XOM, WMT) for fiscal
years 2020-2024, in plain Python, on free tiers.

Built so far: the data pipeline and retrieval (download, section splitting, financial figures,
chunking, hybrid search and reranking). The agent, the evaluation suite and the app are not built
yet. Design: [`docs/specs/2026-12-05-ledgerlens-design.md`](docs/specs/2026-12-05-ledgerlens-design.md).

## How it works

- 10-K HTML from SEC EDGAR is split by Item and cut into chunks.
- Each chunk gets a dense vector (`BAAI/bge-base-en-v1.5`, run locally on the CPU) and a BM25
  sparse vector, stored in Qdrant. Search fuses both with reciprocal rank fusion.
- Results can be reranked with Cohere `rerank-v3.5` or a local `BAAI/bge-reranker-base`.
- Key financial figures come from SEC XBRL data and are stored in DuckDB.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Docker.

1. `uv sync`
2. `docker compose up -d` (Qdrant on port 6333)
3. Copy `.env.example` to `.env` and fill in the values:

| Key | Needed for |
| --- | --- |
| `SEC_USER_AGENT` | `download` and `load-numbers`: your name and email, which SEC requires |
| `COHERE_API_KEY` | optional: Cohere reranking |
| `GEMINI_API_KEY` | only with `EMBED_PROVIDER=gemini` (and later for the language model) |

## Commands

```bash
uv run ledgerlens download       # fetch the 10-K filings
uv run ledgerlens load-numbers   # load XBRL figures into DuckDB
uv run ledgerlens ingest         # chunk, embed and store; safe to run again
uv run ledgerlens search "supply chain risks" --ticker AAPL --year 2023
```

`search` also takes `--item`, `-k`, `--mode hybrid|dense` and `--rerank none|cohere|local|auto`.
The default, `auto`, uses Cohere when a key is set and the local reranker otherwise or as a
fallback. The local reranker downloads its model (about 1 GB) the first time it is used.

## Data

From the run of 5 December 2026:

| What | Count or size |
| --- | --- |
| Filings | 50 (10 companies x 5 fiscal years) |
| Sections (10-K Items) | 747 |
| Chunks in Qdrant | 14,875 |
| Qdrant collection `chunks_fixed500t_bge-base-en-v1.5` | about 125 MB |
| Filing HTML | about 245 MB |
| Embedding model files | about 209 MB |
| Embedding time, laptop CPU | about 2 hours 20 minutes |
| Financial figures in DuckDB | 400 rows (8 metrics), 45 of them NULL |

NULL figures are metrics a company does not tag in XBRL, for all five years: Amazon (R&D expense,
total liabilities), Walmart (R&D expense, total liabilities), Johnson & Johnson (operating income),
ExxonMobil (operating income) and JPMorgan (cash, operating income, R&D expense). They are left
NULL, never zero.

Known limit: NVIDIA's financial statements are filed under Item 15, so its filings have no separate
Item 8 section.

## Free tiers

- Embeddings run locally by default: no key and no daily limit.
- Gemini embeddings (`EMBED_PROVIDER=gemini`) use a separate collection. The free tier allows about
  1,000 texts a day and 30,000 tokens a minute, too little to embed this corpus quickly.
- Cohere's free tier is rate limited and has a monthly cap.
- SEC asks for a descriptive user agent and a modest request rate.
- Downloads, embeddings and reranking results are cached under `data/`, so interrupted runs resume.

## Development

```bash
uv run pytest
uv run pytest -m integration   # needs Qdrant
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```
