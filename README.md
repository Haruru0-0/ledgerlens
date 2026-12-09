# LedgerLens

LedgerLens is an agentic retrieval-augmented generation (RAG) project over SEC 10-K filings. It
covers ten large US companies (AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA, JPM, JNJ, XOM, WMT) for fiscal
years 2020-2024, in plain Python, on free tiers.

Built so far: the data pipeline and retrieval (download, section splitting, financial figures,
chunking, hybrid search and reranking), a 100-question test set and a retrieval baseline. The agent,
the answer-quality evaluation and the app are not built yet. Design: [`docs/specs/2026-12-05-ledgerlens-design.md`](docs/specs/2026-12-05-ledgerlens-design.md).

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
| `GEMINI_API_KEY` | `ask` and `agent-run` (the language model), and `EMBED_PROVIDER=gemini` |

## Commands

```bash
uv run ledgerlens download       # fetch the 10-K filings
uv run ledgerlens load-numbers   # load XBRL figures into DuckDB
uv run ledgerlens ingest         # chunk, embed and store; safe to run again
uv run ledgerlens search "supply chain risks" --ticker AAPL --year 2023
uv run ledgerlens ask "What was Apple's revenue in 2023?"   # answer with checked claims
uv run ledgerlens questions check    # check test questions against the filings and DuckDB
uv run ledgerlens eval-retrieval     # measure retrieval for four setups
uv run ledgerlens agent-run --dev    # run the agent over the approved test questions
```

`ask` also takes `--show-steps` (each step and the removed claims), `--json` and `--collection`.
`agent-run` asks the agent every approved question (`--dev` for the dev questions only,
`--limit N` for the first N, `--questions` for another file) and writes one line per question to
`eval/agent/dev.jsonl` or `eval/agent/all.jsonl` (`--out` for another file), then prints a summary.
It is resumable: run it again to continue, and it skips questions that already have a result from
the same question text, model and agent setup (steps, search, reranker, prompt, tool texts, claim
check; settings and code, not the data). A
used-up daily limit (Gemini's or Cohere's) stops the run; it does not switch reranker midway.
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

## Retrieval baseline

Measured on 8 December 2026 with `uv run ledgerlens eval-retrieval` over the 40 `text` questions in
[`eval/questions.jsonl`](eval/questions.jsonl) (100 questions in all, every one reviewed by the
owner). Each question names one company and fiscal year, and search is filtered to that filing.
A retrieved chunk counts as a hit when it overlaps a gold quote by at least 40 characters.

| Setup | recall@5 | recall@10 | MRR |
| --- | ---: | ---: | ---: |
| dense (bge-base, cosine) | 0.600 | 0.725 | 0.495 |
| hybrid (dense + BM25, RRF) | 0.850 | 0.850 | 0.681 |
| hybrid + Cohere `rerank-v3.5` | 0.850 | **0.900** | **0.857** |
| hybrid + local `bge-reranker-base` | 0.775 | 0.825 | 0.686 |

Each reranked setup reranks the top 30 hybrid candidates. Result files are in
[`eval/results/`](eval/results/); a second run gave identical results and made no new Cohere calls.

- Adding BM25 to dense search is the biggest gain (recall@10 +0.125, MRR +0.19).
- Cohere moves right passages up (MRR 0.681 to 0.857) and finds two more within the top 10.
- The local reranker does not beat plain hybrid: it drops three questions hybrid found and
  barely changes MRR. With no Cohere key, plain hybrid is the better choice.
- The target recall@10 of 0.8 is met by hybrid (0.850) and both reranked setups.

Four questions are missed by every setup. Reading what was retrieved instead:

- **text-005** (Amazon's busiest quarter, 2021): the filing says "seasonality ... fourth quarter",
  the question says "busiest". Exhibit lists and sales tables fill the top results.
- **text-025** (NVIDIA headcount, fiscal 2021): "countries" pulls in revenue-by-country tables and
  tax notes; the one-line headcount sentence ranks below them.
- **text-029** (Tesla's business lines, 2022): the filing says "two reportable segments"; with no
  shared word, BM25 cannot help and dense search prefers legal and accounting notes.
- **text-040** (ExxonMobil's 2020 write-down): the gold passage says "impairment", not
  "write down"; generic upstream text wins.

One more, **text-002** (Apple's supplier regions, 2021), is missed by plain hybrid, which returns
neighbouring risk-factor paragraphs about single-source suppliers; Cohere ranks the right one.
The common cause is vocabulary: the test questions were written not to reuse the filing's words.
Query rewriting in the agent (Plan 3) is the answer; see the dev run in `eval/agent/dev-run.md`.

While building the baseline, hybrid search turned out not to be repeatable: Qdrant's own fusion put
tied results in a different order on each run. Fusion now runs in Python with a fixed tie rule.

## Agent

`ledgerlens ask` runs a LangGraph agent with four tools: `search_reports` (hybrid search with company,
year and Item filters), `query_financials` (read-only SQL on the DuckDB figures), `list_metrics` and
`calculate`. It rewrites a search that finds nothing (up to `AGENT_MAX_REWRITES`, default 2) and ends
with a checked answer: every number in a claim must appear in the sources it cites, and claims that
do not are removed. Default model `gemini-3.5-flash-lite` on the free tier (10 a minute, 250 a day).
First look at 30 dev questions, read by hand: [eval/agent/dev-run.md](eval/agent/dev-run.md).
It answered 29 of 30 (the other was the correct refusal for a company not covered). Scores come in Plan 4.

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
