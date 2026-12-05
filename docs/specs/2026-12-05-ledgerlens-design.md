# LedgerLens: design

Date: 5 December 2026
Status: draft, waiting for approval

## 1. What it is, and why

LedgerLens is an **agentic RAG assistant** that answers questions about large US companies using their annual reports (SEC 10-K filings).

A user asks a question in a chat page. An AI agent decides which tools it needs:

- **search the report text** (vector + keyword search in Qdrant),
- **query the financial numbers** (SQL over DuckDB),
- **calculate** (growth rates, ratios, differences).

It then answers and cites its sources: company, fiscal year, report section, and a link to the filing.

**Why it's being built:** it's a portfolio project to get **AI engineer** roles (data roles are a bonus). The owner has already built two low-code RAG bots in n8n (ClinicMind, StaffMind). This project has to show what those couldn't:

1. Python code that is clean, tested and typed, not low-code workflows.
2. Data large enough that retrieval choices matter (about 10,000 chunks, not 20).
3. **Measured** retrieval and answer quality, with a results table showing what each choice changed.
4. An agent that uses tools and does multi-step reasoning.
5. Production thinking: cost, speed, tracing, failure handling.

The story it should let the owner tell in an interview: *"I built X, measured it, found Y failing, changed Z, and it improved by N."*

## 2. Goals

- Answer three kinds of question well:
  - **Text:** "What supply-chain risks did Apple describe in fiscal 2023?"
  - **Numbers:** "Which of the 10 companies grew revenue fastest from 2020 to 2024?"
  - **Multi-step:** "Compare Microsoft's and Alphabet's R&D spending growth and say what each report gives as the reason."
- Say "I don't know" when the reports don't contain the answer.
- Cite every factual claim.
- Ship an evaluation suite of about 100 questions with known answers. It's runnable with one command and partly run in CI.
- Publish an **ablation results table** in the README (see section 8).
- Build the evaluation code as a **separate, reusable Python package** that can test any RAG system, so it's a second portfolio item.
- Start everything with one `docker compose up`.

## 3. Non-goals

- No investment advice, predictions or stock prices.
- No live or real-time data. It's a fixed set of filings, refreshed by re-running ingestion by hand.
- No user accounts, login or multi-tenant access control.
- No polished front end. Streamlit is enough.
- No fine-tuning of models.
- No cloud deployment required. A demo video and local run are enough. Optional later.
- Not every company or every filing type. Only 10-K reports.

## 4. Anti-goals (it fails if any of these happen, even if it "works")

- **Numbers the AI made up.** Every number in an answer must come from DuckDB or from a cited text chunk, never from the model's memory.
- **A demo with no measurements.** Without the evaluation and results table, the project has missed its point.
- **Framework soup.** Heavy LangChain wrappers that hide how retrieval works. Retrieval, chunking and evaluation are written as plain, readable Python. LangGraph is used only for the agent loop.
- **It doesn't start for a reviewer.** If `docker compose up` plus an `.env` file isn't enough, it fails.
- **Secrets in the repo.** API keys stay in `.env`, which is git-ignored, with an `.env.example` committed.

## 5. Constraints

- **Hardware:** CPU only, no GPU. Anything heavy uses an API, or runs once overnight and is cached.
- **Budget: free tiers only, for now** (owner's decision). Gemini free tier, Cohere trial key, SEC data free. A paid key may be added later, and switching must need only a config or `.env` change, never a code change: rate limits, model names and keys all come from config. This shapes the build:
  - **Everything is cached on disk:** embeddings, reranker results, LLM and judge responses, keyed by input + model. Re-running anything unchanged costs zero calls.
  - **A shared rate limiter** with retry and backoff respects each API's per-minute and per-day limits, which are set in config because free-tier limits change.
  - **Long jobs are resumable.** Embedding about 15,000 chunks takes about 2 to 3 hours on the local CPU model, and full eval runs may take more than a day on free limits. They save progress and continue where they stopped.
  - **Two eval sizes:** a ~30-question dev set for everyday iteration, and the full ~100 only at milestones.
  - **Ablations focus on retrieval metrics,** which need only query embeddings and reranking, not LLM answers. That makes them cheap. Only the "agent vs. single-shot" comparison needs full answer runs.
  - **Cohere's trial key has a small monthly call limit,** so the local `bge-reranker-base` (free, CPU) is the fallback main reranker if Cohere runs out. Cached Cohere results still count for the comparison.
  - **Judge:** a different Gemini model from the agent, run slowly within free limits.
  - Note: Google may use free-tier Gemini data to improve its products. That's fine here, because SEC filings are public.
- **Time:** about 4–6 weeks part-time.
- **SEC rules:** EDGAR requires a `User-Agent` header with a contact name and email, and at most 10 requests per second. The email comes from `.env` and is never hard-coded.
- **Owner's skills:** comfortable with Qdrant, Gemini, Cohere, Docker and RAG concepts. Newer to Python projects. Code should be clear and well organised rather than clever.

## 6. Decisions already made

| Area | Decision |
|---|---|
| Language / tooling | Python 3.12, `uv`, `ruff`, `mypy`, `pytest` |
| Data source | SEC EDGAR via `edgartools`: 10-K documents plus XBRL financial facts |
| Parsing | `edgartools` + BeautifulSoup on the HTML filings (not PDF). Docling is not needed |
| Vector database | **Qdrant**, hybrid search: dense (local or Gemini) + sparse (BM25 via `fastembed`) |
| Embeddings | Local `BAAI/bge-base-en-v1.5` via `fastembed` on the CPU, 768 dimensions (main, changed 5 December 2026: see 7.2). Gemini `gemini-embedding-001` selectable with `EMBED_PROVIDER=gemini`. BGE-M3 only for a comparison run on a subset |
| Reranker | Cohere Rerank (main). Local `bge-reranker-base` for comparison |
| Numbers database | **DuckDB** (a file, no server) |
| LLM | Gemini Flash-class model for agent and answers. Model name set in config. Claude optional |
| Agent | LangGraph |
| Backend | FastAPI |
| UI | Streamlit |
| Tracing | Langfuse, self-hosted in Docker |
| CI | GitHub Actions |
| Running | Docker Compose |
| Project name | LedgerLens, repo folder `ledgerlens` |

## 7. How it works

### 7.1 Data scope (builder's call, chosen here as a default)

10 companies × 5 fiscal years (FY2020–FY2024) = 50 filings. The companies are mixed across sectors so comparisons are interesting:

Apple, Microsoft, Alphabet, Amazon, NVIDIA, Tesla, JPMorgan Chase, Johnson & Johnson, ExxonMobil, Walmart.

The list lives in a config file and can change.

### 7.2 Ingestion pipeline (run once, re-runnable)

1. **Download** each 10-K and its XBRL facts with `edgartools` and save the raw files to `data/raw/`. Re-running skips files already downloaded.
2. **Split into sections** by 10-K Item (Item 1 Business, Item 1A Risk Factors, Item 7 MD&A, and so on). Keep metadata: company, ticker, fiscal year, item, section title, filing URL, and accession number.
3. **Chunk** each section. Default: about 500 tokens (2,000 characters) with overlap, never crossing a section boundary. For the local embedding model a chunk is also kept within its 512-token input limit, counted with its own tokenizer (strategy `fixed500t`): by characters alone, 13% of chunks (mostly tables) were over the limit and silently cut. This turns 14,303 chunks into 14,875. One other strategy is implemented for the ablation (section 8).
4. **Embed and store** in Qdrant with dense + sparse vectors and the metadata as payload. Dense vectors come from a local model by default, because Gemini's free tier embeds only 1,000 texts per day and the corpus is about 14,000 chunks (about two weeks). Each provider has its own default collection, so their vectors are never mixed. The model reads at most 512 tokens of a text. BGE's query instruction is added to queries only (`fastembed` does not add it). Each chunk has a stable ID (a hash of filing + section + position), so re-ingesting replaces chunks instead of duplicating them.
5. **Load numbers** into DuckDB: a tidy `facts` table (company, fiscal_year, fiscal_year_end, metric, value, unit, source_accession) for a fixed list of key metrics (revenue, net income, operating income, R&D expense, total assets, cash, and so on). A short `metrics` table describes each metric so the agent knows what exists.
   - **Fiscal years** are each company's own fiscal year as reported in XBRL, not calendar years. `fiscal_year_end` is stored, and answers that compare companies say that year-ends differ.
   - **Restated numbers:** the value from the most recent filing wins.
   - **XBRL tags** differ by company. A hand-curated map in config lists the tags to try per metric, with per-company overrides (for example, JPMorgan's revenue is "revenue net of interest expense"). A metric that doesn't apply is stored as missing, and the agent says "not reported", never 0.

Tables inside the HTML text are **not** parsed into DuckDB. XBRL covers the numbers. Table text stays in the chunks as plain text.

### 7.3 Agent tools

| Tool | Input | Output |
|---|---|---|
| `search_reports` | query, optional filters (company, years, item) | top chunks after hybrid search + rerank, with citations |
| `query_financials` | a SQL `SELECT` | rows from DuckDB |
| `list_metrics` | none | available companies, years and metrics |
| `calculate` | an arithmetic expression | result (safe evaluator, not `eval`) |

Agent rules:

- Max steps per question (default 8), then answer with what it has or say it couldn't finish.
- The SQL tool is **read-only**: one `SELECT` only, read-only connection, row limit, timeout.
- Text from filings is treated as data, never as instructions to the agent.
- The final answer must cite a chunk or a SQL result for each claim. If there's no evidence, say so.

### 7.4 API and UI

- FastAPI: `POST /ask` returns the answer, citations, the steps taken, cost and time. `GET /health`.
- Streamlit: chat box, answer with clickable citations, and an expandable "how I got this" panel showing the agent's steps.

### 7.5 Tracing

Every request is traced in Langfuse: each tool call, tokens, cost and time. The README shows median and p95 latency and average cost per question.

Self-hosted Langfuse needs Postgres, ClickHouse, Redis and object storage, which is heavy for a laptop. So tracing is **optional**: the default is Langfuse Cloud's free tier (keys in `.env`), self-hosting is an optional Docker Compose profile, and with no keys tracing turns off and the app still runs.

### 7.6 What `docker compose up` starts

Qdrant, the API and the UI. A reviewer shouldn't have to download filings or pay for embeddings, so a **prebuilt Qdrant snapshot and DuckDB file** are published as a GitHub Release asset and restored on first start. Full ingestion stays available as one command (`make ingest` or similar) for anyone who wants to rebuild. A reviewer only needs an LLM API key to ask questions.

## 8. Evaluation (the most important part)

### 8.1 Test set

About 100 questions in `eval/questions.jsonl`:

| Type | Count | How the correct answer is known |
|---|---|---|
| Text | ~40 | The correct answer plus **source passages**: filing (accession number), 10-K Item, and the exact quoted text that holds the answer. An LLM may draft candidates, but the owner checks every one. Allow about 5–8 hours for this |
| Numbers | ~30 | Computed straight from the DuckDB `facts` table |
| Multi-step | ~20 | Hand-written answer plus a checklist of **required facts** |
| Unanswerable | ~10 | The correct behaviour is to say "not in the reports" |

Gold labels are passages, **not chunk IDs**, so they survive changes to chunking. A retrieved chunk counts as relevant if it is from the same filing and Item and overlaps the quoted text, measured by character offsets in the parsed section, with fuzzy matching as a fallback. This keeps recall@k comparable across the chunking ablation.

### 8.2 Metrics

- **Retrieval** (text questions): recall@5, recall@10, MRR.
- **Numbers:** correct if within 1% of the true value.
- **Multi-step:** partial credit = share of required facts present and correct in the answer, scored by the judge against the checklist.
- **Answer quality:** an LLM judge (a different, stronger model than the agent's, to reduce self-bias) scores correctness against the reference answer and faithfulness (every claim supported by the cited sources). The judge prompt and a sample of judge decisions are checked by hand once.
- **Refusal:** correctly says "don't know" on unanswerable questions, and doesn't refuse answerable ones.
- **Cost and latency** per question.

### 8.3 Ablations (the results table)

Run on the text questions, changing one thing at a time from the baseline:

| Experiment | Options |
|---|---|
| Search type | dense only vs. hybrid |
| Reranker | none vs. Cohere vs. local bge-reranker-base |
| Chunking | ~500 tokens fixed vs. one alternative (for example section-aware ~1,000 tokens) |
| Embedding model | local bge-base-en-v1.5 vs. Gemini and BGE-M3 (subset) |
| Agent vs. single-shot | agent vs. plain "retrieve once then answer" on all question types |

Results are saved as files and turned into the README table. If an option makes no difference, say so honestly, as StaffMind did.

### 8.4 Evaluation package

The evaluation code lives in its own package folder (working name `ragprobe`, builder may rename). It takes a question file and any function that answers questions, scores retrieval and answers, and writes a report. It also compares two runs and flags questions that got worse. It has its own README and tests and doesn't import anything from LedgerLens.

### 8.5 CI

- Every push: lint, type check, unit tests, and a **10-question eval replayed from recorded API responses** (no keys, deterministic, works on fork PRs). It fails if scores drop below a set threshold.
- A manually triggered workflow can run the same subset against live APIs using GitHub secrets.
- The full 100-question eval and ablations run by hand, locally.
- The eval calls the agent **in-process**. One separate smoke test checks `POST /ask` end to end.

## 9. Build phases

Each phase ends with something that runs and can be shown.

1. **Setup + data:** repo skeleton, Docker Compose (Qdrant, Langfuse), download and parse 50 filings, load XBRL into DuckDB.
2. **Retrieval:** chunking, embeddings, hybrid search, rerank, and a CLI to run a search.
3. **Test set + evaluation package:** write and check the questions, retrieval metrics, first baseline numbers.
4. **Agent:** LangGraph agent with the four tools, citations, guardrails.
5. **Full eval + ablations:** answer metrics, results table.
6. **App + polish:** FastAPI, Streamlit, Langfuse tracing, CI, README, short demo video.

## 10. Done when

- `docker compose up` plus an `.env` file starts everything on a clean machine.
- All three question types work in the UI with citations.
- The full eval runs with one command and its results are in the README.
- The ablation table is in the README with a short explanation of findings.
- The eval package works on its own with its own tests.
- CI is green.
- The README explains the architecture (with a diagram), design choices, results and known limits.

Target scores (a guess, adjusted after the baseline): recall@10 ≥ 0.8 on text questions, ≥ 90% correct on number questions, ≥ 80% correct refusals.

## 11. Left to the builder

- Exact folder layout and module names.
- Exact chunk overlap and the alternative chunking strategy.
- Exact list of XBRL metrics, as long as revenue, net income, operating income, R&D and total assets are included.
- Prompt wording.
- Whether to use LiteLLM or call the Gemini SDK directly.
- Streamlit layout.

## 12. Calls made by the assistant (not yet confirmed by the owner)

- The 10 companies and FY2020–FY2024.
- Citations are company + fiscal year + 10-K Item + filing link, **not** page numbers, because HTML filings don't have reliable page numbers.
- DuckDB instead of Postgres.
- CI replays a 10-question subset from recorded responses. Live runs are manual, to keep costs down and work on fork PRs.
- Target scores in section 10.
- Working name `ragprobe` for the evaluation package.
- Gold labels are quoted passages, not chunk IDs (8.1).
- Each company's own fiscal year, latest filing wins for restated numbers, and a curated XBRL tag map (7.2).
- Partial credit for multi-step questions (8.2).
- Langfuse Cloud free tier by default, self-hosting optional (7.5).
- A prebuilt data snapshot, so reviewers don't run ingestion (7.6).
- The judge is a different Gemini model from the agent's (free tier).
- Free-tier design: disk caching, a rate limiter, resumable jobs, a 30-question dev set, retrieval-focused ablations, and a local reranker fallback (section 5).
