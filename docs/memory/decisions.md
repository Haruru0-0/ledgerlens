# Decisions

## Owner's
- AI engineer roles are the target; agentic RAG with measured quality is the point.
- Free API tiers only for now; moving to a paid key must be a `.env` change only.
- Build with subagents, one task at a time. Phases 1-2 were built on `phase1-data-retrieval` and merged into `main` on 2026-12-05.

- 2026-12-05: embed with a local model (`BAAI/bge-base-en-v1.5`) because Gemini's free tier allows only 1,000 texts a day. Gemini stays selectable in `.env`.

## Made during planning and building
- Plain Python for retrieval and chunking; LangGraph only for the later agent loop.
- Gold test labels will be quoted passages, not chunk IDs, so chunking can change.
- A year end on January 1-7 counts as the previous fiscal year (`fiscal_year_of`), for J&J.
- XBRL values are accepted only on the company's real year-end date; latest filing wins. Reason: interim and opening balances could otherwise be quoted.
- Missing metrics are NULL, never 0.
- Section splitter merges repeated page headers before keeping the longest run per Item.
- A Gemini 429 that outlasts retries is treated as the daily quota, so ingest stops cleanly.
- The rerank cache key includes chunk texts, so re-chunking can't reuse old scores.
- For JPM and XOM, MD&A and statements from the separate financial section are labelled Items 7 and 8.
- Local work uses the already-running Qdrant container; `docker-compose.yml` is for other users.
- Task 8: compose binds Qdrant to 127.0.0.1 only, and the default `qdrant_url` is `http://127.0.0.1:6333`, because with `localhost` each request waited about 2s on this machine. Empty filter lists mean no filter.

Risks that follow from these: [[gotchas]].

## Plan 2 (2026-12-05, owner)
- J&J: keep "latest filing wins", note figures that are not comparable, keep J&J growth from FY2020 out of scored number questions.
- The assistant drafts all ~100 test questions; the owner checks each one.
- If Cohere's cap is reached in an evaluation, that setup stops; no reranker switch inside a run.
- Retrieval baseline: dense, hybrid, hybrid + Cohere, hybrid + local reranker.

## Made while building Plan 2 (2026-12-08)
- A `note` goes only on a figure that has a value.
- `ragprobe` uses argparse, not typer, to keep its dependencies to pydantic and the standard library.
- The question digest covers ids, question text and gold evidence: what retrieval runs score.
- Question files are split on "
" only and read as `utf-8-sig`, so quotes keep Unicode line breaks and PowerShell files load.
- Empty evidence groups are rejected: they would silently cap recall.
- `baseline*.md` is rebuilt from all saved setup files in the results folder that used the same questions, so re-running one setup after a quota stop keeps the other rows.
- Hybrid fusion runs in Python (`store._fuse`, Qdrant's RRF constant k=2, ties by point id), not Qdrant's server-side RRF, so results and reranker cache keys repeat exactly. Each side fetches twice its candidate count and sorts by (score, id).

## Plan 3 (2026-12-08)
- Agent model default `gemini-3.5-flash-lite`, 10/min and 250/day; Task 12 waits for the owner to confirm these in AI Studio.
- `ask` falls back to no reranking if Cohere quota runs out; `agent-run` does not (quota error stops the run), so a run never mixes rerankers.
- Only `langgraph.graph` is imported; no langchain code in `src/`.
- Hybrid search now fuses client-side (RRF k=2, ties by point id) so runs repeat exactly.
- A cited calculation counts as support only if its inputs match numbers in the claim's other cited sources (only whole 1-12, 100 and 1e3..1e12 are free, and one cited figure must appear). `agent-run` skips a question only if question, model and settings fingerprint match.
- Owner confirmed `gemini-3.5-flash-lite`, 10 a minute and 250 a day in AI Studio (2026-12-09); the defaults stay.
