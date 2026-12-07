# Gotchas

## This machine
- The running Qdrant on port 6333 also holds `clinic_docs` and `staffmind`. Never delete or modify them. Tests may delete only collections they created.
- Don't run `docker compose up` here; the port is taken.
- `uv` was installed with winget on 2026-12-05; a shell opened before that doesn't have it on PATH.
- CPU only, no GPU.
- Use `127.0.0.1`, not `localhost`, for Qdrant: `localhost` adds about 2s per request (refused IPv6 first).

## From the first real data run (Task 11)
- Gemini free tier allows 30,000 embedding tokens per minute. Since d77d9d2 and 6a77c06 batches are packed to 75% of that and paced by estimated tokens (`EMBED_TOKENS_PER_MINUTE`), so no `EMBED_BATCH` or `EMBED_PER_MINUTE` overrides are needed (unit tested only, not tried live). The pacer is per process.
- Gemini free tier also allows 1,000 embedded texts per day (each chunk counts; quota id `EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier`, confirmed 2026-12-05). About 14,000 chunks would take about two weeks, so the default embedder is now local.
- NULL metrics are ones not tagged: AMZN R&D and total liabilities, WMT R&D and total liabilities, JNJ and XOM operating income, JPM cash, operating income and R&D.
- NVDA financial statements sit under Item 15; some pages before MD&A stay under Item 15 (JPM) or 16 (XOM).
- After a splitter change, delete the affected rows in `data/state.db` so those filings are redone.

## Local embedder
- The model reads at most 512 tokens; 12.89% of the old `fixed500` chunks were longer, so the local provider uses token-aware `fixed500t` chunks (14,875, none over).
- Speed is about 1.6 chunks/s at batch size 1 on this laptop, about 2.5 hours for everything.
- The first model download stalled in Hugging Face Xet; `HF_HUB_DISABLE_XET=1` worked. The model is in `data/models`.
- The guard against mixing vectors covers only the two default collection names.
- Gemini and local vectors live in separate collections.

## Reranking (unverified live)
- The local `bge-reranker-base` model has not been downloaded or run yet.
- Cohere's monthly cap is not enforced locally; once used up, each new process backs off about a minute before falling back.

## Ingest
- A filing is skipped only if `data/state.db` marks it done and Qdrant still holds the same chunk count. Counts, not content, are compared.
- There is no `--force`: to redo filings after a splitter fix, use a new `--collection` or delete `data/state.db`.

## Known limits, deferred
- Splitter misses "Items 1 and 2." headings.
- Chunker hard cuts can split words; no overlap after very long sentences.
- Manifest and HTML writes are not atomic.

See [[decisions]].

## Found in the final review (2026-12-05)
- J&J revenue mixes bases: FY2021-2022 are restated continuing-operations figures (78.7bn, 80.0bn), FY2020 is as first reported (82.6bn). This follows the "latest filing wins" rule but can mislead growth questions.
- Since 2694b50 BM25 and the local reranker store their models in the model folder (`data/models` by default); BM25's few files are fetched there on next use. Two unit tests still use fastembed's own cache for BM25.
- `EMBED_PER_DAY` counts requests, while Gemini's free cap counts texts (documented, not changed).
- Number settings of 0 or less now fail at startup.

## Found while planning Plan 2 (2026-12-05)
- J&J `rd_expense` is wrong in DuckDB (0 for FY2021-2022, small amounts for FY2023-2024) until Plan 2 Task 4 changes its XBRL tag. J&J FY2020 R&D is also on the old basis, like revenue.
