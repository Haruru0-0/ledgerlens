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
- Cohere's monthly cap is counted locally since Plan 2 Task 3 (`COHERE_PER_MONTH`, local calendar month). It can't see calls made with the key elsewhere, so Cohere's own 429 may still come first.

## Ingest
- A filing is skipped only if `data/state.db` marks it done and Qdrant still holds the same chunk count. Counts, not content, are compared.
- `ingest --force` redoes filings already ingested. It forgets all of them first, so if it stops halfway a plain `ingest` finishes the rest.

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
- J&J `rd_expense` was wrong (0 for FY2021-2022); fixed in Plan 2 Task 4 by using `ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost`. J&J FY2020 revenue and R&D are still on the old basis and carry a `note` in DuckDB.

## Plan 2 Tasks 1-7 (2026-12-08)
- Qdrant was briefly unreachable while Docker Desktop was starting; it came back on its own within seconds.
- ragprobe's fuzzy quote match takes up to about 4 s on the largest sections (JPM Item 8, 610k characters). Exact matches take about 10 ms.
- One known pytest warning: qdrant-client's in-memory mode says payload indexes have no effect (`tests/test_store_schema.py`).
- `questions_digest` covers ids, question text and evidence only, not answers, expected values or SQL.
- "Net income" in `facts` is the figure attributable to the company; Walmart, Tesla and ExxonMobil also report a larger consolidated figure, so questions must say "attributable to".
- Amazon reports no R&D line ("Technology and infrastructure" is not R&D); JPMorgan reports "cash and due from banks". Cross-company questions name these exclusions.
- Qdrant's server-side RRF returned tied results in a different order on each run (9 of 40 questions changed), which also broke Cohere cache hits. Fixed in 7ad68b9.
- The local reranker download stalled for about 17 minutes on one file (no HF_TOKEN; Windows has no symlinks, so the HF cache copies files).

## Plan 3 (2026-12-09)
- The agent loop can send two user turns in a row to Gemini; not tried live. Check in the Task 12 run (fix: put the nudge in the same message).
- Bad `submit_answer` arguments end a run as "incomplete" instead of letting the model retry.
- Open `numbers.duckdb` only through `agent.sql`; a second connection with other settings fails.
- `uv` is not on PATH here: add `$LOCALAPPDATA/Microsoft/WinGet/Links` and set `PYTHONIOENCODING=utf-8`.
- `ask`: a persistent 429 still says the daily limit is reached, and `--json` ignores `--show-steps`.
- `tests/agent/test_agent_sql.py::test_huge_list_cell_is_cut_fast` is a timing test that can fail under load; it passes alone.
- Claim check: a cited calculation must use numbers from its cited sources, but a made-up whole number up to 12 can still act as a multiplier, and free constants can be combined into any number (listed in `answer.py` Known limits). It may also drop true claims (e.g. 0.441 vs "44.1%"); count removed claims in the Task 12 run.
- Dev run: 3 of 30 ended "incomplete" (text-022, multi-006, multi-010) without hitting the step cap, most likely a model reply with no tool call and no text. The loop ends the run instead of asking again, and says "within 8 steps".
- Dev run: text-013's honest 12.8% claim was removed by the strict calculation rule (figure from a cited chunk not matched). Look in Plan 4.
