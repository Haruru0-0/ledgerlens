# Features built

On `main` as of 2026-12-05 (merged from `phase1-data-retrieval` at 2694b50). Pushed on 2026-12-07 to the public GitHub repo `Haruru0-0/ledgerlens`.

Task 11 (real data run) is done (2026-12-05): 50 filings downloaded and embedded, 747 sections, 14,875 chunks in Qdrant collection `chunks_fixed500t_bge-base-en-v1.5` (about 125 MB), 400 financial rows in DuckDB (45 NULL). Five searches with Cohere reranking were on topic; the local reranker has not been run. README written (c978027). The local embedder (b4d08bd) is reviewed. Fixes from the run: download fallback (eb06d77), JPM/XOM section labels (8448864), token-per-minute pacing (d77d9d2, 6a77c06). The final whole-branch review found no critical or important issues; a fix commit for minor ones (2694b50: model folders, `.env.example`, number validation, `uv sync --locked`) is reviewed and approved.

| Task | What | State |
|---|---|---|
| 1 | Skeleton, config, models, CI file | done, reviewed |
| 2 | Disk cache, rate limiter, retry | done, reviewed |
| 3 | 10-K download | done, reviewed |
| 4 | Section splitter | done, reviewed after 3 fix rounds |
| 5 | XBRL facts to DuckDB | done, reviewed after 1 fix round |
| 6 | Chunking | done, reviewed |
| 7 | Gemini + BM25 embedders | done, reviewed |
| added | Local `BAAI/bge-base-en-v1.5` embedder, token-aware chunking `fixed500t` | done, reviewed |
| 8 | Qdrant hybrid store (`store.py`, integration tests) | done, reviewed |
| 9 | Cohere and local rerankers, `Retriever` (`rerank.py`, `retrieve.py`) | done, reviewed after 1 fix; Cohere used live, local model not run |
| 10 | Resumable ingest (`ingest.py`) and `ledgerlens` CLI (`cli.py`): download, load-numbers, ingest, search | done, reviewed after 1 fix (4a36202); run on real data |

Remaining tasks: see [[roadmap]].

## Plan 2 (`docs/tiered-powers/plans/2026-12-05-ledgerlens-p2-test-set-and-baseline.md`)

Merged into `main` and pushed on 2026-12-08 (Tasks 1-4 at fe6fbb5, Tasks 5-7 at eae7185). Every task reviewed; both whole-branch reviews passed.

| Task | What | State |
|---|---|---|
| 1 | `ingest --force` | done, reviewed |
| 2 | `QdrantStore.check_schema`, `CollectionMismatch`: wrong vectors refused before anything is written | done, reviewed; integration tests 23 passed |
| 3 | Cohere monthly cap (`COHERE_PER_MONTH`, default 1000), `MonthlyQuotaExceeded` | done, reviewed |
| 4 | J&J R&D tag fixed; `note` column in DuckDB `facts` (JNJ FY2020 revenue and R&D); database reloaded, 400 rows | done, reviewed |
| 5 | `ragprobe` package, question file | done, reviewed after 1 fix round |
| 6 | Quote finding and retrieval metrics | done, reviewed; 350 real quotes all found exactly |
| 7 | Runs, results table, run comparison | done, reviewed |
| 8 | `questions check/review/approve`: quotes and numbers checked against filings and DuckDB; `eval/review.md` sheet | done, reviewed |
| 9 | `eval-retrieval`: four setups, quota stops skip a setup, results table | done, reviewed; final review fixes in 8caacf4 |
| 10 | `eval/questions.jsonl`: 100 questions (40 text, 30 numbers, 20 multi-step, 10 unanswerable; dev 30), drafted from filing text only; all approved by the owner | done, reviewed after 1 fix round |
| 11 | Baseline (40 text questions, filters on): dense r@10 0.725 / MRR 0.495; hybrid 0.850 / 0.681; hybrid+Cohere 0.900 / 0.857; hybrid+local 0.825 / 0.686. Repeatable after fix 7ad68b9. README section and `eval/results/` (2fc5e89) | done |
