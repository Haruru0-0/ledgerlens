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
