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

## Plan 3 (`docs/tiered-powers/plans/2026-12-08-ledgerlens-p3-agent.md`, branch `plan3-agent`, not merged)

| Task | What | State |
|---|---|---|
| 1 | `agent/llm.py` Gemini client (cache + rate limiter), `agent_*` settings | done, reviewed |
| 2 | `agent/calc.py` safe calculator | done, reviewed |
| 3 | `agent/sql.py` read-only DuckDB runner with size caps | done, reviewed after 2 fix rounds |
| 4 | `agent/evidence.py` evidence ids S/Q/C, `<document>` wrapping | done, reviewed after fixes |
| 5 | `agent/search.py` search_reports with company/year/Item filters | done, reviewed |
| 6 | `agent/tools.py` Toolbox (search_reports, query_financials, list_metrics, calculate) | done, reviewed after fix |
| 7 | `agent/answer.py` every claim's numbers checked against cited sources; unsupported claims removed | done, reviewed |
| 8 | `agent/graph.py`, `prompts.py`: LangGraph loop, 8-step cap, forced final answer; `build_agent(s, cache, rerank_fallback=True)` | done, reviewed (approved, 0 important) |
| 9 | Query rewriting: search retries with a new query when nothing is found, capped by `AGENT_MAX_REWRITES` (default 2); results carry a `rewrite` flag | done, reviewed; fix 57171d5 (reordering filters cannot reset the cap) |
| 10 | `ledgerlens ask` command: plain-English errors, `--show-steps`, falls back to no reranking if Cohere quota runs out | done, reviewed; fix 3da1282 (catch-all hides unexpected errors and keys, empty question and missing database checked first) |
| 11 | `ledgerlens agent-run`: resumable run over eval questions; Cohere or daily quota stops it cleanly and a later run resumes; no reranker switching | done, reviewed (231e933, approved) |
| 12 | Dev run: 30 questions, 29 answered (26, then 3 more after the submit-retry fix 9a20e98), 1 correct refusal; about 113 calls in one day (about 11 min); resume re-run used 0 calls. Written up in `eval/agent/dev-run.md`; `eval/agent/dev.jsonl` | done |

Final branch review fix wave (231e933..fb19991): calculations must rest on cited figures; `agent-run` results carry a settings fingerprint (changed settings re-run); quota message names the limit that ran out; Gemini turns of the same role are merged; empty replies are not cached; README has an `agent-run` section. Re-review found the free-constant rule too loose and too strict; round 2 (b43591d, e131402) narrowed it (free: whole 1-12, 100, 1e3..1e12; at least one cited figure required) and added tool descriptions to the fingerprint. Branch tip e131402, 1043 tests pass, not merged.
