# Roadmap

## Current plan (design phases 1-2)

- Plan 1 Task 11: done, reviewed and merged into `main`.
- Final whole-branch review: done

## Later plans (not written yet)

- Plan 2: test set, evaluation package, retrieval baseline. done (2026-12-08); baseline in README
- Plan 3: LangGraph agent and tools. done on branch plan3-agent (Tasks 1-11 done; all 12 tasks done, dev run written up in `eval/agent/dev-run.md`; not merged. Next: fix incomplete runs (empty model reply ends the run), then Plan 4 (waits for the owner to confirm Gemini limits))
- Plan 4: full evaluation and ablation table
- Plan 5: API, UI, tracing, data snapshot, CI eval replay

Progress detail: [[features-built]].

## Notes for Plan 3 and later
- Four text questions are missed by every setup because of vocabulary (text-005, 025, 029, 040): query rewriting in the agent should target them.
- Without a Cohere key, use plain hybrid: the local reranker did not beat it.
- A hybrid smoke run on the draft set gave recall@5 0.975: the set may be too easy, mostly because of ticker and year filters.
- Plan 4 scoring: "which company" answers are tickers (accept names too); unanswerable questions need abstain-friendly scoring.
- Plan 3: read `facts.note`, so J&J FY2020 growth stays out of scored questions.
- Task 8 left small gaps (logged in the SDD ledger): a missing filing HTML or bad `metadata.years` shows a traceback instead of a problem line.
