# Roadmap

## Current plan (design phases 1-2)

- Plan 1 Task 11: done, reviewed and merged into `main`.
- Final whole-branch review: done

## Later plans (not written yet)

- Plan 2: test set, evaluation package, retrieval baseline. Tasks 1-10 done, all 100 questions approved (2026-12-08). Next: Task 11 (baseline run)
- Plan 3: LangGraph agent and tools
- Plan 4: full evaluation and ablation table
- Plan 5: API, UI, tracing, data snapshot, CI eval replay

Progress detail: [[features-built]].

## Notes for Plan 2 Task 11 and later
- A hybrid smoke run on the draft set gave recall@5 0.975: the set may be too easy, mostly because of ticker and year filters.
- Plan 4 scoring: "which company" answers are tickers (accept names too); unanswerable questions need abstain-friendly scoring.
- Plan 3: read `facts.note`, so J&J FY2020 growth stays out of scored questions.
- Task 8 left small gaps (logged in the SDD ledger): a missing filing HTML or bad `metadata.years` shows a traceback instead of a problem line.
