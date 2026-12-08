# Roadmap

## Current plan (design phases 1-2)

- Plan 1 Task 11: done, reviewed and merged into `main`.
- Final whole-branch review: done

## Later plans (not written yet)

- Plan 2: test set, evaluation package, retrieval baseline. Tasks 1-7 done (2026-12-08). Next: Task 8 (check questions against filings), Task 9 (`eval-retrieval`), Task 10 (draft questions), Task 11 (owner review and baseline)
- Plan 3: LangGraph agent and tools
- Plan 4: full evaluation and ablation table
- Plan 5: API, UI, tracing, data snapshot, CI eval replay

Progress detail: [[features-built]].

## Notes for Plan 2 Tasks 8-9 (from the reviews)
- Task 9: build the Cohere setup with `rerank="cohere"`, never `auto`, so a run never switches reranker.
- Task 9: `save_run` does not create folders; make the `--out` folder first.
- Task 9: `EvidenceNotFound` and "no text questions" are both `ValueError`; check for zero approved questions first and catch `EvidenceNotFound` on its own.
- Task 8 and Plan 3: read `facts.note`, so J&J FY2020 growth stays out of scored questions.
- Task 8 (optional): warn when a quote only matches fuzzily.
