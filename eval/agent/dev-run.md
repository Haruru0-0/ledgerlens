# Agent dev-set run (Plan 3)

Run on 2026-12-09 with `uv run ledgerlens agent-run --dev`. Results: `eval/agent/dev.jsonl`.
This is a read-through of every answer, not a score. Scoring is Plan 4.

## Setup

- Model `gemini-3.5-flash-lite`, free tier, confirmed by the owner in AI Studio: 10 requests a minute,
  250 a day (the defaults in `.env.example`; no override in `.env`).
- Reranker: Cohere. Query rewrites allowed: 2 per run. Step limit: 8.
- 30 dev questions: 12 text, 9 numbers, 6 multi-step, 3 unanswerable.
- It took one day and about 11 minutes. The first run used about 113 new model calls (the day counter
  read 118, which includes 6 calls from the smoke test); the re-run after the fix used 3 more. Tokens: about 543,000 in, 8,000 out.
- Run it again: every question was skipped, and the call counter did not change.

## Summary

| | |
|---|---|
| Answered | 29 (26 on the first run, 3 more after the fix below) |
| Incomplete | 0 (3 on the first run) |
| No evidence | 1 (none-001, the right answer: Meta is not covered) |
| Mean model calls / steps | 4.0 / 3.0 |
| Hit the step cap | 1 (multi-006; it still answered) |
| Query rewrites | 7 (6 questions) |
| Removed claims | 2 |
| Flagged documents | 0 |
| Errors | 0 |

## What works

- **Numbers (9 of 9 answered, all matched the reference figure when I compared them):** the model
  lists the metrics, runs one SQL query, and uses `calculate` for changes and ratios. Examples:
  Tesla net income change -$7,906M, Alphabet cash-flow growth 23.15%, NVIDIA as highest operating
  margin (it compared all ten margins), Microsoft minus Apple $294M.
- **Text (10 of 12 matched the reference):** one search is usually enough. text-005 (Amazon's busiest
  quarter, a baseline miss for every retrieval setup) answered correctly on the first search, with
  no rewrite. The agent searched with the company and year filters it chose itself.
- **Multi-step:** Apple net income (change and the one-time tax charge), the Activision deal across two
  10-Ks, ExxonMobil's Pioneer deal and asset growth were all answered with every part present.
- **Unanswerable (3 of 3 handled):** no invented figure. none-001 said Meta is not covered. none-005
  gave iPhone net sales and said Apple does not report units. none-008 said JPMorgan reports no
  operating income, and gave the lines it does report.
- **Cached repeat:** asking the same question again used 0 new calls (4 of 4 cached, 0.2 s).

## What fails or needs a look

1. **Incomplete answers (3), fixed after this run.** text-022, multi-006 and multi-010 ended as "I could
   not finish within 8 steps", but the step cap was not the cause. In each the model's last
   `submit_answer` had claims written as plain strings, without source ids, so it was rejected and
   the run ended. Now a rejected submit is sent back with a short reason (it never repeats the
   model's text) and counts as a step; the model fixed it on the next turn in all three, and all
   three now answer correctly (text-022 Activision $68.7 billion; multi-010 Kenvue gain). A bad
   submit on the last turn still ends as incomplete, with a wording that no longer blames the steps.
2. **One honest claim was removed (text-013).** "STELARA was about 12.8% of J&J revenue" cites its
   calculation and two sources, but the check said the calculation uses a figure (10,858,000,000)
   not in the cited sources, although the model had cited the chunk it came from for the
   $10,858 million claim. The final answer therefore has the product and the two figures but not
   the share. This is the strict rule from the last fix wave, and it needs a closer look in Plan 4.
3. **Removing the refusal sentence.** In the earlier smoke question about Meta, the correct
   statement "Meta is not covered" was removed as an uncited claim, so the answer text was only the
   question. The dev run's none-001 did show the sentence (as a gap). Worth making consistent.
4. **Too many digits.** multi-012 gave "12.0389030768352%". The numbers are right, but the answer
   should round to what the question needs.
5. **Repeated work.** num-025 ran each margin calculation twice (the repeats are wasted steps, not
   errors). The Alphabet question and similar ones used 4-7 calls where 3 would do.
6. **Rewrites.** 7 rewrites in 6 questions. none-005 used both of its allowed rewrites and then
   correctly said the units are not disclosed. For multi-006 and multi-010 a rewrite did not stop
   them from ending as incomplete.
7. **Removing claims.** Two claims were removed in 30 answers (text-013 above, and multi-006's total
   revenue change, whose figures were calculated but not cited), so the stricter number check has
   not made the answers noticeably worse on this set.

## Not tested here

Message-order with Gemini (consecutive user turns) worked: no API errors in 30 questions. The
answers were not scored, there was no judge, and the full 100-question run is Plan 4.
