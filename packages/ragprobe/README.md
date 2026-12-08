# ragprobe

ragprobe scores a RAG (retrieval-augmented generation) system against a fixed set of test
questions. It knows nothing about the system it tests. Today it checks a question file,
finds each gold quote in the source text, scores retrieval (recall@5, recall@10 and MRR),
saves runs, prints a results table and flags questions that got worse between two runs.
Scoring the answers themselves comes later.
It depends only on `pydantic` and the Python standard library.

## Question file

A question file is JSON Lines (UTF-8, a byte-order mark is allowed): one question per
line, blank lines skipped. Every question has an `id` (unique in the file), a `type` and
the `question` text. Optional fields: `dev` (part of the tuning set), `reviewed` (checked
by a person), `unit` and `metadata`.
Unknown keys are rejected.

| type | must have | must not have |
| --- | --- | --- |
| `text` | `answer`, at least one `evidence` group | |
| `numbers` | `sql`, `expected` | |
| `multi_step` | `answer`, at least 2 `required_facts` | |
| `unanswerable` | | `answer`, `evidence`, `sql`, `expected` |

`evidence` is a list of groups of passages. Each passage is `{"doc_id", "section", "quote"}`,
with a word-for-word quote of 40 to 800 characters. Every group must be supported; the
passages inside a group are alternatives, so any one of them is enough. A group must not
be empty, whatever the question type.

```json
{"id": "msft-rd", "type": "text", "question": "How much did Microsoft spend on R&D in 2024?", "answer": "$29.5 billion", "evidence": [[{"doc_id": "MSFT-2024", "section": "Item 7", "quote": "Research and development expenses were $29.5 billion in fiscal year 2024."}]]}
{"id": "future", "type": "unanswerable", "question": "What will Apple earn in 2030?"}
```

## Usage

```python
from pathlib import Path

from ragprobe import load_questions, questions_digest, save_questions

path = Path("questions.jsonl")
questions = load_questions(path)  # raises ValueError naming the bad line
print(len(questions), "questions, digest", questions_digest(questions)[:12])
for q in questions:
    print(q.id, q.type, q.question)
reviewed = [q.model_copy(update={"reviewed": True}) for q in questions]
save_questions(path, reviewed)  # atomic; the digest does not change
```

`questions_digest` identifies the retrieval test set: the question ids, the question text
and their gold evidence, ignoring order and the `reviewed` flag. It does not cover answers,
expected values, SQL or any other field, so a changed answer keeps the same digest.

## Evidence matching and retrieval scores

At run time each gold quote becomes one or more character spans (`Span(doc_id, section,
start, end)`, end exclusive) in the text of its section. `resolve_evidence(questions,
section_text)` does this for every `text` question; `section_text(doc_id, section)`
returns the section's text, or `None` if it does not exist. Each group's spans are the
union of what its passages matched. If any quote is not found, it raises one
`EvidenceNotFound` listing every failing question id and the start of its quote.

`locate(quote, text)` ignores case and differences in whitespace (including non-breaking
spaces and Unicode line breaks), curly versus straight quotes and dashes, and returns
every exact match (hyphens U+2010 to U+2012, en and em dashes and the minus sign all
count as "-"). If there is none and the quote is at least 40 characters, it tries one
fuzzy match (`difflib`, similarity at least 0.9).

A retrieved span is relevant to a gold span when both are in the same document and
section and they share at least `MIN_OVERLAP` (40) characters, or the retrieved span
covers the whole gold span when that is shorter. `score(retrieved, groups)` takes the
retrieved spans in rank order and returns:

- `recall@5`, `recall@10`: share of groups with a relevant span in the first 5 or 10;
- `rr`: 1 / rank of the first span relevant to any group, 0 if none in the first 10.

```python
from ragprobe import resolve_evidence, score

gold = resolve_evidence(questions, section_text)
print(score(retrieved_spans, gold["msft-rd"]))  # {"recall@5": ..., "recall@10": ..., "rr": ...}
```

## Running and comparing

`run_retrieval(name, config, questions, retrieve, section_text)` scores one retrieval
setup. `retrieve(question)` returns the spans the system fetched, best first. Only `text`
questions are run (a `ValueError` if there are none), and every gold quote is resolved
before the first `retrieve` call, so a bad quote costs no API quota. Errors from
`retrieve` are not caught.

The `RunResult` holds the setup `name` and `config`, the `digest` of the questions run,
each question's scores and retrieved spans, and `metrics`: the means of `recall@5`,
`recall@10` and `rr` (named `mrr`).

```python
from pathlib import Path

from ragprobe import compare, load_run, markdown_table, run_retrieval, save_run

run = run_retrieval("dense k=10", {"k": 10}, questions, my_retrieve, section_text)
save_run(run, Path("runs/dense.json"))  # atomic
print(markdown_table([load_run(Path("runs/bm25.json")), run]))
# | Setup | Questions | recall@5 | recall@10 | MRR |
```

`compare(base, new)` returns the metric `deltas` (new minus base) and the per-question
scores that went `worse` or `better`. It raises `ValueError` if the two runs used
different questions (different digests). From the command line:

```
python -m ragprobe compare runs/base.json runs/new.json
```

It prints the metric changes and each question that got worse. Exit code 0 means no
question got worse, 1 means at least one did, and 2 means a file could not be read or
the runs used different questions.
