# ragprobe

ragprobe scores a RAG (retrieval-augmented generation) system against a fixed set of test
questions. It knows nothing about the system it tests: it reads a question file, and later
versions compare the system's answers and sources with what each question expects.
It depends only on `pydantic` and the Python standard library.

## Question file

A question file is JSON Lines: one question per line, blank lines skipped. Every question
has an `id` (unique in the file), a `type` and the `question` text. Optional fields:
`dev` (part of the tuning set), `reviewed` (checked by a person), `unit` and `metadata`.
Unknown keys are rejected.

| type | must have | must not have |
| --- | --- | --- |
| `text` | `answer`, at least one non-empty `evidence` group | |
| `numbers` | `sql`, `expected` | |
| `multi_step` | `answer`, at least 2 `required_facts` | |
| `unanswerable` | | `answer`, `evidence`, `sql`, `expected` |

`evidence` is a list of groups of passages. Each passage is `{"doc_id", "section", "quote"}`,
with a word-for-word quote of 40 to 800 characters. Every group must be supported; the
passages inside a group are alternatives, so any one of them is enough.

```json
{"id": "msft-rd", "type": "text", "question": "How much did Microsoft spend on R&D in 2024?", "answer": "$29.5 billion", "evidence": [[{"doc_id": "MSFT-2024", "section": "Item 7", "quote": "Research and development expenses increased ... to $29.5 billion."}]]}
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
