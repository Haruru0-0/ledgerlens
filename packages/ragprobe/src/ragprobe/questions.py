"""The question file: one checked question per line, in JSON.

Each question has a type, and each type needs its own fields: a `text` question needs an
answer and the passages that prove it, a `numbers` question needs the SQL that gives the
expected value, a `multi_step` question needs an answer and the facts it is built from,
and an `unanswerable` question must not carry any answer at all.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

QuestionType = Literal["text", "numbers", "multi_step", "unanswerable"]


class Passage(BaseModel):
    """A piece of a source document that supports an answer, quoted word for word."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    section: str
    quote: str = Field(min_length=40, max_length=800)


class Question(BaseModel):
    """One test question with what a correct answer needs.

    `evidence` is a list of groups. A good answer must be backed by every group, and
    the passages inside one group are alternatives: any one of them is enough.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    type: QuestionType
    question: str
    dev: bool = False
    reviewed: bool = False
    answer: str | None = None
    evidence: list[list[Passage]] = []
    required_facts: list[str] = []
    sql: str | None = None
    expected: float | str | None = None
    unit: str | None = None
    metadata: dict[str, Any] = {}

    @model_validator(mode="after")
    def _check_fields_for_type(self) -> Self:
        problems: list[str] = []
        if self.type in ("text", "multi_step") and self.answer is None:
            problems.append("needs an 'answer'")
        if self.type == "text" and not self.evidence:
            problems.append("needs at least one 'evidence' group")
        if any(not group for group in self.evidence):
            # An empty group can never be found, so recall could never reach 1.0.
            problems.append("'evidence' groups must not be empty")
        if self.type == "numbers":
            if self.sql is None:
                problems.append("needs 'sql'")
            if self.expected is None:
                problems.append("needs an 'expected' value")
        if self.type == "multi_step" and len(self.required_facts) < 2:
            problems.append("needs at least 2 'required_facts'")
        if self.type == "unanswerable":
            for name in ("answer", "sql", "expected"):
                if getattr(self, name) is not None:
                    problems.append(f"must not have '{name}'")
            if self.evidence:
                problems.append("must not have 'evidence'")
        if problems:
            raise ValueError(f"{self.type} question {self.id!r} " + "; ".join(problems))
        return self


def load_questions(path: Path) -> list[Question]:
    """Read and check a question file.

    Lines end only at a newline (a carriage return before it is allowed), so quotes
    holding other Unicode line breaks such as U+2028 or U+0085 stay on their line.
    A UTF-8 byte-order mark at the start is ignored. Blank lines are skipped. Raises
    `ValueError` naming the line number when a line is not valid JSON, is not a valid
    question, or repeats an id used earlier.
    """
    questions: list[Question] = []
    seen: dict[str, int] = {}
    # Not `read_text().splitlines()`: both treat more characters than "\n" as line breaks.
    text = path.read_bytes().decode("utf-8-sig")
    for number, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.removesuffix("\r")
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}: line {number}: not valid JSON ({error})") from error
        try:
            question = Question.model_validate(raw)
        except ValidationError as error:
            raise ValueError(f"{path}: line {number}: invalid question: {error}") from error
        if question.id in seen:
            raise ValueError(
                f"{path}: line {number}: duplicate id {question.id!r} "
                f"(first used on line {seen[question.id]})"
            )
        seen[question.id] = number
        questions.append(question)
    return questions


def save_questions(path: Path, questions: list[Question]) -> None:
    """Write questions one JSON object per line, leaving out fields at their defaults.

    The file is written to a temporary file next to `path` and then moved into place,
    so a crash never leaves a half-written question file.
    """
    text = "".join(q.model_dump_json(exclude_defaults=True) + "\n" for q in questions)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)


def questions_digest(questions: list[Question]) -> str:
    """Return a SHA-256 fingerprint of the questions and their evidence.

    Only the id, the question text and the evidence go in, so marking a question as
    reviewed or reordering the file keeps the same digest, while editing a quote changes it.
    """
    items = sorted(
        (
            {
                "id": q.id,
                "question": q.question,
                "evidence": [[p.model_dump() for p in group] for group in q.evidence],
            }
            for q in questions
        ),
        key=lambda item: str(item["id"]),
    )
    payload = json.dumps(items, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
