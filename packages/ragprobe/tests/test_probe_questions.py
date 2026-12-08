import json
from pathlib import Path
from typing import Any

import pytest
import ragprobe
from pydantic import ValidationError
from ragprobe.questions import (
    Passage,
    Question,
    load_questions,
    questions_digest,
    save_questions,
)

QUOTE = "Research and development expense was $13.6 billion in fiscal 2024."
QUOTE_2 = "Revenue grew eight percent, driven by strong demand in the cloud segment."


def passage(quote: str = QUOTE) -> dict[str, Any]:
    return {"doc_id": "MSFT-2024", "section": "Item 7", "quote": quote}


def valid_raw() -> dict[str, dict[str, Any]]:
    return {
        "text": {
            "id": "q-text",
            "type": "text",
            "question": "How much did Microsoft spend on R&D?",
            "answer": "$13.6 billion",
            "evidence": [[passage()]],
        },
        "numbers": {
            "id": "q-num",
            "type": "numbers",
            "question": "What was Apple's revenue in 2024?",
            "sql": "SELECT value FROM metrics WHERE ticker = 'AAPL'",
            "expected": 391.0,
            "unit": "USD billions",
        },
        "multi_step": {
            "id": "q-multi",
            "type": "multi_step",
            "question": "Which company grew revenue faster?",
            "answer": "Microsoft",
            "required_facts": ["Microsoft grew 16%", "Apple grew 2%"],
        },
        "unanswerable": {
            "id": "q-none",
            "type": "unanswerable",
            "question": "What will Apple's revenue be in 2030?",
        },
    }


def all_valid() -> list[Question]:
    return [Question.model_validate(raw) for raw in valid_raw().values()]


def test_round_trip(tmp_path: Path) -> None:
    questions = all_valid()
    questions[0] = questions[0].model_copy(
        update={"dev": True, "reviewed": True, "metadata": {"source": "hand"}}
    )
    path = tmp_path / "questions.jsonl"
    save_questions(path, questions)
    assert load_questions(path) == questions


def test_save_writes_one_json_per_line_without_defaults(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    save_questions(path, all_valid())
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    first = json.loads(lines[3])
    assert first == valid_raw()["unanswerable"]
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("text", "answer"),
        ("text", "evidence"),
        ("numbers", "sql"),
        ("numbers", "expected"),
        ("multi_step", "answer"),
        ("multi_step", "required_facts"),
    ],
)
def test_missing_required_field_is_rejected(kind: str, field: str) -> None:
    raw = valid_raw()[kind]
    del raw[field]
    with pytest.raises(ValidationError, match=field):
        Question.model_validate(raw)


def test_text_needs_a_non_empty_evidence_group() -> None:
    raw = valid_raw()["text"]
    raw["evidence"] = [[]]
    with pytest.raises(ValidationError, match="evidence"):
        Question.model_validate(raw)


@pytest.mark.parametrize("kind", ["text", "multi_step"])
def test_an_empty_evidence_group_is_rejected(kind: str) -> None:
    raw = valid_raw()[kind]
    raw["evidence"] = [[passage()], []]
    with pytest.raises(ValidationError, match="'evidence' groups must not be empty"):
        Question.model_validate(raw)


def test_multi_step_needs_two_required_facts() -> None:
    raw = valid_raw()["multi_step"]
    raw["required_facts"] = ["only one"]
    with pytest.raises(ValidationError, match="required_facts"):
        Question.model_validate(raw)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("answer", "something"),
        ("evidence", [[passage()]]),
        ("sql", "SELECT 1"),
        ("expected", 1.0),
    ],
)
def test_unanswerable_rejects_answer_fields(field: str, value: Any) -> None:
    raw = valid_raw()["unanswerable"]
    raw[field] = value
    with pytest.raises(ValidationError, match=field):
        Question.model_validate(raw)


def test_quote_length_limits() -> None:
    Passage(doc_id="d", section="s", quote="x" * 40)
    Passage(doc_id="d", section="s", quote="x" * 800)
    with pytest.raises(ValidationError):
        Passage(doc_id="d", section="s", quote="x" * 39)
    with pytest.raises(ValidationError):
        Passage(doc_id="d", section="s", quote="x" * 801)


def test_unknown_key_is_rejected() -> None:
    raw = valid_raw()["text"]
    raw["difficulty"] = "hard"
    with pytest.raises(ValidationError):
        Question.model_validate(raw)
    with pytest.raises(ValidationError):
        Passage.model_validate({**passage(), "page": 3})


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_bad_json_names_the_line(tmp_path: Path) -> None:
    raw = valid_raw()
    path = tmp_path / "q.jsonl"
    write_lines(path, [json.dumps(raw["text"]), json.dumps(raw["numbers"]), "{not json"])
    with pytest.raises(ValueError, match="line 3"):
        load_questions(path)


def test_invalid_question_names_the_line(tmp_path: Path) -> None:
    raw = valid_raw()
    del raw["numbers"]["sql"]
    path = tmp_path / "q.jsonl"
    write_lines(path, [json.dumps(raw["text"]), json.dumps(raw["numbers"])])
    with pytest.raises(ValueError, match="line 2"):
        load_questions(path)


def test_duplicate_id_names_id_and_line(tmp_path: Path) -> None:
    raw = valid_raw()
    path = tmp_path / "q.jsonl"
    write_lines(
        path,
        [json.dumps(raw["text"]), json.dumps(raw["numbers"]), json.dumps(raw["text"])],
    )
    with pytest.raises(ValueError, match=r"q-text.*line 3|line 3.*q-text"):
        load_questions(path)


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    raw = valid_raw()
    path = tmp_path / "q.jsonl"
    write_lines(path, ["", json.dumps(raw["text"]), "   ", "", json.dumps(raw["unanswerable"])])
    assert [q.id for q in load_questions(path)] == ["q-text", "q-none"]


def test_digest_ignores_reviewed_and_order() -> None:
    questions = all_valid()
    reordered = list(reversed(questions))
    reordered[0] = reordered[0].model_copy(update={"reviewed": True})
    assert questions_digest(questions) == questions_digest(reordered)


def test_digest_changes_with_a_quote() -> None:
    questions = all_valid()
    changed = list(questions)
    changed[0] = Question.model_validate({**valid_raw()["text"], "evidence": [[passage(QUOTE_2)]]})
    assert questions_digest(questions) != questions_digest(changed)


def test_digest_is_hex_sha256() -> None:
    digest = questions_digest(all_valid())
    assert len(digest) == 64
    int(digest, 16)


def test_ragprobe_never_imports_ledgerlens() -> None:
    package_dir = Path(ragprobe.__file__).parent
    files = list(package_dir.rglob("*.py"))
    assert files
    for file in files:
        text = file.read_text(encoding="utf-8")
        assert "ledgerlens" not in text, f"{file.name} mentions ledgerlens"


def test_round_trip_keeps_unicode_line_breaks_in_quotes(tmp_path: Path) -> None:
    raw = valid_raw()
    raw["text"]["evidence"] = [[passage(QUOTE + "\u2028Second line\u0085third line")]]
    raw["text"]["answer"] = "$13.6\u2028billion"
    questions = [Question.model_validate(raw["text"]), Question.model_validate(raw["numbers"])]
    path = tmp_path / "q.jsonl"
    save_questions(path, questions)
    assert load_questions(path) == questions


def test_crlf_file_loads_and_line_numbers_count_only_newlines(tmp_path: Path) -> None:
    raw = valid_raw()
    raw["text"]["answer"] = "a\u2028b"
    path = tmp_path / "q.jsonl"
    lines = [json.dumps(raw["text"], ensure_ascii=False), json.dumps(raw["numbers"]), "{bad"]
    path.write_bytes("\r\n".join(lines).encode("utf-8") + b"\r\n")
    with pytest.raises(ValueError, match="line 3"):
        load_questions(path)
    path.write_bytes("\r\n".join(lines[:2]).encode("utf-8") + b"\r\n")
    assert [q.id for q in load_questions(path)] == ["q-text", "q-num"]


def test_bom_file_loads_and_line_numbers_are_unchanged(tmp_path: Path) -> None:
    raw = valid_raw()
    path = tmp_path / "q.jsonl"
    lines = [json.dumps(raw["text"]), json.dumps(raw["numbers"])]
    path.write_bytes(b"\xef\xbb\xbf" + "\n".join(lines).encode("utf-8") + b"\n")
    assert [q.id for q in load_questions(path)] == ["q-text", "q-num"]
    path.write_bytes(b"\xef\xbb\xbf" + "\n".join([*lines, "{bad"]).encode("utf-8") + b"\n")
    with pytest.raises(ValueError, match="line 3"):
        load_questions(path)
