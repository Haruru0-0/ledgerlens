"""ragprobe: score any RAG system against a checked question file."""

from ragprobe.evidence import EvidenceNotFound, SectionText, Span, locate, resolve_evidence
from ragprobe.metrics import MIN_OVERLAP, is_relevant, score
from ragprobe.questions import (
    Passage,
    Question,
    QuestionType,
    load_questions,
    questions_digest,
    save_questions,
)
from ragprobe.runs import (
    Change,
    Comparison,
    QuestionResult,
    Retrieve,
    RunResult,
    compare,
    load_run,
    markdown_table,
    run_retrieval,
    save_run,
)

__all__ = [
    "MIN_OVERLAP",
    "Change",
    "Comparison",
    "EvidenceNotFound",
    "Passage",
    "Question",
    "QuestionResult",
    "QuestionType",
    "Retrieve",
    "RunResult",
    "SectionText",
    "Span",
    "compare",
    "is_relevant",
    "load_questions",
    "load_run",
    "locate",
    "markdown_table",
    "questions_digest",
    "resolve_evidence",
    "run_retrieval",
    "save_questions",
    "save_run",
    "score",
]
