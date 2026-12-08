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

__all__ = [
    "MIN_OVERLAP",
    "EvidenceNotFound",
    "Passage",
    "Question",
    "QuestionType",
    "SectionText",
    "Span",
    "is_relevant",
    "load_questions",
    "locate",
    "questions_digest",
    "resolve_evidence",
    "save_questions",
    "score",
]
