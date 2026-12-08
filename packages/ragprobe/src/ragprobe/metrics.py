"""Retrieval scores: did the system fetch the passages a question needs, and how early?"""

from ragprobe.evidence import Span

MIN_OVERLAP = 40
"""Characters a retrieved span must share with a gold span to count as relevant."""


def is_relevant(retrieved: Span, gold: Span) -> bool:
    """True if `retrieved` overlaps `gold` enough.

    It must be from the same document and section and share at least `MIN_OVERLAP`
    characters with the gold span, or cover the whole gold span if that is shorter.
    """
    if (retrieved.doc_id, retrieved.section) != (gold.doc_id, gold.section):
        return False
    overlap = min(retrieved.end, gold.end) - max(retrieved.start, gold.start)
    needed = min(MIN_OVERLAP, gold.end - gold.start)
    return overlap > 0 and overlap >= needed


def score(retrieved: list[Span], groups: list[list[Span]]) -> dict[str, float]:
    """Score one ranked retrieval (rank 1 first) against a question's gold groups.

    `recall@k` is the share of groups with a relevant span among the first k results.
    `rr` is 1 / the rank of the first result relevant to any group, or 0 if none of the
    first 10 is. Raises `ValueError` if there are no groups.
    """
    if not groups:
        raise ValueError("cannot score a question with no evidence groups")
    top = retrieved[:10]

    def first_rank(group: list[Span]) -> int | None:
        for rank, span in enumerate(top, start=1):
            if any(is_relevant(span, gold) for gold in group):
                return rank
        return None

    ranks = [first_rank(group) for group in groups]
    hits = [rank for rank in ranks if rank is not None]
    return {
        "recall@5": sum(rank <= 5 for rank in hits) / len(groups),
        "recall@10": len(hits) / len(groups),
        "rr": 1 / min(hits) if hits else 0.0,
    }
