"""The agent's `search_reports` tool: filters from the model's words, and its retriever.

The model names companies, years and a 10-K Item loosely ("JP Morgan", "item 1a").
They are resolved to the exact values stored with the chunks; anything unknown or
ambiguous raises `ToolInputError`, whose message goes back to the model so it can retry.
"""

import re
from dataclasses import dataclass
from typing import Any

from ledgerlens.cache import DiskCache
from ledgerlens.config import Company, Settings
from ledgerlens.models import Filters, SearchHit
from ledgerlens.rerank import CohereReranker, NoRerank
from ledgerlens.retrieve import Retriever, build_retriever

# Other names people use for a company, normalized like a query (see `_words`). Only
# companies in config/companies.yaml are matched.
_ALIASES: dict[str, list[str]] = {
    "GOOGL": ["google", "goog"],
    "JNJ": ["jj"],  # "J&J"
}
# A name part shorter than this ("a", "j") matches only if it is the whole name.
_MIN_PARTIAL = 3
# The Item number at the start, with an optional letter, before any title:
# "1A", "1A Risk Factors", "7. MD&A", "1 A". Not "1D", "123" or "1 Business" as 1B.
_ITEM = re.compile(r"^(?P<number>\d{1,2})(?:\s?(?P<letter>[A-C]))?(?!\w)", re.IGNORECASE)


class ToolInputError(ValueError):
    """The tool's arguments are wrong; the message tells the model how to fix them."""


@dataclass(frozen=True)
class SearchOutcome:
    hits: list[SearchHit]
    filters: Filters
    note: str | None = None
    rewrite: bool = False


SAME_SEARCH_NOTE = "Same search as before. Use different words, or answer with what you have."


class SearchTool:
    """Search the 10-K chunks with filters given in the model's own words."""

    def __init__(
        self,
        retriever: Retriever,
        companies: list[Company],
        years: range,
        *,
        k: int,
        candidates: int,
        max_rewrites: int,
    ) -> None:
        self.retriever = retriever
        self.companies = companies
        self.years = years
        self.k = k
        self.candidates = candidates
        self.max_rewrites = max_rewrites
        self.rewrites = 0  # rephrased searches that ran, over this question
        # Per filter set: the searches made (query -> hits) and how many were rewrites.
        self._seen: dict[tuple[tuple[Any, ...], ...], dict[str, list[SearchHit]]] = {}
        self._rewrites_by_filters: dict[tuple[tuple[Any, ...], ...], int] = {}
        self._names = {c.ticker: c.name for c in companies}

    def resolve_filters(
        self, companies: list[str] | None, years: list[int] | None, item: str | None
    ) -> Filters:
        """The stored filter values for the model's arguments; empty means no filter."""
        return Filters(
            tickers=_dedupe([self._ticker(c) for c in companies]) if companies else None,
            years=_dedupe([self._year(y) for y in years]) if years else None,
            items=[_item(item)] if item and item.strip() else None,
        )

    def search(
        self,
        query: str,
        companies: list[str] | None = None,
        years: list[int] | None = None,
        item: str | None = None,
    ) -> SearchOutcome:
        """The best chunks for `query` within the filters."""
        query = query.strip()
        if not query:
            raise ToolInputError("The search query is empty. Say what to look for.")
        filters = self.resolve_filters(companies, years, item)
        key = (
            tuple(sorted(set(filters.tickers or ()))),
            tuple(sorted(set(filters.years or ()))),
            tuple(sorted(set(filters.items or ()))),
        )
        normal = " ".join(query.lower().split())
        earlier = self._seen.setdefault(key, {})
        if normal in earlier:
            return SearchOutcome(hits=earlier[normal], filters=filters, note=SAME_SEARCH_NOTE)
        rewrite = bool(earlier)
        if rewrite and self._rewrites_by_filters.get(key, 0) >= self.max_rewrites:
            raise ToolInputError(
                "No more rephrased searches for these filters "
                f"(limit {self.max_rewrites}). Answer with what you have."
            )
        hits = self.retriever.search(query, filters, k=self.k, candidates=self.candidates)
        earlier[normal] = hits
        if rewrite:
            self._rewrites_by_filters[key] = self._rewrites_by_filters.get(key, 0) + 1
            self.rewrites += 1
        note = None
        if not hits:
            note = "No passages matched. Try other words or fewer filters."
        return SearchOutcome(hits=hits, filters=filters, note=note, rewrite=rewrite)

    def company_name(self, ticker: str) -> str:
        """The company's name, or `ticker` itself if it is not in scope."""
        return self._names.get(ticker, ticker)

    def _ticker(self, raw: str) -> str:
        words = _words(raw)
        query = "".join(words)
        for c in self.companies:
            if query == c.ticker.lower():
                return c.ticker
        found = {
            c.ticker
            for c in self.companies
            if any(_matches(words, name) for name in [c.name, *_ALIASES.get(c.ticker, [])])
        }
        if len(found) == 1:
            return found.pop()
        reason = (
            "matches more than one company. Give one company per entry"
            if found
            else "is not a company in scope"
        )
        choices = ", ".join(f"{c.ticker} ({c.name})" for c in self.companies)
        raise ToolInputError(f"{raw!r} {reason}. Use one of: {choices}.")

    def _year(self, year: int) -> int:
        if year not in self.years:
            first, last = self.years[0], self.years[-1]
            raise ToolInputError(
                f"Fiscal year {year} is out of scope. Use years in {first}-{last}."
            )
        return year


def build_agent_retriever(
    s: Settings, cache: DiskCache, *, rerank_fallback: bool = True
) -> Retriever:
    """Hybrid search, reranked by Cohere if there is a key. Never the local reranker.

    With `rerank_fallback`, the hybrid order is kept once Cohere's quota is used up;
    without it `RerankQuotaExceeded` is raised, so a run never switches reranker midway.
    """
    retriever = build_retriever(s, cache, mode="hybrid", rerank="none")
    if s.cohere_api_key:
        retriever.reranker = CohereReranker.from_settings(s, cache)
        retriever.fallback = NoRerank() if rerank_fallback else None
    return retriever


def _words(text: str) -> list[str]:
    """Lower-case alphanumeric words, with "and" and "&" dropped."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w != "and"]


def _matches(words: list[str], name: str) -> bool:
    """Whether the query is the start of `name` from one of its words, or contains
    the whole of `name` from one of the query's words.

    Matching from word starts keeps "pineapple" from being Apple.
    """
    query = "".join(words)
    if not query:
        return False
    name_words = _words(name)
    full = "".join(name_words)
    if query == full:
        return True
    if len(query) >= _MIN_PARTIAL and any(
        "".join(name_words[i:]).startswith(query) for i in range(len(name_words))
    ):
        return True
    return any("".join(words[i:]).startswith(full) for i in range(len(words)))


def _item(raw: str) -> str:
    text = re.sub(r"^item\s*", "", raw.strip(), flags=re.IGNORECASE)
    m = _ITEM.match(text)
    if not m or int(m.group("number")) == 0:
        raise ToolInputError(
            f"{raw!r} is not a 10-K Item. Use a number with an optional letter, like 7 or 1A."
        )
    return f"{int(m.group('number'))}{(m.group('letter') or '').upper()}"


def _dedupe[T](values: list[T]) -> list[T]:
    return list(dict.fromkeys(values))
