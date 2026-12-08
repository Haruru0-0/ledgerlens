"""Rerankers: Cohere's hosted model and a local cross-encoder."""

import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

import cohere
import httpx
from cohere.core.api_error import ApiError
from fastembed.rerank.cross_encoder import TextCrossEncoder

from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.embed import ModelUnavailable
from ledgerlens.models import SearchHit
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter, with_retry

_CACHE_NAMESPACE = "cohere_rerank"
_LIMITER_NAME = "cohere"
# With exponential backoff from 2s, six attempts wait 62s in total: longer than a
# per-minute rate window.
_ATTEMPTS = 6


class RerankQuotaExceeded(Exception):
    """The reranking service has no calls left for us."""


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Return the best `top_k` hits, scored by the reranker, highest first."""
        ...


class NoRerank:
    """Keeps the search order: the fallback once a hosted reranker's quota is used up."""

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Return the first `top_k` hits unchanged."""
        return hits[:top_k]


class CohereReranker:
    """Cached, rate-limited reranking with Cohere."""

    def __init__(
        self,
        client: Any,
        model: str,
        cache: DiskCache,
        limiter: RateLimiter,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.model = model
        self.cache = cache
        self.limiter = limiter
        self._sleep = sleep

    @classmethod
    def from_settings(cls, s: Settings, cache: DiskCache) -> "CohereReranker":
        if not s.cohere_api_key:
            raise ValueError("COHERE_API_KEY is not set")
        # Trial keys have a monthly cap. The count is local: calls made with the same key
        # elsewhere don't show in it, so Cohere's 429 can still come first.
        limiter = RateLimiter(
            s.cohere_per_minute,
            60,
            state_path=s.data_dir / "ratelimit.json",
            name=_LIMITER_NAME,
            monthly_cap=s.cohere_per_month,
        )
        return cls(cohere.ClientV2(api_key=s.cohere_api_key), s.cohere_model, cache, limiter)

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Return the best `top_k` hits by Cohere's relevance score.

        Raises `RerankQuotaExceeded` when the quota or rate limit does not let the
        call through.
        """
        if not hits:
            return []
        texts = [hit.chunk.text for hit in hits]
        # Chunk ids come from positions, so the text under an id can change.
        key = {
            "model": self.model,
            "query": query,
            "ids": [hit.chunk.id for hit in hits],
            "texts": texts,
        }
        scores: list[float] | None = self.cache.get(_CACHE_NAMESPACE, key)
        if scores is None:
            scores = self._request(query, texts)
            self.cache.set(_CACHE_NAMESPACE, key, scores)
        return _best(hits, scores, top_k)

    def _request(self, query: str, documents: list[str]) -> list[float]:
        """One score per document, in the order of `documents`."""

        def call() -> Any:
            self.limiter.acquire()  # inside the retried call, so every attempt counts
            return self.client.rerank(
                model=self.model,
                query=query,
                documents=documents,
                # The SDK's own retries would bypass the limiter.
                request_options={"max_retries": 0},
            )

        try:
            response = with_retry(
                call, attempts=_ATTEMPTS, is_retryable=_is_retryable, sleep=self._sleep
            )
        except DailyQuotaExceeded as e:
            raise RerankQuotaExceeded(str(e)) from e
        except ApiError as e:
            if e.status_code == 429:
                raise RerankQuotaExceeded(f"Cohere rate or trial limit reached: {e.body}") from e
            raise
        scores = {item.index: item.relevance_score for item in response.results}
        if sorted(scores) != list(range(len(documents))):
            raise ValueError(f"Cohere returned {len(scores)} scores for {len(documents)} texts")
        return [scores[i] for i in range(len(documents))]


class LocalReranker:
    """Reranking with a cross-encoder that runs on this machine."""

    def __init__(self, model_name: str, model_dir: Path) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self._model: TextCrossEncoder | None = None

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """Return the best `top_k` hits by the cross-encoder's score.

        The first call loads the model, downloading it if it is not in `model_dir`;
        raises `ModelUnavailable` if that fails.
        """
        if not hits:
            return []
        if self._model is None:
            try:
                self._model = TextCrossEncoder(self.model_name, cache_dir=str(self.model_dir))
            except Exception as e:
                raise ModelUnavailable(
                    f"Could not load the reranking model {self.model_name} "
                    f"into {self.model_dir}: {e}"
                ) from e
        scores = self._model.rerank(query, [hit.chunk.text for hit in hits])
        return _best(hits, scores, top_k)


def _best(hits: list[SearchHit], scores: Iterable[float], top_k: int) -> list[SearchHit]:
    scored = [replace(hit, score=float(s)) for hit, s in zip(hits, scores, strict=True)]
    return sorted(scored, key=lambda hit: hit.score, reverse=True)[:top_k]


def _is_retryable(e: Exception) -> bool:
    if isinstance(e, httpx.TransportError):
        return True
    if not isinstance(e, ApiError) or e.status_code is None:
        return False
    return e.status_code == 429 or 500 <= e.status_code < 600
