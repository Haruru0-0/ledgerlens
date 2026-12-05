"""Dense (Gemini) and sparse (BM25) text embeddings."""

import math
import time
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from fastembed import SparseEmbedding, SparseTextEmbedding
from google import genai
from google.genai import errors, types

from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter, with_retry

SparseVec = tuple[list[int], list[float]]

_CACHE_NAMESPACE = "gemini_embed"
_LIMITER_NAME = "gemini"
# With exponential backoff from 2s, six attempts wait 62s in total: longer than a
# per-minute rate window.
_ATTEMPTS = 6
_PACIFIC = ZoneInfo("America/Los_Angeles")


class GeminiEmbedder:
    """Cached, rate-limited Gemini embeddings, L2-normalised."""

    def __init__(
        self,
        client: Any,
        model: str,
        dim: int,
        batch: int,
        cache: DiskCache,
        limiter: RateLimiter,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.model = model
        self.dim = dim
        self.batch = batch
        self.cache = cache
        self.limiter = limiter
        self._sleep = sleep

    @classmethod
    def from_settings(cls, s: Settings, cache: DiskCache) -> "GeminiEmbedder":
        if not s.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        limiter = RateLimiter(
            s.embed_per_minute,
            60,
            daily_cap=s.embed_per_day,
            state_path=s.data_dir / "ratelimit.json",
            name=_LIMITER_NAME,
            today=_pacific_today,
        )
        client = genai.Client(api_key=s.gemini_api_key)
        return cls(client, s.embed_model, s.embed_dim, s.embed_batch, cache, limiter)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks for indexing.

        Raises `DailyQuotaExceeded` when the quota is used up. Batches finished before
        that stay cached.
        """
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors: dict[str, list[float]] = {}
        missing: list[str] = []
        for text in dict.fromkeys(texts):  # unique, in order of first appearance
            cached = self.cache.get(_CACHE_NAMESPACE, self._key(task, text))
            if cached is None:
                missing.append(text)
            else:
                vectors[text] = cached
        for start in range(0, len(missing), self.batch):
            chunk = missing[start : start + self.batch]
            for text, vector in zip(chunk, self._request(chunk, task), strict=True):
                self.cache.set(_CACHE_NAMESPACE, self._key(task, text), vector)
                vectors[text] = vector
        return [vectors[text] for text in texts]

    def _key(self, task: str, text: str) -> dict[str, Any]:
        return {"model": self.model, "dim": self.dim, "task": task, "text": text}

    def _request(self, texts: list[str], task: str) -> list[list[float]]:
        def call() -> Any:
            self.limiter.acquire()  # inside the retried call, so every attempt counts
            return self.client.models.embed_content(
                model=self.model,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )

        try:
            response = with_retry(
                call, attempts=_ATTEMPTS, is_retryable=_is_retryable, sleep=self._sleep
            )
        except errors.APIError as e:
            if e.code == 429:
                raise DailyQuotaExceeded(_LIMITER_NAME) from e
            raise
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise ValueError(f"Gemini returned {len(embeddings)} embeddings for {len(texts)} texts")
        return [_normalise(e.values) for e in embeddings]


def _is_retryable(e: Exception) -> bool:
    return isinstance(e, errors.APIError) and (e.code == 429 or 500 <= e.code < 600)


def _normalise(vector: list[float]) -> list[float]:
    # Gemini only returns unit vectors at the full 3072 dimensions.
    norm = math.hypot(*vector)
    return [x / norm for x in vector]


def _pacific_today(now: datetime | None = None) -> date:
    """The date in Pacific time, where Gemini's daily quota resets at midnight."""
    return (now or datetime.now(UTC)).astimezone(_PACIFIC).date()


class Bm25Embedder:
    """Sparse BM25 vectors, computed locally with fastembed."""

    def __init__(self) -> None:
        self._model = SparseTextEmbedding("Qdrant/bm25")

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return _to_sparse_vecs(self._model.embed(texts))

    def embed_query(self, text: str) -> SparseVec:
        return _to_sparse_vecs(self._model.query_embed(text))[0]


def _to_sparse_vecs(embeddings: Iterable[SparseEmbedding]) -> list[SparseVec]:
    return [([int(i) for i in e.indices], [float(v) for v in e.values]) for e in embeddings]
