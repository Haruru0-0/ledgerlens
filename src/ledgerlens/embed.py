"""Dense (Gemini) and sparse (BM25) text embeddings."""

import logging
import math
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from fastembed import SparseEmbedding, SparseTextEmbedding
from google import genai
from google.genai import errors, types

from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings
from ledgerlens.ratelimit import DailyQuotaExceeded, RateLimiter, TokenPacer, with_retry

logger = logging.getLogger(__name__)

SparseVec = tuple[list[int], list[float]]

_CACHE_NAMESPACE = "gemini_embed"
_LIMITER_NAME = "gemini"
# With exponential backoff from 2s, six attempts wait 62s in total: longer than a
# per-minute rate window.
_ATTEMPTS = 6
# English runs at about 4 characters per token; 3 leaves room for the tables in filings.
_CHARS_PER_TOKEN = 3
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
        pacer: TokenPacer,
        *,
        api_key: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.model = model
        self.dim = dim
        self.batch = batch
        self.cache = cache
        self.limiter = limiter
        self.pacer = pacer
        self._api_key = api_key  # only to keep it out of the log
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
        return cls(
            client,
            s.embed_model,
            s.embed_dim,
            s.embed_batch,
            cache,
            limiter,
            TokenPacer(s.embed_tokens_per_minute, 60),
            api_key=s.gemini_api_key,
        )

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
        for batch in self._batches(missing):
            for text, vector in zip(batch, self._request(batch, task), strict=True):
                self.cache.set(_CACHE_NAMESPACE, self._key(task, text), vector)
                vectors[text] = vector
        return [vectors[text] for text in texts]

    def _batches(self, texts: list[str]) -> Iterator[list[str]]:
        """Split `texts` into requests within both the batch size and the token budget.

        A text that is over the budget on its own gets a request to itself.
        """
        batch: list[str] = []
        tokens = 0
        for text in texts:
            size = _estimate_tokens(text)
            if batch and (len(batch) >= self.batch or tokens + size > self.pacer.max_tokens):
                yield batch
                batch, tokens = [], 0
            batch.append(text)
            tokens += size
        if batch:
            yield batch

    def _key(self, task: str, text: str) -> dict[str, Any]:
        return {"model": self.model, "dim": self.dim, "task": task, "text": text}

    def _request(self, texts: list[str], task: str) -> list[list[float]]:
        tokens = sum(map(_estimate_tokens, texts))

        def call() -> Any:
            # Inside the retried call, so every attempt counts. The pacer comes last:
            # it must record the time at which the tokens are really sent.
            self.limiter.acquire()
            self.pacer.acquire(tokens)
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
                # The message names the exhausted quota, which may not be a daily one.
                logger.warning(
                    "Gemini still answers 429 after %d attempts: %s",
                    _ATTEMPTS,
                    self._redact(str(e.message)),
                )
                raise DailyQuotaExceeded(_LIMITER_NAME) from e
            raise
        embeddings = response.embeddings or []
        if len(embeddings) != len(texts):
            raise ValueError(f"Gemini returned {len(embeddings)} embeddings for {len(texts)} texts")
        return [_normalise(e.values) for e in embeddings]

    def _redact(self, message: str) -> str:
        return message.replace(self._api_key, "[redacted]") if self._api_key else message


def _estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / _CHARS_PER_TOKEN)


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
