"""Dense (Gemini) and sparse (BM25) text embeddings."""

import logging
import math
import re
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
# Requests are filled only this far, so that one stays within the quota even if its text
# is denser than estimated.
_PACK_FRACTION = 0.75
# A minute, plus slack: the server counts a request a little after it is sent.
_TOKEN_WINDOW_S = 62
# How a 429 names the tokens-per-minute quota, as opposed to the request quotas.
_TOKEN_QUOTA = re.compile(r"tokens[ _]?per[ _]?minute|input_token", re.IGNORECASE)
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
            TokenPacer(s.embed_tokens_per_minute, _TOKEN_WINDOW_S),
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
            for text, vector in self._embed_batch(batch, task):
                self.cache.set(_CACHE_NAMESPACE, self._key(task, text), vector)
                vectors[text] = vector
        return [vectors[text] for text in texts]

    def _batches(self, texts: list[str]) -> Iterator[list[str]]:
        """Split `texts` into requests within both the batch size and the token limit.

        The limit is `_PACK_FRACTION` of the per-minute budget. A text that is over it
        on its own gets a request to itself.
        """
        limit = self.pacer.max_tokens * _PACK_FRACTION
        batch: list[str] = []
        tokens = 0
        for text in texts:
            size = _estimate_tokens(text)
            if batch and (len(batch) >= self.batch or tokens + size > limit):
                yield batch
                batch, tokens = [], 0
            batch.append(text)
            tokens += size
        if batch:
            yield batch

    def _embed_batch(self, texts: list[str], task: str) -> Iterator[tuple[str, list[float]]]:
        """Yield each text with its vector, as the requests for them succeed.

        A batch that the token quota still refuses after the retries is sent in halves.
        Raises `DailyQuotaExceeded` for any other lasting 429.
        """
        try:
            vectors = self._request(texts, task)
        except errors.APIError as e:
            if e.code != 429:
                raise
            split = len(texts) > 1 and _is_token_quota(e)
            # The message names the exhausted quota, which may not be a daily one.
            logger.warning(
                "Gemini still answers 429 after %d attempts%s: %s",
                _ATTEMPTS,
                f"; sending the {len(texts)} texts in two halves" if split else "",
                self._redact(str(e.message)),
            )
            if not split:
                raise DailyQuotaExceeded(_LIMITER_NAME) from e
        else:
            yield from zip(texts, vectors, strict=True)
            return
        half = len(texts) // 2
        yield from self._embed_batch(texts[:half], task)
        yield from self._embed_batch(texts[half:], task)

    def _key(self, task: str, text: str) -> dict[str, Any]:
        return {"model": self.model, "dim": self.dim, "task": task, "text": text}

    def _request(self, texts: list[str], task: str) -> list[list[float]]:
        tokens = sum(map(_estimate_tokens, texts))

        def call() -> Any:
            # Inside the retried call, so every attempt counts. Both limiters must
            # record the time of sending, so wait for token room before either does.
            self.pacer.wait(tokens)
            self.limiter.acquire()
            self.pacer.record(tokens)
            return self.client.models.embed_content(
                model=self.model,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )

        response = with_retry(
            call, attempts=_ATTEMPTS, is_retryable=_is_retryable, sleep=self._sleep
        )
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


def _is_token_quota(e: errors.APIError) -> bool:
    return _TOKEN_QUOTA.search(f"{e.message} {e.details}") is not None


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
