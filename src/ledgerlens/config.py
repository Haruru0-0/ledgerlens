"""Runtime settings, the company/year scope and the financial metric map."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]

EmbedProvider = Literal["local", "gemini"]
# How each provider's chunks are cut. "fixed500t" also keeps a chunk within the token
# limit of the local model.
_STRATEGIES: dict[EmbedProvider, str] = {"local": "fixed500t", "gemini": "fixed500"}


class Settings(BaseSettings):
    """Settings read from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,  # the input holds API keys
    )

    gemini_api_key: str | None = None
    cohere_api_key: str | None = None
    sec_user_agent: str | None = None
    qdrant_url: str = "http://127.0.0.1:6333"
    data_dir: Path = Path("data")
    embed_provider: EmbedProvider = "local"
    local_embed_model: str = "BAAI/bge-base-en-v1.5"
    local_model_dir: Path | None = None  # DATA_DIR/models if not set
    local_embed_batch: PositiveInt = 1  # padding makes larger batches slower on a CPU
    local_embed_threads: PositiveInt | None = None  # onnxruntime's choice if not set
    local_embed_max_tokens: PositiveInt = 512  # what the local model reads of a text
    # The settings from `embed_model` to `embed_tokens_per_minute` are Gemini's, except
    # `embed_dim`, which is the vector size of either provider.
    embed_model: str = "gemini-embedding-001"
    embed_dim: PositiveInt = 768
    embed_batch: PositiveInt = 100
    embed_per_minute: PositiveInt = 100
    # A cap on requests (every attempt, retries too) per Pacific day. Gemini's free tier
    # instead caps embedded texts, at 1,000 a day, and a request holds up to `embed_batch`
    # of them: this setting does not keep a run within Google's cap, which shows as a 429.
    embed_per_day: PositiveInt = 1000
    embed_tokens_per_minute: PositiveInt = 30000
    cohere_model: str = "rerank-v3.5"
    cohere_per_minute: PositiveInt = 10
    # Calls per calendar month (local time), counting retries; Cohere's trial keys allow 1,000.
    cohere_per_month: PositiveInt = 1000
    sec_per_second: PositiveInt = 8
    collection: str = ""  # if not set, named after the embedding provider
    reranker: Literal["none", "cohere", "local", "auto"] = "auto"
    local_reranker_model: str = "BAAI/bge-reranker-base"
    # The agent's language model (Gemini). The limits are guesses at the free tier's;
    # confirm them in Google AI Studio. The daily cap counts every attempt, per Pacific day.
    agent_model: str = "gemini-3.5-flash-lite"
    agent_per_minute: PositiveInt = 10
    agent_per_day: PositiveInt = 250
    agent_max_output_tokens: PositiveInt = 2048
    # Steps (turns of tool calls) per question before it must answer; a question makes up
    # to agent_max_steps + 1 model calls.
    agent_max_steps: PositiveInt = 8
    agent_max_rewrites: NonNegativeInt = 2  # query rewrites after weak search results
    agent_search_k: PositiveInt = 6  # chunks a search returns to the agent
    agent_search_candidates: PositiveInt = 30  # chunks fetched before reranking
    sql_row_limit: PositiveInt = 50
    sql_timeout_s: PositiveFloat = 5.0

    @model_validator(mode="after")
    def _resolve_collection(self) -> "Settings":
        if not self.collection:
            self.collection = self._default_collection(self.embed_provider)
        self._check_collection()
        return self

    @property
    def chunk_strategy(self) -> str:
        """The name of the way chunks are cut for the embedding provider."""
        return _STRATEGIES[self.embed_provider]

    @property
    def model_dir(self) -> Path:
        """Where the files of the local models (embedding, BM25, reranking) are kept."""
        return self.local_model_dir or self.data_dir / "models"

    def with_collection(self, collection: str) -> "Settings":
        """A copy that uses `collection`, checked like the COLLECTION setting."""
        copy = self.model_copy(update={"collection": collection})
        copy._check_collection()
        return copy

    def _default_collection(self, provider: EmbedProvider) -> str:
        name = f"chunks_{_STRATEGIES[provider]}"
        if provider == "gemini":
            return name
        return f"{name}_{self.local_embed_model.rsplit('/', 1)[-1]}"

    def _check_collection(self) -> None:
        """Refuse the other provider's default collection: their vectors must not mix."""
        other: EmbedProvider = "gemini" if self.embed_provider == "local" else "local"
        if self.collection == self._default_collection(other):
            raise ValueError(
                f"collection {self.collection!r} belongs to the other embedding provider "
                f"({other}), but EMBED_PROVIDER is {self.embed_provider}. "
                "Unset COLLECTION or choose another name."
            )


@lru_cache
def get_settings() -> Settings:
    return Settings()


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str


def load_companies(path: Path = Path("config/companies.yaml")) -> tuple[list[Company], range]:
    """Return the companies and fiscal years in scope.

    A relative `path` is resolved against the repository root, not the working directory.
    """
    if not path.is_absolute():
        path = _REPO_ROOT / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    companies = [Company(ticker=c["ticker"], name=c["name"]) for c in raw["companies"]]
    years = raw["fiscal_years"]
    return companies, range(years["first"], years["last"] + 1)


MetricKind = Literal["duration", "instant"]


@dataclass(frozen=True)
class MetricDef:
    name: str
    description: str
    kind: MetricKind  # a figure over the fiscal year, or at its end
    unit: str
    tags: list[str]  # us-gaap XBRL tags, in order of preference
    overrides: dict[str, list[str]] = field(default_factory=dict)  # ticker -> tags
    # ticker -> fiscal year -> a note on a figure that is not comparable
    notes: dict[str, dict[int, str]] = field(default_factory=dict)


def load_metric_map(path: Path = Path("config/metrics.yaml")) -> list[MetricDef]:
    """Return the financial metrics to extract.

    A relative `path` is resolved against the repository root, not the working directory.
    """
    if not path.is_absolute():
        path = _REPO_ROOT / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    metrics = [MetricDef(**{**m, "notes": _note_years(m)}) for m in raw["metrics"]]
    for metric in metrics:
        if metric.kind not in get_args(MetricKind):
            raise ValueError(f"metric {metric.name!r} has unknown kind {metric.kind!r}")
    return metrics


def _note_years(metric: dict[str, Any]) -> dict[str, dict[int, str]]:
    """Return the metric's notes with the fiscal years as ints, even if quoted."""
    notes: dict[str, dict[int, str]] = {}
    for ticker, by_year in (metric.get("notes") or {}).items():
        notes[ticker] = {}
        for year, text in by_year.items():
            try:
                notes[ticker][int(year)] = text
            except ValueError:
                raise ValueError(
                    f"metric {metric.get('name')!r} has a note for {ticker} under {year!r}, "
                    "which is not a fiscal year"
                ) from None
    return notes
