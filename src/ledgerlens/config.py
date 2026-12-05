"""Runtime settings, the company/year scope and the financial metric map."""

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, get_args

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Settings read from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    gemini_api_key: str | None = None
    cohere_api_key: str | None = None
    sec_user_agent: str | None = None
    qdrant_url: str = "http://127.0.0.1:6333"
    data_dir: Path = Path("data")
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768
    embed_batch: int = 100
    embed_per_minute: int = 100
    embed_per_day: int = 1000
    embed_tokens_per_minute: int = 30000
    cohere_model: str = "rerank-v3.5"
    cohere_per_minute: int = 10
    sec_per_second: int = 8
    collection: str = "chunks_fixed500"
    reranker: Literal["none", "cohere", "local", "auto"] = "auto"
    local_reranker_model: str = "BAAI/bge-reranker-base"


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


def load_metric_map(path: Path = Path("config/metrics.yaml")) -> list[MetricDef]:
    """Return the financial metrics to extract.

    A relative `path` is resolved against the repository root, not the working directory.
    """
    if not path.is_absolute():
        path = _REPO_ROOT / path
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    metrics = [MetricDef(**m) for m in raw["metrics"]]
    for metric in metrics:
        if metric.kind not in get_args(MetricKind):
            raise ValueError(f"metric {metric.name!r} has unknown kind {metric.kind!r}")
    return metrics
