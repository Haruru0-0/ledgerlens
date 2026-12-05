from pathlib import Path

import pytest

from ledgerlens.config import Settings, get_settings, load_companies


def test_load_companies_reads_ten_tickers_and_years() -> None:
    companies, years = load_companies()
    assert [c.ticker for c in companies][:3] == ["AAPL", "MSFT", "GOOGL"]
    assert len(companies) == 10
    assert list(years) == [2020, 2021, 2022, 2023, 2024]


def test_load_companies_works_from_any_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    companies, _ = load_companies()
    assert len(companies) == 10


def test_settings_defaults_without_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    for name in ("EMBED_MODEL", "EMBED_DIM", "RERANKER", "GEMINI_API_KEY", "QDRANT_URL"):
        monkeypatch.delenv(name, raising=False)
    s = Settings()
    assert s.embed_model == "gemini-embedding-001" and s.embed_dim == 768
    assert s.reranker == "auto" and s.gemini_api_key is None
    # Not "localhost": Windows tries ::1 first, and Qdrant is published on IPv4 only.
    assert s.qdrant_url == "http://127.0.0.1:6333"


def test_settings_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBED_PER_DAY", "5000")
    monkeypatch.setenv("EMBED_TOKENS_PER_MINUTE", "1000000")
    assert Settings().embed_per_day == 5000
    assert Settings().embed_tokens_per_minute == 1_000_000


def test_settings_treats_blank_env_values_as_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert Settings().gemini_api_key is None


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()
    assert get_settings() is get_settings()
    get_settings.cache_clear()
