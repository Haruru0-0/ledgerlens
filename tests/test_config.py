from pathlib import Path
from typing import Any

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
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    s = Settings()
    assert s.embed_provider == "local" and s.local_embed_model == "BAAI/bge-base-en-v1.5"
    assert s.collection == "chunks_fixed500t_bge-base-en-v1.5"
    assert s.model_dir == Path("data") / "models"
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


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, **values)


@pytest.fixture
def no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def test_switching_to_gemini_needs_only_the_environment(
    no_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBED_PROVIDER", "gemini")
    assert settings().collection == "chunks_fixed500"
    assert settings().chunk_strategy == "fixed500"


def test_another_local_model_gets_its_own_collection(no_env: None) -> None:
    s = settings(local_embed_model="snowflake/snowflake-arctic-embed-m")
    assert s.collection == "chunks_fixed500t_snowflake-arctic-embed-m"


@pytest.mark.parametrize("provider", ["local", "gemini"])
def test_an_explicit_collection_is_kept(
    no_env: None, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("COLLECTION", "mine")
    assert settings(embed_provider=provider).collection == "mine"


@pytest.mark.parametrize(
    ("provider", "other"),
    [("local", "chunks_fixed500"), ("gemini", "chunks_fixed500t_bge-base-en-v1.5")],
)
def test_the_other_providers_default_collection_is_refused(
    no_env: None, provider: str, other: str
) -> None:
    with pytest.raises(ValueError, match="belongs to the other embedding provider"):
        settings(embed_provider=provider, collection=other)


def test_with_collection_overrides_and_checks(no_env: None) -> None:
    s = settings()
    assert s.with_collection("mine").collection == "mine"
    assert s.collection == "chunks_fixed500t_bge-base-en-v1.5"
    with pytest.raises(ValueError, match="belongs to the other embedding provider"):
        s.with_collection("chunks_fixed500")


def test_model_dir_follows_the_data_dir_unless_set(no_env: None, tmp_path: Path) -> None:
    assert settings(data_dir=tmp_path).model_dir == tmp_path / "models"
    assert settings(local_model_dir=tmp_path / "m").model_dir == tmp_path / "m"


def test_a_refused_collection_does_not_show_the_keys(no_env: None) -> None:
    with pytest.raises(ValueError) as caught:
        settings(collection="chunks_fixed500", gemini_api_key="placeholder-key-value")
    assert "placeholder-key-value" not in str(caught.value)


def test_the_local_provider_has_a_token_limited_chunk_strategy(no_env: None) -> None:
    s = settings()
    assert s.chunk_strategy == "fixed500t" and s.local_embed_max_tokens == 512
