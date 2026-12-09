import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ledgerlens.config import Settings, get_settings, load_companies, load_metric_map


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


_POSITIVE = [
    "local_embed_batch",
    "local_embed_threads",
    "local_embed_max_tokens",
    "embed_dim",
    "embed_batch",
    "embed_per_minute",
    "embed_per_day",
    "embed_tokens_per_minute",
    "cohere_per_minute",
    "cohere_per_month",
    "sec_per_second",
    "agent_per_minute",
    "agent_per_day",
    "agent_max_output_tokens",
    "agent_max_steps",
    "agent_search_k",
    "agent_search_candidates",
    "sql_row_limit",
    "sql_timeout_s",
]
# Settings where 0 is allowed.
_NON_NEGATIVE = ["agent_max_rewrites"]


def test_every_numeric_setting_is_checked_to_be_positive() -> None:
    numeric = []
    for name, schema in Settings.model_json_schema()["properties"].items():
        options = [o for o in schema.get("anyOf", [schema]) if o.get("type") != "null"]
        if any(o.get("type") in ("integer", "number") for o in options):
            bound = "minimum" if name in _NON_NEGATIVE else "exclusiveMinimum"
            assert all(o.get(bound) == 0 for o in options), name
            numeric.append(name)
    assert sorted(numeric) == sorted(_POSITIVE + _NON_NEGATIVE)


@pytest.mark.parametrize("name", _POSITIVE)
@pytest.mark.parametrize("value", ["0", "-1"])
def test_a_count_or_size_must_be_positive(
    no_env: None, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name.upper(), value)
    with pytest.raises(ValidationError) as caught:
        settings()
    assert [err["loc"] for err in caught.value.errors()] == [(name,)]


@pytest.mark.parametrize("name", _POSITIVE)
def test_one_is_an_accepted_count_or_size(
    no_env: None, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name.upper(), "1")
    assert getattr(settings(), name) == 1


def test_agent_settings_defaults(no_env: None) -> None:
    s = settings()
    assert s.agent_model == "gemini-3.5-flash-lite"
    assert (s.agent_per_minute, s.agent_per_day) == (10, 250)
    assert s.agent_max_output_tokens == 2048
    assert (s.agent_max_steps, s.agent_max_rewrites) == (8, 2)
    assert (s.agent_search_k, s.agent_search_candidates) == (6, 30)
    assert s.sql_row_limit == 50
    assert s.sql_timeout_s == 5.0


def test_zero_rewrites_is_accepted(no_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_MAX_REWRITES", "0")
    assert settings().agent_max_rewrites == 0


def test_zero_agent_calls_per_day_is_refused(no_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_PER_DAY", "0")
    with pytest.raises(ValidationError):
        settings()


_ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"
_ENV_LINE = re.compile(r"^(?:# )?([A-Z][A-Z0-9_]*=.*)$", re.MULTILINE)


def test_env_example_lists_every_setting() -> None:
    text = _ENV_EXAMPLE.read_text(encoding="utf-8")
    listed = [line.partition("=")[0] for line in _ENV_LINE.findall(text)]
    assert sorted(listed) == sorted(name.upper() for name in Settings.model_fields)


def test_a_copy_of_env_example_loads_the_defaults(no_env: None) -> None:
    assert Settings(_env_file=_ENV_EXAMPLE) == settings()


def test_the_values_shown_in_env_example_are_the_defaults(no_env: None, tmp_path: Path) -> None:
    text = _ENV_EXAMPLE.read_text(encoding="utf-8")
    uncommented = tmp_path / "all.env"
    uncommented.write_text("\n".join(_ENV_LINE.findall(text)), encoding="utf-8")
    assert Settings(_env_file=uncommented) == settings()


def _metrics_yaml(tmp_path: Path, notes: str) -> Path:
    path = tmp_path / "metrics.yaml"
    path.write_text(
        "metrics:\n"
        "  - name: x\n    description: d\n    kind: duration\n    unit: USD\n"
        f"    tags: [Revenues]\n    notes:\n      JNJ:\n{notes}",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("key", ["2020", '"2020"'])
def test_metric_note_years_load_as_int(tmp_path: Path, key: str) -> None:
    (metric,) = load_metric_map(_metrics_yaml(tmp_path, f"        {key}: A note.\n"))
    assert metric.notes == {"JNJ": {2020: "A note."}}
    assert all(type(year) is int for year in metric.notes["JNJ"])


def test_metric_note_year_must_be_a_year(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="twenty"):
        load_metric_map(_metrics_yaml(tmp_path, "        twenty: A note.\n"))


def test_a_metric_without_notes_has_none() -> None:
    assert next(m for m in load_metric_map() if m.name == "net_income").notes == {}
