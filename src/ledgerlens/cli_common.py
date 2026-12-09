"""Helpers shared by the command modules: settings, cache and error messages.

Kept apart from `ledgerlens.cli` so that `ledgerlens.evaluation.cli`, which `ledgerlens.cli`
imports, can use them without an import cycle.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import NoReturn

import typer
from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ledgerlens.cache import DiskCache
from ledgerlens.config import Settings, get_settings
from ledgerlens.models import FilingRecord
from ledgerlens.ratelimit import DailyQuotaExceeded, MonthlyQuotaExceeded
from ledgerlens.sec.download import read_manifest
from ledgerlens.store import CollectionMismatch


@contextmanager
def qdrant_errors(s: Settings) -> Iterator[None]:
    """Turn a failure to talk to Qdrant, or a wrong collection, into a message and exit code 1."""
    where = f"{s.qdrant_url} (collection {s.collection!r})"
    try:
        yield
    except CollectionMismatch as e:
        fail(
            f"{e} EMBED_DIM is {s.embed_dim}. Check EMBED_DIM and --collection, "
            "or choose a new collection name.",
            1,
        )
    except ResponseHandlingException as e:
        fail(f"Cannot reach Qdrant at {where}: {e.source}. Is it running?", 1)
    except UnexpectedResponse as e:
        if e.status_code == 404:
            fail(
                f"Collection {s.collection!r} does not exist at Qdrant {s.qdrant_url}. "
                "Check --collection, or run `ledgerlens ingest` for it first.",
                1,
            )
        fail(f"Qdrant at {where} answered {e.status_code} {e.reason_phrase}.", 1)


def settings(collection: str | None = None) -> Settings:
    """The settings, with `collection` in place of the configured one if given."""
    try:
        s = get_settings()
        return s if collection is None else s.with_collection(collection)
    except ValidationError as e:
        problems = [
            ": ".join([*(str(part).upper() for part in err["loc"]), err["msg"]])
            for err in e.errors()
        ]
        fail("Bad settings. " + "; ".join(problems), 2)
    except ValueError as e:
        fail(str(e), 2)


def cache(s: Settings) -> DiskCache:
    return DiskCache(s.data_dir / "cache.db")


def require_embed_key(s: Settings) -> None:
    if s.embed_provider == "gemini" and not s.gemini_api_key:
        fail("GEMINI_API_KEY is not set. Add it to .env.", 2)


def require_manifest(s: Settings) -> list[FilingRecord]:
    """The downloaded filings; stops with a hint if there are none."""
    records = read_manifest(s.data_dir)
    if not records:
        fail(f"No filings in {s.data_dir}. Run `ledgerlens download` first.", 1)
    return records


def fail(message: str, code: int) -> NoReturn:
    typer.echo(message, err=True)
    raise typer.Exit(code)


def quota_message(s: Settings, e: DailyQuotaExceeded) -> str:
    """What to tell the owner when a limit is used up, named by the limiter that hit it."""
    if e.name.startswith("gemini_llm:"):
        return (
            f"The daily limit for {s.agent_model} is used up (AGENT_PER_DAY={s.agent_per_day} "
            "here, or Google's own cap). It resets at midnight Pacific time. Finished calls are "
            "cached, so asking again costs nothing for them."
        )
    if e.name == "gemini":  # the Gemini embedding limiter, used to embed the question
        return (
            f"The daily limit for Gemini embeddings is used up (EMBED_PER_DAY={s.embed_per_day} "
            "here, or Google's own cap). It resets at midnight Pacific time."
        )
    period = "monthly" if isinstance(e, MonthlyQuotaExceeded) else "daily"
    return f"The {period} limit for {e.name} is used up."
