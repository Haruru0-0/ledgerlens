"""Chunk, embed and store the downloaded filings, resuming where an earlier run stopped."""

import logging
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException

from ledgerlens.chunking import chunk_section
from ledgerlens.embed import ModelUnavailable, SparseVec
from ledgerlens.models import Chunk, FilingRecord, Section
from ledgerlens.ratelimit import DailyQuotaExceeded
from ledgerlens.sec.sections import split_10k

logger = logging.getLogger(__name__)

_MAIN_ITEMS = ("1", "1A", "7")  # a split that lacks one of these has probably gone wrong


class ChunkStore(Protocol):
    def count(self, accession: str | None = None) -> int: ...
    def delete_accession(self, accession: str) -> None: ...
    def upsert(
        self, chunks: list[Chunk], dense: list[list[float]], sparse: list[SparseVec]
    ) -> None: ...


class DocumentEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class SparseDocumentEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[SparseVec]: ...


class IngestState:
    """SQLite record of the filings already ingested into each collection."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS done ("
                "accession TEXT NOT NULL, collection TEXT NOT NULL, n_chunks INTEGER NOT NULL, "
                "finished_at TEXT NOT NULL, PRIMARY KEY (accession, collection))"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection that commits on success and is always closed."""
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def is_done(self, accession: str, collection: str) -> bool:
        with self._connect() as db:
            row = db.execute(
                "SELECT 1 FROM done WHERE accession = ? AND collection = ?",
                (accession, collection),
            ).fetchone()
        return row is not None

    def recorded_chunks(self, accession: str, collection: str) -> int | None:
        """How many chunks the filing had when marked done, or None if it never was."""
        with self._connect() as db:
            row = db.execute(
                "SELECT n_chunks FROM done WHERE accession = ? AND collection = ?",
                (accession, collection),
            ).fetchone()
        return None if row is None else int(row[0])

    def mark_done(self, accession: str, collection: str, n_chunks: int) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO done (accession, collection, n_chunks, finished_at) "
                "VALUES (?, ?, ?, ?)",
                (accession, collection, n_chunks, datetime.now(UTC).isoformat()),
            )

    def forget(self, accession: str, collection: str) -> None:
        """Forget that the filing was ingested into `collection`, so it is done again."""
        with self._connect() as db:
            db.execute(
                "DELETE FROM done WHERE accession = ? AND collection = ?",
                (accession, collection),
            )


@dataclass
class IngestReport:
    ingested: int = 0  # filings
    skipped: int = 0  # filings ingested by an earlier run
    chunks: int = 0  # written by this run
    stopped_reason: str | None = None


def ingest_filings(
    records: list[FilingRecord],
    data_dir: Path,
    store: ChunkStore,
    dense: DocumentEmbedder,
    sparse: SparseDocumentEmbedder,
    state: IngestState,
    collection: str,
    chunker: Callable[[Section], list[Chunk]] = chunk_section,
    force: bool = False,
) -> IngestReport:
    """Write the chunks of each filing not yet ingested into `collection` to `store`.

    `store` must be the store of `collection`. A filing marked as done is skipped only if
    the store still has all its chunks. A filing that fails or yields no chunks is logged
    and left for the next run. Running out of quota ends the run; a store that
    cannot be reached raises `ResponseHandlingException`, and an embedding model that
    cannot be loaded raises `ModelUnavailable`.

    With `force`, every filing in `records` is ingested again: all of them are forgotten
    before the first one is processed, so a forced run that stops halfway is finished by
    a plain run.
    """
    if force:
        for record in records:
            state.forget(record.accession, collection)
    report = IngestReport()
    for record in records:
        name = f"{record.ticker} FY{record.fiscal_year} ({record.accession})"
        try:
            recorded = state.recorded_chunks(record.accession, collection)
            if recorded is not None:
                stored = store.count(record.accession)
                if stored == recorded:
                    report.skipped += 1
                    continue
                # The collection was dropped or reset, or this is another server.
                logger.warning(
                    "%s: marked as done but the store has %d of %d chunks; ingesting it again",
                    name,
                    stored,
                    recorded,
                )
            n_chunks = _ingest_one(record, name, data_dir, store, dense, sparse, chunker)
            if n_chunks:
                state.mark_done(record.accession, collection, n_chunks)
        except DailyQuotaExceeded as e:
            report.stopped_reason = (
                f"A quota for {e.name} was reached (see any warning above). "
                "Already-embedded chunks are cached; re-run later to continue."
            )
            break
        except Exception as e:
            if isinstance(e, ModelUnavailable) or _is_unreachable(e):
                raise  # every later filing would fail too, after spending quota on it
            logger.exception("failed to ingest %s", name)
            continue
        if n_chunks:
            report.ingested += 1
            report.chunks += n_chunks
            logger.info("ingested %s: %d chunks", name, n_chunks)
    return report


def _is_unreachable(e: Exception) -> bool:
    return isinstance(e, ResponseHandlingException) and isinstance(
        e.source, httpx.ConnectError | httpx.ConnectTimeout
    )


def _ingest_one(
    record: FilingRecord,
    name: str,
    data_dir: Path,
    store: ChunkStore,
    dense: DocumentEmbedder,
    sparse: SparseDocumentEmbedder,
    chunker: Callable[[Section], list[Chunk]],
) -> int:
    """Replace the stored chunks of one filing; return how many it has now.

    A filing without chunks leaves the store untouched.
    """
    html = (data_dir / record.html_path).read_text(encoding="utf-8")
    sections = split_10k(html, record)
    found = {section.item for section in sections}
    if missing := [item for item in _MAIN_ITEMS if item not in found]:
        logger.warning("%s: no section for Item %s", name, ", ".join(missing))
    chunks = [chunk for section in sections for chunk in chunker(section)]
    if not chunks:
        logger.error("%s: no chunks, so it is not marked as done", name)
        return 0
    texts = [chunk.text for chunk in chunks]
    dense_vectors = dense.embed_documents(texts)
    sparse_vectors = sparse.embed_documents(texts)
    # Embedding comes first: running out of quota leaves the stored chunks as they were.
    store.delete_accession(record.accession)
    store.upsert(chunks, dense_vectors, sparse_vectors)
    return len(chunks)
