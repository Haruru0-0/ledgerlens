"""SQLite-backed cache for results of external calls."""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any


class DiskCache:
    """Persistent cache of JSON-serialisable values, keyed by namespace and a dict."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS cache ("
                "namespace TEXT NOT NULL, key_hash TEXT NOT NULL, value_json TEXT NOT NULL, "
                "PRIMARY KEY (namespace, key_hash))"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection that commits on success and is always closed."""
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def get(self, namespace: str, key: dict[str, Any]) -> Any | None:
        """Return the cached value, or None if there is none."""
        with self._connect() as db:
            row = db.execute(
                "SELECT value_json FROM cache WHERE namespace = ? AND key_hash = ?",
                (namespace, _hash_key(key)),
            ).fetchone()
        return None if row is None else json.loads(row[0])

    def set(self, namespace: str, key: dict[str, Any], value: Any) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO cache (namespace, key_hash, value_json) VALUES (?, ?, ?)",
                (namespace, _hash_key(key), json.dumps(value)),
            )


def _hash_key(key: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()
