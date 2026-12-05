from pathlib import Path

from ledgerlens.cache import DiskCache


def test_cache_roundtrip_and_key_order(tmp_path: Path) -> None:
    c = DiskCache(tmp_path / "c.db")
    c.set("emb", {"model": "m", "text": "hi"}, [0.1, 0.2])
    assert c.get("emb", {"text": "hi", "model": "m"}) == [0.1, 0.2]
    assert c.get("emb", {"text": "other", "model": "m"}) is None
    reopened = DiskCache(tmp_path / "c.db")
    assert reopened.get("emb", {"model": "m", "text": "hi"}) == [0.1, 0.2]  # persists


def test_cache_separates_namespaces_and_overwrites(tmp_path: Path) -> None:
    c = DiskCache(tmp_path / "c.db")
    c.set("a", {"k": 1}, "first")
    c.set("a", {"k": 1}, "second")
    assert c.get("a", {"k": 1}) == "second"
    assert c.get("b", {"k": 1}) is None


def test_cache_creates_parent_dir_and_releases_file(tmp_path: Path) -> None:
    path = tmp_path / "data" / "cache" / "c.db"
    c = DiskCache(path)
    c.set("a", {"k": 1}, {"x": [1, 2]})
    assert c.get("a", {"k": 1}) == {"x": [1, 2]}
    path.unlink()  # fails on Windows if a connection is still open
