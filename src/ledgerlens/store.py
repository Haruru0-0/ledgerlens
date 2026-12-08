"""Chunk storage and hybrid (dense + BM25) search in Qdrant."""

from dataclasses import asdict
from typing import Any

from qdrant_client import QdrantClient, models

from ledgerlens.embed import SparseVec
from ledgerlens.models import Chunk, Filters, SearchHit

_DENSE = "dense"
_SPARSE = "bm25"
_UPSERT_BATCH = 256
# Each side of a hybrid search fetches more than `limit`, so that fusion has
# candidates which rank well on one side only.
_PREFETCH_FACTOR = 3
_PREFETCH_MIN = 50
_PAYLOAD_INDEXES = {
    "ticker": models.PayloadSchemaType.KEYWORD,
    "item": models.PayloadSchemaType.KEYWORD,
    "accession": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
}


# Qdrant's own RRF constant, so fused scores match what its server-side fusion gave.
_RRF_K = 2


def _fuse(sides: list[list[models.ScoredPoint]], limit: int) -> list[SearchHit]:
    """Reciprocal rank fusion of ranked lists; equal fused scores go by point id.

    Fused in Python rather than by Qdrant, whose fusion orders ties differently from
    run to run, which made hybrid results (and reranker cache keys) unrepeatable.
    """
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for side in sides:
        for rank, point in enumerate(side):
            key = str(point.id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank + _RRF_K)
            payloads[key] = dict(point.payload or {})
    best = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
    return [SearchHit(chunk=Chunk(**payloads[key]), score=scores[key]) for key in best]


class CollectionMismatch(ValueError):
    """A collection's vectors are not the ones this store reads and writes."""


class QdrantStore:
    """One Qdrant collection of chunks, each with a dense and a BM25 vector."""

    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim
        # Set by a passing `check_schema`, so that `search` checks only once.
        self._schema_ok = False

    def check_schema(self) -> None:
        """Raise `CollectionMismatch` unless the collection has the expected vectors.

        Those are a dense vector named "dense" of size `dim` with cosine distance,
        and a sparse vector named "bm25". A missing collection raises Qdrant's own
        not-found error.
        """
        params = self.client.get_collection(self.collection).config.params
        name = repr(self.collection)
        vectors = params.vectors
        dense = vectors.get(_DENSE) if isinstance(vectors, dict) else None
        if dense is None:
            raise CollectionMismatch(
                f"Collection {name} has no dense vector named {_DENSE!r}; "
                "it was not made by ledgerlens."
            )
        if dense.size != self.dim:
            raise CollectionMismatch(
                f"Collection {name} has dense vectors of size {dense.size}, "
                f"but this run uses size {self.dim}."
            )
        if dense.distance != models.Distance.COSINE:
            raise CollectionMismatch(
                f"Collection {name} uses {dense.distance.value} distance, not Cosine."
            )
        if _SPARSE not in (params.sparse_vectors or {}):
            raise CollectionMismatch(
                f"Collection {name} has no sparse vector named {_SPARSE!r}; "
                "it was not made by ledgerlens."
            )
        self._schema_ok = True

    def ensure_collection(self) -> None:
        """Create the collection and its payload indexes if they are missing.

        An existing collection is checked first, and left alone if its vectors
        do not match (`CollectionMismatch`).
        """
        if self.client.collection_exists(self.collection):
            self.check_schema()
        else:
            self.client.create_collection(
                self.collection,
                vectors_config={
                    _DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    _SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
        # Outside the `if`, so an earlier run that stopped halfway is completed.
        for field, schema in _PAYLOAD_INDEXES.items():
            self.client.create_payload_index(self.collection, field, field_schema=schema, wait=True)

    def upsert(
        self, chunks: list[Chunk], dense: list[list[float]], sparse: list[SparseVec]
    ) -> None:
        """Write chunks and their vectors, replacing points that have the same id."""
        if not len(chunks) == len(dense) == len(sparse):
            raise ValueError(
                "chunks, dense and sparse must have the same length, got "
                f"{len(chunks)}, {len(dense)} and {len(sparse)}"
            )
        points = [
            models.PointStruct(
                id=chunk.id,
                vector={_DENSE: vector, _SPARSE: _sparse_vector(sparse_vec)},
                payload=asdict(chunk),
            )
            for chunk, vector, sparse_vec in zip(chunks, dense, sparse, strict=True)
        ]
        for start in range(0, len(points), _UPSERT_BATCH):
            self.client.upsert(self.collection, points[start : start + _UPSERT_BATCH], wait=True)

    def search(
        self,
        dense_q: list[float],
        sparse_q: SparseVec | None,
        filters: Filters | None,
        limit: int,
    ) -> list[SearchHit]:
        """Return the best `limit` chunks that pass the filters.

        With `sparse_q`, the dense and BM25 rankings are merged by reciprocal rank
        fusion and the score is the fused one; without it, the score is the cosine
        similarity. The collection's vectors are checked on the first search.
        """
        if not self._schema_ok:
            self.check_schema()
        query_filter = _to_filter(filters)
        if sparse_q is None:
            response = self.client.query_points(
                self.collection,
                query=dense_q,
                using=_DENSE,
                query_filter=query_filter,
                limit=limit,
            )
        else:
            candidates = max(limit * _PREFETCH_FACTOR, _PREFETCH_MIN)
            dense_side = self._ranked(dense_q, _DENSE, query_filter, candidates)
            sparse_side = self._ranked(_sparse_vector(sparse_q), _SPARSE, query_filter, candidates)
            return _fuse([dense_side, sparse_side], limit)
        return [
            SearchHit(chunk=Chunk(**(point.payload or {})), score=point.score)
            for point in response.points
        ]

    def _ranked(
        self,
        query: list[float] | models.SparseVector,
        using: str,
        query_filter: models.Filter | None,
        limit: int,
    ) -> list[models.ScoredPoint]:
        """One side of a hybrid search, best first, ties broken by point id.

        Qdrant returns equal scores in no fixed order (BM25 ties are common), so it
        fetches twice as many and sorts; ties at the cut are then far below `limit`.
        """
        response = self.client.query_points(
            self.collection,
            query=query,
            using=using,
            query_filter=query_filter,
            limit=limit * 2,
        )
        return sorted(response.points, key=lambda p: (-p.score, str(p.id)))[:limit]

    def count(self, accession: str | None = None) -> int:
        """Number of stored chunks, in all or from one filing."""
        count_filter = None if accession is None else _accession_filter(accession)
        return self.client.count(self.collection, count_filter=count_filter, exact=True).count

    def delete_accession(self, accession: str) -> None:
        """Remove all chunks of one filing."""
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=_accession_filter(accession)),
            wait=True,
        )


def _sparse_vector(vec: SparseVec) -> models.SparseVector:
    indices, values = vec
    return models.SparseVector(indices=indices, values=values)


def _accession_filter(accession: str) -> models.Filter:
    match = models.MatchValue(value=accession)
    return models.Filter(must=[models.FieldCondition(key="accession", match=match)])


def _to_filter(filters: Filters | None) -> models.Filter | None:
    """Every given list must match; an empty list, like None, sets no condition."""
    if filters is None:
        return None
    wanted: list[tuple[str, list[str] | list[int] | None]] = [
        ("ticker", filters.tickers),
        ("fiscal_year", filters.years),
        ("item", filters.items),
    ]
    conditions: list[models.Condition] = [
        models.FieldCondition(key=key, match=models.MatchAny(any=values))
        for key, values in wanted
        if values
    ]
    return models.Filter(must=conditions) if conditions else None
