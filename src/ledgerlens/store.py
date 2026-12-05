"""Chunk storage and hybrid (dense + BM25) search in Qdrant."""

from dataclasses import asdict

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


class QdrantStore:
    """One Qdrant collection of chunks, each with a dense and a BM25 vector."""

    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    def ensure_collection(self) -> None:
        """Create the collection and its payload indexes if they are missing."""
        if not self.client.collection_exists(self.collection):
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
        similarity.
        """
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
            response = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(
                        query=dense_q, using=_DENSE, filter=query_filter, limit=candidates
                    ),
                    models.Prefetch(
                        query=_sparse_vector(sparse_q),
                        using=_SPARSE,
                        filter=query_filter,
                        limit=candidates,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
            )
        return [
            SearchHit(chunk=Chunk(**(point.payload or {})), score=point.score)
            for point in response.points
        ]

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
