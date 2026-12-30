"""Dense vector index on Qdrant's embedded (on-disk, no server) mode."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from pathlib import Path

# qdrant_client is imported when an index is first opened, not here. It is slow to load
# (it pulls in numpy, grpc and, if present, fastembed and onnxruntime), and `codeqa serve`
# has to answer its client's handshake within that client's startup timeout.

COLLECTION = "chunks"


def _point_id(chunk_id: str) -> str:
    return str(uuid.UUID(hex=chunk_id))


class VectorIndex:
    def __init__(self, path: Path | str, dim: int) -> None:
        from qdrant_client import QdrantClient, models

        self._models = models
        self._client = QdrantClient(path=str(path))
        if not self._client.collection_exists(COLLECTION):
            self._client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def close(self) -> None:
        self._client.close()

    def upsert(self, items: Sequence[tuple[str, str, Sequence[float]]]) -> None:
        """``items`` are ``(chunk_id, path, vector)``."""
        for offset in range(0, len(items), 256):
            self._client.upsert(
                COLLECTION,
                points=[
                    self._models.PointStruct(
                        id=_point_id(chunk_id),
                        vector=list(vector),
                        payload={"chunk_id": chunk_id, "path": path},
                    )
                    for chunk_id, path, vector in items[offset : offset + 256]
                ],
            )

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            self._client.delete(COLLECTION, points_selector=[_point_id(c) for c in chunk_ids])

    def search(self, vector: Sequence[float], limit: int = 10) -> list[tuple[str, float]]:
        result = self._client.query_points(
            COLLECTION, query=list(vector), limit=limit, with_payload=True
        )
        return [(point.payload["chunk_id"], point.score) for point in result.points]

    def count(self) -> int:
        return self._client.count(COLLECTION).count
