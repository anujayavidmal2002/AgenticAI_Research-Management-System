import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# Fixed namespace so the same (source, chunk index) always maps to the same point id.
# Re-ingesting a document therefore overwrites its chunks instead of duplicating them.
NAMESPACE = uuid.UUID("6f1c2a52-6a1e-4d52-9a57-2b8f4c1d7e10")


@dataclass
class Chunk:
    id: str
    source: str
    text: str
    score: float = 0.0


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client = client
        self.collection = collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    def add(self, source: str, texts: list[str], vectors: list[list[float]]) -> int:
        points = [
            PointStruct(
                id=str(uuid.uuid5(NAMESPACE, f"{source}#{i}")),
                vector=vector,
                payload={"source": source, "chunk_index": i, "text": text},
            )
            for i, (text, vector) in enumerate(zip(texts, vectors))
        ]
        if points:
            self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def search(self, vector: list[float], k: int) -> list[Chunk]:
        result = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=k,
            with_payload=True,
        )
        return [
            Chunk(
                id=str(point.id),
                source=point.payload["source"],
                text=point.payload["text"],
                score=point.score,
            )
            for point in result.points
        ]
