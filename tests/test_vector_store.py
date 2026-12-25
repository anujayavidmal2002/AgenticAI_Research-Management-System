from qdrant_client import QdrantClient

from app.rag.ingest import ingest_text
from app.rag.vector_store import VectorStore
from tests.fakes import FakeEmbedder


def test_ingest_then_search_returns_the_matching_source():
    embedder = FakeEmbedder()
    store = VectorStore(QdrantClient(":memory:"), "test", FakeEmbedder.dim)
    ingest_text("moon.txt", "Apollo landed on the Moon in 1969 with lunar modules", embedder, store, 50, 5)
    ingest_text("plants.txt", "Chlorophyll absorbs blue and red light in leaves", embedder, store, 50, 5)

    query = embedder.embed(["when did apollo land on the moon"])[0]
    top = store.search(query, k=1)[0]
    assert top.source == "moon.txt"


def test_reingesting_same_source_does_not_duplicate_points():
    embedder = FakeEmbedder()
    client = QdrantClient(":memory:")
    store = VectorStore(client, "test", FakeEmbedder.dim)
    ingest_text("doc.txt", "one two three four five six", embedder, store, 3, 0)
    ingest_text("doc.txt", "one two three four five six", embedder, store, 3, 0)
    assert client.count("test").count == 2
