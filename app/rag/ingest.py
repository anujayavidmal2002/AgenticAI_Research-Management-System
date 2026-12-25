from app.rag.chunking import chunk_text


def ingest_text(source: str, text: str, embedder, store, chunk_size: int, overlap: int) -> int:
    """Chunk a document, embed the chunks, and store them. Returns the number of chunks written."""
    chunks = chunk_text(text, chunk_size, overlap)
    if not chunks:
        return 0
    vectors = embedder.embed(chunks)
    return store.add(source, chunks, vectors)
