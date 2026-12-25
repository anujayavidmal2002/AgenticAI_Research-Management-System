def chunk_text(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into word-based chunks of `size` words with `overlap` words shared between neighbours.

    Overlap keeps a sentence that straddles a boundary retrievable from either chunk.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []

    step = size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks
