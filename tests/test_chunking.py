import pytest

from app.rag.chunking import chunk_text


def test_chunks_overlap_by_requested_words():
    text = " ".join(f"w{i}" for i in range(10))
    chunks = chunk_text(text, size=4, overlap=1)
    assert chunks[0] == "w0 w1 w2 w3"
    assert chunks[1] == "w3 w4 w5 w6"
    assert chunks[-1].endswith("w9")


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ") == []


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=3, overlap=3)
