import numpy as np

from my_rag_app.basic_rag import cosine_similarity, split_text


def test_split_text_overlaps_and_covers_text():
    text = "".join(str(i % 10) for i in range(1000))
    chunks = split_text(text, chunk_size=800, overlap=150)
    assert chunks == [text[0:800], text[650:1000]]


def test_split_text_short_and_empty():
    assert split_text("hello") == ["hello"]
    assert split_text("") == []


def test_cosine_similarity():
    a = np.array([1.0, 0.0])
    assert cosine_similarity(a, a) == 1.0
    assert cosine_similarity(a, np.array([0.0, 1.0])) == 0.0
