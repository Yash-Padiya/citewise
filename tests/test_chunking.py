from app.chunking import chunk_spans


def test_empty_and_whitespace():
    assert chunk_spans("") == []
    assert chunk_spans("  One sentence.  ") == [(2, 15)]


def test_chunks_overlap_by_one_sentence_and_are_exact_slices():
    text = "One two six. Four five 66! Seven eight 9?\n\nTen elevens"
    assert [text[s:e] for s, e in chunk_spans(text, size=35)] == [
        "One two six. Four five 66!",
        "Four five 66! Seven eight 9?",
        "Seven eight 9?\n\nTen elevens",
    ]
