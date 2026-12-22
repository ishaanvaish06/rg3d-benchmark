from src.ingestion.chunker import chunk_document, diff_chunks


def test_chunk_document_basic_and_hash_stability():
    text1 = "alpha beta   gamma\ndelta"
    text2 = "alpha beta gamma delta"
    c1 = chunk_document("d1", "t0", text1, chunk_size=10, chunk_overlap=2)
    c2 = chunk_document("d1", "t0", text2, chunk_size=10, chunk_overlap=2)

    assert len(c1) == 1
    assert c1[0]["chunk_id"] == "d1_t0_0"
    assert c1[0]["doc_id"] == "d1"
    assert c1[0]["version"] == "t0"
    assert c1[0]["chunk_hash"] == c2[0]["chunk_hash"]


def test_chunk_document_overlap_and_empty():
    assert chunk_document("d1", "t0", "   ") == []
    words = [f"w{i}" for i in range(10)]
    chunks = chunk_document("d1", "t0", " ".join(words), chunk_size=4, chunk_overlap=2)
    assert len(chunks) == 4
    assert chunks[0]["text"] == "w0 w1 w2 w3"
    assert chunks[1]["text"] == "w2 w3 w4 w5"


def test_diff_chunks():
    old = chunk_document("d1", "t0", "one two three four", chunk_size=2, chunk_overlap=0)
    new = chunk_document("d1", "t1", "one two five six", chunk_size=2, chunk_overlap=0)
    diff = diff_chunks(old, new)

    assert len(diff["unchanged"]) == 1
    assert diff["unchanged"][0]["text"] == "one two"
    assert len(diff["removed"]) == 1
    assert diff["removed"][0]["text"] == "three four"
    assert len(diff["added"]) == 1
    assert diff["added"][0]["text"] == "five six"
