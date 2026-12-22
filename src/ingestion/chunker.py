import hashlib


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _hash_text(text: str) -> str:
    normalized = _normalize_whitespace(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def chunk_document(
    doc_id: str,
    version: str,
    text: str,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
) -> list[dict]:
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - chunk_overlap)
    chunks = []
    idx = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunk_text = " ".join(window)
        chunks.append(
            {
                "chunk_id": f"{doc_id}_{version}_{idx}",
                "doc_id": doc_id,
                "version": version,
                "text": chunk_text,
                "chunk_hash": _hash_text(chunk_text),
            }
        )
        idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks


def diff_chunks(old_chunks: list[dict], new_chunks: list[dict]) -> dict:
    old_by_hash = {c["chunk_hash"]: c for c in old_chunks}
    new_by_hash = {c["chunk_hash"]: c for c in new_chunks}

    old_hashes = set(old_by_hash.keys())
    new_hashes = set(new_by_hash.keys())

    added = [c for c in new_chunks if c["chunk_hash"] not in old_hashes]
    removed = [c for c in old_chunks if c["chunk_hash"] not in new_hashes]
    unchanged = [c for c in new_chunks if c["chunk_hash"] in old_hashes]

    return {
        "added": added,
        "removed": removed,
        "unchanged": unchanged,
    }
