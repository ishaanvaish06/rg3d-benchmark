import json
from pathlib import Path
from src.llm.client import UnifiedLLMClient
from src.methods.long_context import LongContextRAG
from src.methods.vector_rag import VectorRAG


def _load_snapshot(name: str) -> list[dict]:
    path = Path("data/processed/toy_corpus") / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_baselines_delete_d4_and_modify_d2():
    t0 = _load_snapshot("t0")
    t1 = _load_snapshot("t1")
    t1_by_id = {d["doc_id"]: d for d in t1}

    client = UnifiedLLMClient(backend="mock")
    long_ctx = LongContextRAG(llm_client=client)
    vec_rag = VectorRAG(llm_client=client, use_mock_embedder=True, top_k=5)

    long_ctx.index(t0, "t0")
    vec_rag.index(t0, "t0")

    events = [
        {"op": "ADD", "doc_id": "d6", "text": t1_by_id["d6"]["text"]},
        {"op": "MODIFY", "doc_id": "d2", "text": t1_by_id["d2"]["text"]},
        {"op": "DELETE", "doc_id": "d4"},
    ]
    for ev in events:
        long_ctx.apply_event(ev, "t1")
        vec_rag.apply_event(ev, "t1")

    vec_res = vec_rag.answer("Which GPU cluster is allocated to Project Orion?", "t1")
    assert all(not src.startswith("d4@") for src in vec_res["retrieved_sources"])
    assert "d4" not in vec_rag.doc_chunks

    long_res = long_ctx.answer("What is the standard data retention limit?", "t1")
    assert "d4" not in long_res["retrieved_sources"]
    assert "90 days" in long_ctx.docs["d2"]
