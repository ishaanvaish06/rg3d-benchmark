import json
import numpy as np
from src.llm.client import LLMResponse, UnifiedLLMClient
from src.methods.dsp_graphrag import DSPGraphRAG


class _ScriptedLLMClient(UnifiedLLMClient):
    def __init__(self):
        super().__init__(backend="mock")

    def generate(self, prompt: str, method: str, phase: str, doc_version: str = "t0") -> LLMResponse:
        if phase in {"index", "update"}:
            if "Cluster Alpha" in prompt:
                triples = [{"head": "Project Orion", "relation": "allocated_cluster", "tail": "Cluster Alpha"}]
            elif "Dr. Rao" in prompt:
                triples = [{"head": "Project Orion", "relation": "led_by", "tail": "Dr. Rao"}]
            elif "30 days" in prompt:
                triples = [{"head": "telemetry logs", "relation": "retention_limit", "tail": "30 days"}]
            elif "90 days" in prompt:
                triples = [{"head": "telemetry logs", "relation": "retention_limit", "tail": "90 days"}]
            else:
                triples = []
            text = json.dumps(triples)
            resp = LLMResponse(text=text, input_tokens=len(prompt.split()), output_tokens=len(text.split()), latency_ms=1.0)
            bucket = self._totals[(method, phase, doc_version)]
            bucket["input_tokens"] += resp.input_tokens
            bucket["output_tokens"] += resp.output_tokens
            bucket["latency_ms"] += resp.latency_ms
            bucket["calls"] += 1
            return resp
        return super().generate(prompt, method=method, phase=phase, doc_version=doc_version)


class _AliasTestEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "orion" in t.lower():
                vecs.append([1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 1.0, 0.0])
        return np.asarray(vecs, dtype=np.float32)


def test_delete_d4_zero_llm_calls_and_keeps_shared_entity():
    client = _ScriptedLLMClient()
    rag = DSPGraphRAG(llm_client=client, use_mock_embedder=True)
    docs = [
        {"doc_id": "d1", "text": "Project Orion is led by Dr. Rao."},
        {"doc_id": "d4", "text": "Project Orion was allocated Cluster Alpha."},
    ]
    rag.index(docs, "t0")
    assert "Project Orion" in rag.graph
    assert "Cluster Alpha" in rag.graph

    calls_before = client.get_totals("dsp_graphrag")["calls"]
    rag.apply_event({"op": "DELETE", "doc_id": "d4"}, "t1")
    calls_after = client.get_totals("dsp_graphrag")["calls"]

    assert calls_after == calls_before
    assert "Project Orion" in rag.graph
    assert "Cluster Alpha" not in rag.graph


def test_modify_d2_delta_diff_and_conflict_invalidation():
    client = _ScriptedLLMClient()
    rag = DSPGraphRAG(llm_client=client, chunk_size=12, chunk_overlap=0, use_mock_embedder=True)
    unchanged_prefix = "Compliance policy section one applies to all teams."
    docs = [
        {"doc_id": "d2", "text": f"{unchanged_prefix} Telemetry logs retention limit is 30 days."}
    ]
    rag.index(docs, "t0")

    calls_before = client.get_totals("dsp_graphrag", phase="update")["calls"]
    rag.apply_event(
        {
            "op": "MODIFY",
            "doc_id": "d2",
            "text": f"{unchanged_prefix} Telemetry logs retention limit is 90 days.",
        },
        "t1",
    )
    calls_after = client.get_totals("dsp_graphrag", phase="update")["calls"]

    assert calls_after - calls_before == 1
    assert not rag.graph.has_edge("telemetry logs", "30 days", key="retention_limit")
    assert rag.graph["telemetry logs"]["90 days"]["retention_limit"]["tombstoned"] is False


def test_alias_guard_enabled_vs_disabled():
    client = _ScriptedLLMClient()
    embedder = _AliasTestEmbedder()

    rag_guarded = DSPGraphRAG(llm_client=client, embedder=embedder, use_alias_guard=True, alias_similarity_threshold=0.88)
    rag_guarded._add_triple("Project Orion", "led_by", "Dr. Rao", "d1", "h1", "t0")
    rag_guarded._add_triple("Orion Initiative", "funded_by", "Meridian", "d1", "h2", "t2")
    assert "Project Orion" in rag_guarded.graph
    assert "Orion Initiative" not in rag_guarded.graph

    rag_unguarded = DSPGraphRAG(llm_client=client, embedder=embedder, use_alias_guard=False)
    rag_unguarded._add_triple("Project Orion", "led_by", "Dr. Rao", "d1", "h1", "t0")
    rag_unguarded._add_triple("Orion Initiative", "funded_by", "Meridian", "d1", "h2", "t2")
    assert "Project Orion" in rag_unguarded.graph
    assert "Orion Initiative" in rag_unguarded.graph
