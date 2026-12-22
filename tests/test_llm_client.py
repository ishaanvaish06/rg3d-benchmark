import json
import pytest
from src.llm.client import LLMResponse, UnifiedLLMClient


def test_mock_backend_responses():
    client = UnifiedLLMClient(backend="mock")

    index_resp = client.generate("Extract entities from text", method="graphrag", phase="index", doc_version="t0")
    assert isinstance(index_resp, LLMResponse)
    parsed = json.loads(index_resp.text)
    assert "entities" in parsed
    assert "relations" in parsed
    assert index_resp.input_tokens > 0
    assert index_resp.output_tokens > 0

    query_resp = client.generate("What is EntityA?", method="graphrag", phase="query", doc_version="t0")
    assert isinstance(query_resp, LLMResponse)
    assert len(query_resp.text) > 0


def test_invalid_phase_raises():
    client = UnifiedLLMClient(backend="mock")
    with pytest.raises(ValueError):
        client.generate("hello", method="naive", phase="invalid")


def test_token_accumulation_and_reset():
    client = UnifiedLLMClient(backend="mock")
    r1 = client.generate("one two three", method="naive", phase="index", doc_version="t0")
    r2 = client.generate("four five", method="naive", phase="index", doc_version="t1")
    r3 = client.generate("query prompt here", method="naive", phase="query", doc_version="t1")

    index_totals = client.get_totals("naive", phase="index")
    assert index_totals["calls"] == 2
    assert index_totals["input_tokens"] == r1.input_tokens + r2.input_tokens
    assert index_totals["output_tokens"] == r1.output_tokens + r2.output_tokens

    all_totals = client.get_totals("naive")
    assert all_totals["calls"] == 3
    assert all_totals["input_tokens"] == r1.input_tokens + r2.input_tokens + r3.input_tokens

    client.reset_totals()
    assert client.get_totals("naive")["calls"] == 0
