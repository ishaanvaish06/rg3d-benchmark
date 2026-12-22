from src.llm.client import UnifiedLLMClient
from src.methods.base import BaseRAGMethod


class LongContextRAG(BaseRAGMethod):
    def __init__(self, llm_client: UnifiedLLMClient):
        self.llm_client = llm_client
        self.docs: dict[str, str] = {}

    def index(self, docs: list[dict], version: str) -> None:
        self.docs = {d["doc_id"]: d["text"] for d in docs}

    def apply_event(self, event: dict, version: str) -> None:
        op = event["op"]
        doc_id = event["doc_id"]
        if op in {"ADD", "MODIFY"}:
            self.docs[doc_id] = event["text"]
        elif op == "DELETE":
            self.docs.pop(doc_id, None)
        else:
            raise ValueError(f"Unsupported event op: {op}")

    def answer(self, question: str, version: str) -> dict:
        sorted_ids = sorted(self.docs.keys())
        context = "\n\n".join(f"[{doc_id}]\n{self.docs[doc_id]}" for doc_id in sorted_ids)
        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer concisely:"
        resp = self.llm_client.generate(
            prompt=prompt,
            method="long_context",
            phase="query",
            doc_version=version,
        )
        return {
            "answer": resp.text,
            "retrieved_sources": sorted_ids,
            "query_tokens": resp.input_tokens + resp.output_tokens,
            "latency_ms": resp.latency_ms,
        }
