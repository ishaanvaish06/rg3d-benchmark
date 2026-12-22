import json
import networkx as nx
from src.ingestion.chunker import chunk_document
from src.llm.client import UnifiedLLMClient
from src.methods.base import BaseRAGMethod


class FullGraphRAG(BaseRAGMethod):
    def __init__(
        self,
        llm_client: UnifiedLLMClient,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
    ):
        self.llm_client = llm_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.docs: dict[str, str] = {}
        self.graph = nx.MultiDiGraph()
        self.communities: list[dict] = []

    def _parse_triples(self, raw_text: str) -> list[dict]:
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2:
                text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return []

        if isinstance(parsed, dict):
            parsed = parsed.get("triples", parsed.get("relations", []))
        if not isinstance(parsed, list):
            return []

        triples = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            head = str(item.get("head", item.get("source", ""))).strip()
            rel = str(item.get("relation", "")).strip()
            tail = str(item.get("tail", item.get("target", ""))).strip()
            if head and rel and tail:
                triples.append({"head": head, "relation": rel, "tail": tail})
        return triples

    def _extract_triples(self, chunk_text: str, phase: str, version: str) -> list[dict]:
        prompt = (
            "Extract knowledge triples as a strict JSON list of objects with keys "
            '"head", "relation", "tail". Return only JSON.\n\nText:\n'
            f"{chunk_text}"
        )
        resp = self.llm_client.generate(
            prompt=prompt,
            method="full_graphrag",
            phase=phase,
            doc_version=version,
        )
        return self._parse_triples(resp.text)

    def _build_from_active_docs(self, phase: str, version: str) -> None:
        self.graph.clear()
        self.communities.clear()

        for doc_id in sorted(self.docs.keys()):
            chunks = chunk_document(
                doc_id=doc_id,
                version=version,
                text=self.docs[doc_id],
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for chunk in chunks:
                for t in self._extract_triples(chunk["text"], phase=phase, version=version):
                    u, rel, v = t["head"], t["relation"], t["tail"]
                    if u not in self.graph:
                        self.graph.add_node(u, doc_ids={doc_id})
                    else:
                        self.graph.nodes[u]["doc_ids"].add(doc_id)
                    if v not in self.graph:
                        self.graph.add_node(v, doc_ids={doc_id})
                    else:
                        self.graph.nodes[v]["doc_ids"].add(doc_id)
                    self.graph.add_edge(u, v, key=rel, relation=rel, doc_id=doc_id)

        undirected = self.graph.to_undirected()
        for idx, comp in enumerate(nx.connected_components(undirected)):
            nodes = sorted(comp)
            sub_edges = []
            doc_ids = set()
            for u, v, data in self.graph.subgraph(nodes).edges(data=True):
                sub_edges.append(f"({u}) -[{data.get('relation', '')}]-> ({v})")
                if "doc_id" in data:
                    doc_ids.add(data["doc_id"])
            summary_prompt = (
                "Summarize the following knowledge graph community concisely:\n"
                + "\n".join(sub_edges)
            )
            resp = self.llm_client.generate(
                prompt=summary_prompt,
                method="full_graphrag",
                phase=phase,
                doc_version=version,
            )
            self.communities.append(
                {
                    "community_id": idx,
                    "nodes": nodes,
                    "doc_ids": sorted(doc_ids),
                    "summary": resp.text,
                }
            )

    def index(self, docs: list[dict], version: str) -> None:
        self.docs = {d["doc_id"]: d["text"] for d in docs}
        self._build_from_active_docs(phase="index", version=version)

    def apply_event(self, event: dict, version: str) -> None:
        op = event["op"]
        doc_id = event["doc_id"]
        if op in {"ADD", "MODIFY"}:
            self.docs[doc_id] = event["text"]
        elif op == "DELETE":
            self.docs.pop(doc_id, None)
        else:
            raise ValueError(f"Unsupported event op: {op}")
        self._build_from_active_docs(phase="update", version=version)

    def answer(self, question: str, version: str) -> dict:
        q_tokens = {tok.strip("?.,!").lower() for tok in question.split() if len(tok.strip("?.,!")) > 2}
        relevant = []
        for comm in self.communities:
            text_blob = (" ".join(comm["nodes"]) + " " + comm["summary"]).lower()
            if any(tok in text_blob for tok in q_tokens):
                relevant.append(comm)
        if not relevant:
            relevant = self.communities

        context = "\n\n".join(f"[Community {c['community_id']}]\n{c['summary']}" for c in relevant)
        prompt = f"Community Summaries:\n{context}\n\nQuestion: {question}\nAnswer concisely:"
        resp = self.llm_client.generate(
            prompt=prompt,
            method="full_graphrag",
            phase="query",
            doc_version=version,
        )
        sources = sorted({f"{d}@{version}" for c in relevant for d in c["doc_ids"]})
        return {
            "answer": resp.text,
            "retrieved_sources": sources,
            "query_tokens": resp.input_tokens + resp.output_tokens,
            "latency_ms": resp.latency_ms,
        }
