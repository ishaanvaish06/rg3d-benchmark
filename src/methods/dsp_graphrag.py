import hashlib
import json
import networkx as nx
import numpy as np
from src.ingestion.chunker import chunk_document, diff_chunks
from src.llm.client import UnifiedLLMClient
from src.methods.base import BaseRAGMethod


class _DeterministicEmbedder:
    def __init__(self, dim: int = 64):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                vecs[i, idx] += 1.0
        return vecs


class DSPGraphRAG(BaseRAGMethod):
    def __init__(
        self,
        llm_client: UnifiedLLMClient,
        embedding_model: str = "BAAI/bge-m3",
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        alias_similarity_threshold: float = 0.88,
        use_provenance_delete: bool = True,
        use_delta_diff: bool = True,
        use_conflict_invalidation: bool = True,
        use_alias_guard: bool = True,
        use_mock_embedder: bool = False,
        embedder=None,
    ):
        self.llm_client = llm_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.alias_similarity_threshold = alias_similarity_threshold
        self.use_provenance_delete = use_provenance_delete
        self.use_delta_diff = use_delta_diff
        self.use_conflict_invalidation = use_conflict_invalidation
        self.use_alias_guard = use_alias_guard

        if embedder is not None:
            self.embedder = embedder
        elif use_mock_embedder:
            self.embedder = _DeterministicEmbedder()
        else:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(embedding_model)

        self.graph = nx.MultiDiGraph()
        self.doc_chunks: dict[str, list[dict]] = {}

    def _encode_normalized(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(self.embedder.encode(texts), dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms

    def _resolve_entity(self, name: str) -> str:
        clean = name.strip()
        if not clean or not self.use_alias_guard or self.graph.number_of_nodes() == 0:
            return clean
        if clean in self.graph:
            return clean
        existing = list(self.graph.nodes())
        vecs = self._encode_normalized([clean] + existing)
        query_vec = vecs[0]
        cand_vecs = vecs[1:]
        sims = cand_vecs @ query_vec
        best_idx = int(np.argmax(sims))
        if float(sims[best_idx]) >= self.alias_similarity_threshold:
            return existing[best_idx]
        return clean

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
            method="dsp_graphrag",
            phase=phase,
            doc_version=version,
        )
        return self._parse_triples(resp.text)

    def _add_triple(self, head: str, rel: str, tail: str, doc_id: str, chunk_hash: str, version: str) -> None:
        u = self._resolve_entity(head)
        v = self._resolve_entity(tail)
        prov = (doc_id, chunk_hash)

        for node in (u, v):
            if node not in self.graph:
                self.graph.add_node(node, provenance={prov})
            else:
                self.graph.nodes[node]["provenance"].add(prov)

        if self.use_conflict_invalidation:
            for _, v_old, _, data in self.graph.out_edges(u, keys=True, data=True):
                if data.get("relation") == rel and v_old != v and not data.get("tombstoned", False):
                    edge_prov = data.get("provenance", set())
                    if edge_prov and all(d == doc_id for d, _ in edge_prov):
                        data["tombstoned"] = True

        if self.graph.has_edge(u, v, key=rel):
            edge_data = self.graph[u][v][rel]
            edge_data["provenance"].add(prov)
            edge_data["doc_version"] = version
            edge_data["tombstoned"] = False
        else:
            self.graph.add_edge(
                u,
                v,
                key=rel,
                relation=rel,
                provenance={prov},
                doc_version=version,
                tombstoned=False,
            )

    def _prune_provenance(self, doc_id: str, chunk_hash: str | None = None) -> None:
        edges_to_remove = []
        for u, v, k, data in self.graph.edges(keys=True, data=True):
            prov = data.get("provenance", set())
            if chunk_hash is None:
                prov = {p for p in prov if p[0] != doc_id}
            else:
                prov.discard((doc_id, chunk_hash))
            data["provenance"] = prov
            if not prov:
                edges_to_remove.append((u, v, k))
        for u, v, k in edges_to_remove:
            self.graph.remove_edge(u, v, key=k)

        nodes_to_remove = []
        for node, data in self.graph.nodes(data=True):
            prov = data.get("provenance", set())
            if chunk_hash is None:
                prov = {p for p in prov if p[0] != doc_id}
            else:
                prov.discard((doc_id, chunk_hash))
            data["provenance"] = prov
            if not prov:
                nodes_to_remove.append(node)
        for node in nodes_to_remove:
            self.graph.remove_node(node)

    def index(self, docs: list[dict], version: str) -> None:
        self.graph.clear()
        self.doc_chunks.clear()
        for doc in docs:
            doc_id = doc["doc_id"]
            chunks = chunk_document(
                doc_id=doc_id,
                version=version,
                text=doc["text"],
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            self.doc_chunks[doc_id] = chunks
            for chunk in chunks:
                for t in self._extract_triples(chunk["text"], phase="index", version=version):
                    self._add_triple(
                        t["head"],
                        t["relation"],
                        t["tail"],
                        doc_id=doc_id,
                        chunk_hash=chunk["chunk_hash"],
                        version=version,
                    )

    def apply_event(self, event: dict, version: str) -> None:
        op = event["op"]
        doc_id = event["doc_id"]

        if op == "DELETE":
            self.doc_chunks.pop(doc_id, None)
            if self.use_provenance_delete:
                self._prune_provenance(doc_id)
            return

        if op == "ADD":
            new_chunks = chunk_document(
                doc_id=doc_id,
                version=version,
                text=event["text"],
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            self.doc_chunks[doc_id] = new_chunks
            for chunk in new_chunks:
                for t in self._extract_triples(chunk["text"], phase="update", version=version):
                    self._add_triple(
                        t["head"],
                        t["relation"],
                        t["tail"],
                        doc_id=doc_id,
                        chunk_hash=chunk["chunk_hash"],
                        version=version,
                    )
            return

        if op == "MODIFY":
            new_chunks = chunk_document(
                doc_id=doc_id,
                version=version,
                text=event["text"],
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            old_chunks = self.doc_chunks.get(doc_id, [])
            if self.use_delta_diff:
                diff = diff_chunks(old_chunks, new_chunks)
                for removed in diff["removed"]:
                    self._prune_provenance(doc_id, removed["chunk_hash"])
                chunks_to_extract = diff["added"]
            else:
                self._prune_provenance(doc_id)
                chunks_to_extract = new_chunks

            self.doc_chunks[doc_id] = new_chunks
            for chunk in chunks_to_extract:
                for t in self._extract_triples(chunk["text"], phase="update", version=version):
                    self._add_triple(
                        t["head"],
                        t["relation"],
                        t["tail"],
                        doc_id=doc_id,
                        chunk_hash=chunk["chunk_hash"],
                        version=version,
                    )
            return

        raise ValueError(f"Unsupported event op: {op}")

    def answer(self, question: str, version: str) -> dict:
        q_lower = question.lower()
        q_tokens = {tok.strip("?.,!") for tok in q_lower.split() if len(tok.strip("?.,!")) > 2}

        seed_nodes = set()
        for node in self.graph.nodes():
            n_lower = node.lower()
            if n_lower in q_lower or any(tok in n_lower for tok in q_tokens):
                seed_nodes.add(node)

        if not seed_nodes:
            seed_nodes = set(self.graph.nodes())

        visited = set(seed_nodes)
        frontier = set(seed_nodes)
        collected_edges = []
        seen_edge_keys = set()

        for _ in range(2):
            next_frontier = set()
            for node in frontier:
                for u, v, k, data in self.graph.out_edges(node, keys=True, data=True):
                    if data.get("tombstoned", False):
                        continue
                    ek = (u, v, k)
                    if ek not in seen_edge_keys:
                        seen_edge_keys.add(ek)
                        collected_edges.append((u, data.get("relation", k), v, data))
                    if v not in visited:
                        visited.add(v)
                        next_frontier.add(v)
                for u, v, k, data in self.graph.in_edges(node, keys=True, data=True):
                    if data.get("tombstoned", False):
                        continue
                    ek = (u, v, k)
                    if ek not in seen_edge_keys:
                        seen_edge_keys.add(ek)
                        collected_edges.append((u, data.get("relation", k), v, data))
                    if u not in visited:
                        visited.add(u)
                        next_frontier.add(u)
            frontier = next_frontier

        sources = set()
        context_lines = []
        for u, rel, v, data in collected_edges:
            edge_ver = data.get("doc_version", version)
            doc_ids = sorted({d for d, _ in data.get("provenance", set())})
            for d in doc_ids:
                sources.add(f"{d}@{edge_ver}")
            prov_str = ", ".join(f"{d}@{edge_ver}" for d in doc_ids)
            context_lines.append(f"({u}) -[{rel}]-> ({v}) [sources: {prov_str}]")

        context = "\n".join(context_lines)
        prompt = f"Knowledge Graph Context:\n{context}\n\nQuestion: {question}\nAnswer concisely:"
        resp = self.llm_client.generate(
            prompt=prompt,
            method="dsp_graphrag",
            phase="query",
            doc_version=version,
        )
        return {
            "answer": resp.text,
            "retrieved_sources": sorted(sources),
            "query_tokens": resp.input_tokens + resp.output_tokens,
            "latency_ms": resp.latency_ms,
        }
