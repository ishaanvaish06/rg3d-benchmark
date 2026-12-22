import hashlib
import faiss
import numpy as np
from src.ingestion.chunker import chunk_document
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


class VectorRAG(BaseRAGMethod):
    def __init__(
        self,
        llm_client: UnifiedLLMClient,
        embedding_model: str = "BAAI/bge-m3",
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        top_k: int = 5,
        use_mock_embedder: bool = False,
    ):
        self.llm_client = llm_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        if use_mock_embedder:
            self.embedder = _DeterministicEmbedder()
        else:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(embedding_model)

        self.doc_chunks: dict[str, list[str]] = {}
        self.chunks_by_id: dict[str, dict] = {}
        self.active_chunk_ids: list[str] = []
        self.faiss_index: faiss.IndexFlatIP | None = None

    def _encode_normalized(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(self.embedder.encode(texts), dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms

    def _rebuild_index(self) -> None:
        self.active_chunk_ids = list(self.chunks_by_id.keys())
        if not self.active_chunk_ids:
            self.faiss_index = None
            return
        texts = [self.chunks_by_id[cid]["text"] for cid in self.active_chunk_ids]
        vecs = self._encode_normalized(texts)
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        self.faiss_index = index

    def _add_doc(self, doc_id: str, text: str, version: str) -> None:
        chunks = chunk_document(
            doc_id=doc_id,
            version=version,
            text=text,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        cids = []
        for c in chunks:
            cid = c["chunk_id"]
            self.chunks_by_id[cid] = c
            cids.append(cid)
        self.doc_chunks[doc_id] = cids

    def _remove_doc(self, doc_id: str) -> None:
        old_cids = self.doc_chunks.pop(doc_id, [])
        for cid in old_cids:
            self.chunks_by_id.pop(cid, None)

    def index(self, docs: list[dict], version: str) -> None:
        self.doc_chunks.clear()
        self.chunks_by_id.clear()
        for doc in docs:
            self._add_doc(doc["doc_id"], doc["text"], version)
        self._rebuild_index()

    def apply_event(self, event: dict, version: str) -> None:
        op = event["op"]
        doc_id = event["doc_id"]
        if op == "ADD":
            self._remove_doc(doc_id)
            self._add_doc(doc_id, event["text"], version)
        elif op == "MODIFY":
            self._remove_doc(doc_id)
            self._add_doc(doc_id, event["text"], version)
        elif op == "DELETE":
            self._remove_doc(doc_id)
        else:
            raise ValueError(f"Unsupported event op: {op}")
        self._rebuild_index()

    def answer(self, question: str, version: str) -> dict:
        retrieved_chunks = []
        if self.faiss_index is not None and self.active_chunk_ids:
            q_vec = self._encode_normalized([question])
            k = min(self.top_k, len(self.active_chunk_ids))
            _, indices = self.faiss_index.search(q_vec, k)
            for idx in indices[0]:
                if 0 <= idx < len(self.active_chunk_ids):
                    cid = self.active_chunk_ids[idx]
                    retrieved_chunks.append(self.chunks_by_id[cid])

        context = "\n\n".join(
            f"[{c['doc_id']}@{c['version']}]\n{c['text']}" for c in retrieved_chunks
        )
        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer concisely:"
        resp = self.llm_client.generate(
            prompt=prompt,
            method="vector_rag",
            phase="query",
            doc_version=version,
        )
        sources = [f"{c['doc_id']}@{c['version']}" for c in retrieved_chunks]
        return {
            "answer": resp.text,
            "retrieved_sources": sources,
            "query_tokens": resp.input_tokens + resp.output_tokens,
            "latency_ms": resp.latency_ms,
        }
