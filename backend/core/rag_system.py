"""Local FAISS semantic retrieval. Index is deliberately ephemeral for free demos."""
import hashlib
import os
from typing import Any, Dict, List, Optional
import numpy as np
import faiss
from google import genai
from google.genai import types

class RAGSystem:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.client = genai.Client(api_key=self.api_key) if self.api_key else None
        self.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
        self.chunk_size = int(os.getenv("RAG_CHUNK_SIZE", "1200"))
        self.overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")
        self.documents: List[str] = []
        self.metadata: List[Dict[str, Any]] = []
        self.index = None

    def _chunks(self, text):
        text = " ".join(text.split())
        step = self.chunk_size - self.overlap
        return [text[i:i+self.chunk_size] for i in range(0, len(text), step) if text[i:i+self.chunk_size].strip()]

    def _embed(self, texts, task_type):
        if not self.client:
            raise RuntimeError("GEMINI_API_KEY required for embeddings")
        vectors = []
        for i in range(0, len(texts), 16):
            batch = texts[i:i+16]
            response = self.client.models.embed_content(model=self.embedding_model, contents=batch,
                config=types.EmbedContentConfig(task_type=task_type))
            vectors.extend([e.values for e in response.embeddings])
        result = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(result)
        return result

    def add_documents(self, documents: List[str], metadata_list: Optional[List[Dict[str, Any]]] = None) -> str:
        metadata_list = metadata_list if metadata_list is not None else [{} for _ in documents]
        if len(documents) != len(metadata_list):
            raise ValueError("Each document must have matching metadata")
        chunks, metas = [], []
        for i, (document, meta) in enumerate(zip(documents, metadata_list)):
            for j, chunk in enumerate(self._chunks(document)):
                item = dict(meta)
                item.setdefault("document_id", hashlib.sha256(document.encode()).hexdigest()[:16])
                item.setdefault("source", "Uploaded Document")
                item["chunk_id"] = f"{item['document_id']}:{j}"
                item["chunk_index"] = j
                chunks.append(chunk)
                metas.append(item)
        if not chunks:
            return "No text to index"
        vectors = self._embed(chunks, "RETRIEVAL_DOCUMENT")
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])
        if vectors.shape[1] != self.index.d:
            raise ValueError("Embedding dimension changed; rebuild index")
        self.index.add(vectors)
        self.documents.extend(chunks)
        self.metadata.extend(metas)
        return f"Indexed {len(chunks)} chunks from {len(documents)} documents"

    def load_documents(self, documents, metadata_list=None):
        return self.add_documents(documents, metadata_list)

    def search(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        if self.index is None or self.index.ntotal == 0:
            return {"retrieved_documents": [], "sources": []}
        vector = self._embed([query], "RETRIEVAL_QUERY")
        scores, indices = self.index.search(vector, min(n_results, self.index.ntotal))
        sources, texts = [], []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            text = self.documents[int(idx)]
            meta = self.metadata[int(idx)]
            texts.append(text)
            sources.append({**meta, "type": "document", "content": text,
                            "similarity_score": round(float(score), 4)})
        return {"retrieved_documents": texts, "sources": sources}

    def query(self, query: str, k: int = 5):
        return self.search(query, k)

    def get_document_count(self):
        return len(set(m.get("document_id") for m in self.metadata))

    def save_vectorstore(self):
        # Intentionally no persistence for the public temporary-storage demo.
        pass
