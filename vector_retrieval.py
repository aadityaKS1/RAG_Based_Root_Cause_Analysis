"""FAISS vector retrieval using cosine similarity."""
from __future__ import annotations
import json
import os
import numpy as np
from knowledge_base import KBEntry, load_kb


def _default_embedder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return lambda texts: np.asarray(model.encode(texts, show_progress_bar=False), dtype=np.float32)


def _normalize(vectors):
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("Embeddings must be a finite 2D array.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


class VectorRetriever:
    def __init__(self, embed_fn=None):
        self.embed_fn = embed_fn
        self.index = None
        self.entries: list[KBEntry] = []

    def _embed(self, texts):
        if self.embed_fn is None:
            self.embed_fn = _default_embedder()
        vectors = _normalize(self.embed_fn(texts))
        if vectors.shape[0] != len(texts) or vectors.shape[1] == 0:
            raise ValueError("Embedder returned an invalid embedding shape.")
        return vectors

    def build(self, entries):
        if not entries:
            raise ValueError("Cannot build a vector index from an empty knowledge base.")
        import faiss
        self.entries = list(entries)
        vectors = self._embed([e.summary for e in self.entries])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        return self

    def retrieve(self, query_summary, k=5):
        if self.index is None:
            raise RuntimeError("Call build() or load() before retrieve().")
        if k < 1:
            raise ValueError("k must be positive.")
        query = self._embed([query_summary])
        if query.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match index.")
        scores, indices = self.index.search(query, min(k, len(self.entries)))
        return [(self.entries[int(i)], float(score))
                for i, score in zip(indices[0], scores[0]) if i >= 0]

    def save(self, directory="vector_index"):
        if self.index is None:
            raise RuntimeError("No index has been built.")
        import faiss
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "entries.json"), "w", encoding="utf-8") as fh:
            json.dump([e.__dict__ for e in self.entries], fh, indent=2)

    def load(self, directory="vector_index"):
        import faiss
        self.index = faiss.read_index(os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "entries.json"), encoding="utf-8") as fh:
            self.entries = [KBEntry(**item) for item in json.load(fh)]
        if self.index.ntotal != len(self.entries):
            raise ValueError("FAISS index size differs from entries metadata.")
        return self


if __name__ == "__main__":
    entries = load_kb("knowledge_base.json")
    retriever = VectorRetriever().build(entries)
    retriever.save()
    if entries:
        print([(entry.entry_id, score) for entry, score in
               retriever.retrieve(entries[0].summary, k=5)])
