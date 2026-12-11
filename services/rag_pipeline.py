"""Retrieval-Augmented Generation (RAG) pipeline - the "retrieval" half.

Steps implemented (matching the project brief)
1. Read product information (from SQLite, which was loaded from the CSV) and documents (data/docs/*.md).
2. Convert each product into a text document.
3. Split long documents into overlapping chunks.
4. Generate embeddings (EmbeddingService).
5. Store embeddings in ChromaDB (a vector database; saved on disk).
6. Retrieve the most similar chunks for a question (cosine similarity).
7. The chatbot passes the retrieved text to the LLM (see ai_chatbot.py).
8. Missing information is handled: chunks below a similarity threshold are dropped,
   so "nothing relevant found" is a real, detectable outcome.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import chromadb

from models.product import Product
from services.embedding_service import EmbeddingService
from utils.helpers import STOPWORDS, chunk_text, normalize_token, tokenize


@dataclass
class RetrievedChunk:
    text: str
    source: str          # product name or document file name
    kind: str            # "product" or "document"
    score: float         # similarity, higher is better (0..1)
    metadata: Dict


class RAGPipeline:
    COLLECTION = "retail_knowledge"

    def __init__(self, embedder: EmbeddingService, persist_dir: Optional[str | Path] = None,
                 chunk_size: int = 600, chunk_overlap: int = 80, min_score: float = 0.2):
        self._embedder = embedder
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self.min_score = min_score
        if persist_dir:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        else:
            self._client = chromadb.EphemeralClient()
        self._collection = None

    # ------------------------------------------------------------- building
    def build_documents(self, products: List[Product], docs_dir: Optional[str | Path] = None):
        """Steps 1-3: products + files -> list of (id, text, metadata)."""
        docs = []
        for p in products:
            docs.append((f"product::{p.name}", p.to_document(),
                         {"kind": "product", "source": p.name, "category": p.category, "brand": p.brand}))
        if docs_dir and Path(docs_dir).exists():
            for path in sorted(Path(docs_dir).glob("*.md")) + sorted(Path(docs_dir).glob("*.txt")):
                text = path.read_text(encoding="utf-8")
                for i, chunk in enumerate(chunk_text(text, self._chunk_size, self._chunk_overlap)):
                    docs.append((f"doc::{path.name}::{i}", chunk,
                                 {"kind": "document", "source": path.name, "category": "", "brand": ""}))
        return docs

    @staticmethod
    def _signature(docs) -> str:
        h = hashlib.md5()
        for doc_id, text, _ in docs:
            h.update(doc_id.encode("utf-8"))
            h.update(text.encode("utf-8"))
        return h.hexdigest()

    def build_index(self, products: List[Product], docs_dir: Optional[str | Path] = None,
                    force: bool = False) -> int:
        """Steps 4-5: embed everything and store it. Skips work if nothing changed."""
        docs = self.build_documents(products, docs_dir)
        signature = self._signature(docs) + "|" + self._embedder.backend_name

        existing = self._client.get_or_create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine", "signature": signature})
        if not force and existing.metadata and existing.metadata.get("signature") == signature \
                and existing.count() == len(docs):
            self._collection = existing
            return existing.count()

        try:
            self._client.delete_collection(self.COLLECTION)
        except Exception:
            pass
        self._collection = self._client.create_collection(
            self.COLLECTION, metadata={"hnsw:space": "cosine", "signature": signature})
        if not docs:
            return 0

        batch = 64
        for i in range(0, len(docs), batch):
            part = docs[i:i + batch]
            self._collection.add(
                ids=[d[0] for d in part],
                documents=[d[1] for d in part],
                metadatas=[d[2] for d in part],
                embeddings=self._embedder.embed_texts([d[1] for d in part]),
            )
        return self._collection.count()

    # ------------------------------------------------------------ retrieval
    @staticmethod
    def _keyword_overlap(query: str, text: str) -> float:
        """Share of the query's meaningful words that appear in the text (0..1)."""
        words = {normalize_token(t) for t in tokenize(query) if t not in STOPWORDS}
        if not words:
            return 0.0
        haystack = {normalize_token(t) for t in tokenize(text)}
        return len(words & haystack) / len(words)

    def retrieve(self, query: str, top_k: int = 5, kind: Optional[str] = None) -> List[RetrievedChunk]:
        """Step 6: hybrid retrieval = semantic similarity (70%) + keyword overlap (30%).

        Pure embedding search can miss exact terms (like "RTX" or "return"), and pure keyword
        search misses paraphrases, so the two scores are blended. Returns [] when nothing is
        relevant enough - the chatbot then says "I don't have that information".
        """
        if self._collection is None or self._collection.count() == 0 or not query.strip():
            return []
        where = {"kind": kind} if kind else None
        pool = min(max(top_k * 4, 20), self._collection.count())
        res = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=pool,
            where=where,
        )
        chunks = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            semantic = 1.0 - float(dist)  # cosine distance -> similarity
            lexical = self._keyword_overlap(query, text)
            if semantic < self.min_score and lexical == 0:
                continue
            score = 0.7 * semantic + 0.3 * lexical
            if score >= self.min_score:
                chunks.append(RetrievedChunk(text, meta.get("source", ""), meta.get("kind", ""), score, meta))
        chunks.sort(key=lambda c: -c.score)
        return chunks[:top_k]

    @property
    def size(self) -> int:
        return self._collection.count() if self._collection is not None else 0
