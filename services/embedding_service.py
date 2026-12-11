"""Turns text into vectors (embeddings) for semantic search.

OOP concepts shown here
-----------------------
* Abstraction  : BaseEmbedder defines WHAT an embedder must do (embed a list of texts).
* Inheritance  : SentenceTransformerEmbedder and HashingEmbedder both extend it.
* Polymorphism : EmbeddingService uses whichever embedder it has; callers never know which.

SentenceTransformerEmbedder is the real, high-quality model (all-MiniLM-L6-v2, free, runs
on your CPU, ~90 MB download the first time).
HashingEmbedder is a tiny offline fallback (bag-of-words hashing). It needs no download,
so unit tests run instantly and the app still works if the model cannot be downloaded.
Its search quality is lower, and the sidebar shows which one is active.
"""
from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from typing import List


class BaseEmbedder(ABC):
    name: str = "base"

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return one vector per input text."""


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str):
        # Imported here so the app can still start (with the fallback) if the package is missing.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.name = f"sentence-transformers ({model_name.split('/')[-1]})"

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()


class HashingEmbedder(BaseEmbedder):
    """Deterministic offline embedder: words (and word pairs) are hashed into a fixed-size vector."""

    def __init__(self, dim: int = 384):
        self._dim = dim
        self.name = "hashing fallback (offline, lower quality)"

    @staticmethod
    def _tokens(text: str) -> List[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        # light plural handling so "laptops" and "laptop" share a slot
        words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def embed(self, texts: List[str]) -> List[List[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self._dim
            for tok in self._tokens(text):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                vec[h % self._dim] += 1.0 if "_" not in tok else 0.5
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class EmbeddingService:
    """Facade used by the rest of the app.

    backend: "auto"  -> try sentence-transformers, fall back to hashing if it fails
             "sentence-transformers" -> real model only (raises if unavailable)
             "hashing" -> offline fallback only (used by tests)
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 backend: str = "auto"):
        self.warning: str = ""
        self._embedder = self._build(model_name, backend)

    def _build(self, model_name: str, backend: str) -> BaseEmbedder:
        if backend == "hashing":
            return HashingEmbedder()
        try:
            return SentenceTransformerEmbedder(model_name)
        except Exception as exc:  # missing package, no internet on first run, etc.
            if backend == "sentence-transformers":
                raise
            self.warning = (
                f"Could not load the sentence-transformers model ({type(exc).__name__}). "
                "Using the simple offline fallback instead; semantic search quality will be lower. "
                "Check your internet connection on the first run so the model can download."
            )
            return HashingEmbedder()

    @property
    def backend_name(self) -> str:
        return self._embedder.name

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        return self._embedder.embed(list(texts))

    def embed_query(self, query: str) -> List[float]:
        return self._embedder.embed([query])[0]
