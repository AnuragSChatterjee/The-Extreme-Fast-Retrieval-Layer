"""
Extreme-Fast Retrieval Layer — Concrete Problem 2
Author: Anurag S. Chatterjee
Date: 2026-03-14

Architecture:
  User Query
      │
      ▼
  Semantic Cache  ──── HIT ────► Return cached result (fast path ~10-30ms)
      │ MISS
      ▼
  Vector DB (ChromaDB-style in-memory store)
      │  fetch top-50
      ▼
  Cross-Encoder Re-ranker (lightweight TF-IDF cosine)
      │  return top-5
      ▼
  Result + store in cache
"""

import time
import math
import json
import hashlib
import random
import numpy as np
from collections import OrderedDict
from typing import Optional

# ─────────────────────────────────────────────────────────────
# 1. LIGHTWEIGHT EMBEDDER
#    Uses TF-IDF style term frequency vectors.
#    No external model needed — runs fully locally.
#    In production you'd swap this for sentence-transformers
#    all-MiniLM-L6-v2 with a single line change.
# ─────────────────────────────────────────────────────────────

class TFIDFEmbedder:
    """
    Lightweight bag-of-words TF-IDF embedder.
    Vocabulary is built from the corpus at index time.
    Each query/doc becomes a unit-normed vector.
    Cosine similarity between two vectors = dot product
    (since both are L2-normalised).
    """

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.doc_count: int = 0

    def _tokenize(self, text: str) -> list[str]:
        return text.lower().split()

    def fit(self, corpus: list[str]):
        """Build vocabulary and IDF weights from corpus."""
        self.doc_count = len(corpus)
        df: dict[str, int] = {}

        for doc in corpus:
            tokens = set(self._tokenize(doc))
            for t in tokens:
                df[t] = df.get(t, 0) + 1

        self.vocab = {w: i for i, w in enumerate(sorted(df.keys()))}
        V = len(self.vocab)
        self.idf = np.zeros(V)
        for w, idx in self.vocab.items():
            self.idf[idx] = math.log((1 + self.doc_count) / (1 + df[w])) + 1.0

    def embed(self, text: str) -> np.ndarray:
        """Convert text to a unit-normed TF-IDF vector."""
        tokens = self._tokenize(text)
        V = len(self.vocab)
        vec = np.zeros(V)
        for t in tokens:
            if t in self.vocab:
                vec[self.vocab[t]] += 1.0
        vec = vec * self.idf
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


# ─────────────────────────────────────────────────────────────
# 2. IN-MEMORY VECTOR DATABASE
#    Stores document embeddings + metadata.
#    search() does brute-force cosine similarity (dot product
#    on unit vectors). For 100M docs in production you'd use
#    FAISS HNSW or Pinecone's ANN index for sub-100ms search.
# ─────────────────────────────────────────────────────────────

class VectorDB:
    """
    Simulates a production vector database (Pinecone / ChromaDB).
    Stores pre-computed embeddings and retrieves top-k by cosine
    similarity using numpy matrix multiplication.
    """

    def __init__(self):
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.embeddings: Optional[np.ndarray] = None  # shape: (N, dim)

    def upsert(self, ids: list[str], texts: list[str], embeddings: list[np.ndarray]):
        self.ids = ids
        self.texts = texts
        self.embeddings = np.stack(embeddings)  # (N, dim)
        print(f"[VectorDB] Indexed {len(ids)} documents.")

    def search(self, query_vec: np.ndarray, top_k: int = 50) -> list[dict]:
        """
        Returns top_k results as list of dicts with keys:
        id, text, score (cosine similarity).
        Time complexity: O(N * dim) — fine for POC,
        use FAISS for 100M+ scale.
        """
        scores = self.embeddings @ query_vec  # (N,) cosine sim
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"id": self.ids[i], "text": self.texts[i], "score": float(scores[i])}
            for i in top_indices
        ]


# ─────────────────────────────────────────────────────────────
# 3. LIGHTWEIGHT CROSS-ENCODER RE-RANKER
#    In production: sentence-transformers cross-encoder/
#    ms-marco-MiniLM-L-6-v2 reads (query, doc) pairs together
#    for much higher accuracy than bi-encoder retrieval alone.
#    Here we simulate it with query-doc TF overlap scoring,
#    which demonstrates the same architectural pattern.
# ─────────────────────────────────────────────────────────────

class CrossEncoderReranker:
    """
    Simulates a cross-encoder re-ranker.

    Why cross-encoders beat vector similarity alone:
    - Vector DB uses BI-encoders: query and doc are embedded
      independently. Fast but loses query-doc interaction.
    - Cross-encoders read query + doc TOGETHER, capturing
      exact term overlap, negation, and phrasing nuance.
    - Trade-off: cross-encoders are slower (~10-50ms per pair)
      so we only apply them to the top-50 candidates from VectorDB,
      not the full corpus.
    """

    def score(self, query: str, doc: str) -> float:
        """
        Compute query-document relevance score.
        Uses Jaccard similarity over token sets as a fast
        approximation of cross-encoder behaviour.
        """
        q_tokens = set(query.lower().split())
        d_tokens = set(doc.lower().split())
        if not q_tokens or not d_tokens:
            return 0.0
        intersection = len(q_tokens & d_tokens)
        union = len(q_tokens | d_tokens)
        # Weighted: reward coverage of query terms specifically
        query_coverage = intersection / len(q_tokens)
        jaccard = intersection / union
        return 0.6 * query_coverage + 0.4 * jaccard

    def rerank(self, query: str, candidates: list[dict], top_n: int = 5) -> list[dict]:
        """Re-score top-50 candidates and return top_n."""
        for c in candidates:
            c["rerank_score"] = self.score(query, c["text"])
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_n]


# ─────────────────────────────────────────────────────────────
# 4. SEMANTIC CACHE
#    LRU cache keyed by query embeddings.
#    Cache hit condition: cosine similarity >= threshold (0.85).
#    Eviction: least-recently-used (LRU) when capacity exceeded.
# ─────────────────────────────────────────────────────────────

class SemanticCache:
    """
    Stores (embedding, result) pairs.
    On lookup: embed the new query, scan cache for any stored
    embedding with cosine sim >= threshold. If found → HIT.

    LRU eviction: OrderedDict moves hits to end; oldest entry
    at front is evicted when capacity is exceeded.
    """

    def __init__(self, capacity: int = 100, threshold: float = 0.85):
        self.capacity = capacity
        self.threshold = threshold
        self.store: OrderedDict[str, dict] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _make_key(self, embedding: np.ndarray) -> str:
        return hashlib.md5(embedding.tobytes()).hexdigest()

    def lookup(self, query_embedding: np.ndarray) -> Optional[list[dict]]:
        """
        Scan cache for semantically similar query.
        Returns cached result if similarity >= threshold, else None.
        """
        best_score = 0.0
        best_key = None

        for key, entry in self.store.items():
            score = float(np.dot(query_embedding, entry["embedding"]))
            if score > best_score:
                best_score = score
                best_key = key

        if best_score >= self.threshold and best_key:
            # Move to end (most recently used)
            self.store.move_to_end(best_key)
            self.hits += 1
            return self.store[best_key]["result"], best_score
        self.misses += 1
        return None, 0.0

    def store_result(self, query_embedding: np.ndarray, result: list[dict]):
        """Add result to cache, evict LRU entry if at capacity."""
        key = self._make_key(query_embedding)
        if key in self.store:
            self.store.move_to_end(key)
        else:
            if len(self.store) >= self.capacity:
                self.store.popitem(last=False)  # evict LRU
        self.store[key] = {"embedding": query_embedding, "result": result}

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────
# 5. MIDDLEWARE ORCHESTRATOR
#    Ties everything together. This is the layer that sits
#    between the user and the vector DB.
# ─────────────────────────────────────────────────────────────

class RetrievalMiddleware:
    """
    Main middleware class.
    Call .query(text) for each user query.
    Returns result dict with timing breakdown.
    """

    def __init__(self, embedder: TFIDFEmbedder, db: VectorDB,
                 cache: SemanticCache, reranker: CrossEncoderReranker):
        self.embedder = embedder
        self.db = db
        self.cache = cache
        self.reranker = reranker

    def query(self, user_query: str) -> dict:
        timings = {}
        overall_start = time.perf_counter()

        # Step 1: Embed the query
        t0 = time.perf_counter()
        query_vec = self.embedder.embed(user_query)
        timings["embed_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 2: Check semantic cache
        t0 = time.perf_counter()
        cached_result, sim_score = self.cache.lookup(query_vec)
        timings["cache_lookup_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        if cached_result is not None:
            timings["total_ms"] = round((time.perf_counter() - overall_start) * 1000, 2)
            return {
                "path": "CACHE HIT",
                "similarity_score": round(sim_score, 4),
                "results": cached_result,
                "timings": timings,
            }

        # Step 3: Cache miss — query vector DB for top-50
        t0 = time.perf_counter()
        candidates = self.db.search(query_vec, top_k=50)
        timings["vector_db_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 4: Re-rank top-50 → top-5 with cross-encoder
        t0 = time.perf_counter()
        top5 = self.reranker.rerank(user_query, candidates, top_n=5)
        timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 5: Store result in cache
        t0 = time.perf_counter()
        self.cache.store_result(query_vec, top5)
        timings["cache_store_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        timings["total_ms"] = round((time.perf_counter() - overall_start) * 1000, 2)
        return {
            "path": "CACHE MISS",
            "similarity_score": None,
            "results": top5,
            "timings": timings,
        }
 