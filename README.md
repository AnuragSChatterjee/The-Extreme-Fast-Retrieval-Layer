# Extreme-Fast Retrieval Layer
**Concrete Problem 2 | AIntropy Interview**
Author: Anurag S. Chatterjee | Date: 2026-03-14

---

## Quick Start

```bash
# No external dependencies needed — uses numpy + scipy only
pip install numpy scipy

# Run the full benchmark (cold vs warm latency breakdown)
python benchmark.py

# Run the interactive CLI
python cli.py
```

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────┐
│        Semantic Cache           │ ← LRU, cosine sim threshold=0.85
│  (embed query → similarity scan)│
└────────────┬────────────────────┘
             │
        HIT ─┤─ MISS
             │      │
             │      ▼
             │  ┌──────────────┐
             │  │  Vector DB   │ ← cosine similarity, top-50 results
             │  └──────┬───────┘
             │         │
             │         ▼
             │  ┌──────────────┐
             │  │  Re-Ranker   │ ← cross-encoder scoring, top-50 → top-5
             │  └──────┬───────┘
             │         │
             │         ▼
             │    Store in cache
             │
             ▼
         Top-5 Results + Timing Breakdown
```

---

## Component Design Decisions

### 1. Embedder — `TFIDFEmbedder`
- **Used here:** TF-IDF bag-of-words (no external deps)
- **Production swap:** `sentence-transformers` `all-MiniLM-L6-v2`
  ```python
  from sentence_transformers import SentenceTransformer
  model = SentenceTransformer('all-MiniLM-L6-v2')
  vec = model.encode(query)  # same API
  ```
- Same interface — one line swap.

### 2. Vector DB — `VectorDB`
- **Used here:** In-memory numpy matrix dot product — O(N × dim)
- **Production swap:** ChromaDB / Pinecone / FAISS HNSW index
- FAISS HNSW reduces search to O(log N) → handles 100M docs

### 3. Semantic Cache — `SemanticCache`
- LRU eviction via `OrderedDict`
- Cache hit: cosine similarity ≥ 0.85 (tunable)
- **Why 0.85?** Balances hit rate vs. precision. Lower = more hits
  but may return wrong cached answer. Higher = fewer hits but precise.

### 4. Cross-Encoder Re-Ranker — `CrossEncoderReranker`
- **Why re-rank at all?**
  Vector DB uses *bi-encoders*: query and document are embedded
  independently and compared by dot product. This is fast but loses
  query-document interaction (e.g. exact term overlap, negation).
  Cross-encoders read the (query, doc) pair *jointly* — much more
  accurate but slower. By applying it only to the top-50 candidates
  (not all 100M docs), we get accuracy gains without killing latency.
- **Used here:** Jaccard + query coverage overlap scoring
- **Production swap:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
  ```python
  from sentence_transformers import CrossEncoder
  model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
  scores = model.predict([(query, doc) for doc in top50_texts])
  ```

---

## Latency Budget (typical results on this POC)

| Step | Cold (ms) | Warm (ms) |
|------|-----------|-----------|
| Query embedding | ~0.2 | ~0.2 |
| Cache lookup | ~0.1 | ~0.1 |
| Vector DB search | ~5–15 | — |
| Cross-encoder re-rank | ~0.5–2 | — |
| Cache store | ~0.1 | — |
| **Total** | **~6–18ms** | **~0.3–0.5ms** |

> Production with sentence-transformers: cold ~80–300ms, warm ~15–50ms.
> Still sub-second for both paths.

---

## Files

| File | Purpose |
|------|---------|
| `middleware.py` | Core system: embedder, vector DB, cache, re-ranker, orchestrator |
| `dataset.py` | Synthetic 500-document corpus generator |
| `benchmark.py` | Cold vs. warm latency benchmark with full breakdown |
| `cli.py` | Interactive query interface |
| `README.md` | This file |

---

## Key Points To Take Note Of 

1. **Why semantic cache instead of exact cache?**
   Exact cache only hits on byte-identical queries. Semantic cache
   hits on *meaning*-equivalent queries (e.g. "cosine similarity"
   and "dot product distance" both hit the same result).

2. **Why fetch 50 then re-rank to 5?**
   Vector DB retrieval is a recall-optimised first pass — it's fast
   but approximate. Re-ranking is a precision-optimised second pass
   on a small candidate set. This two-stage design is the industry
   standard (used by Google, Bing, and all major RAG systems).

3. **How would we need to scale this to 100M documents?**
   - Replace numpy dot product with FAISS HNSW index
   - Distribute VectorDB across shards (each node owns a slice)
   - Cache layer sits in front of the entire fleet (Redis / Memcached)
   - Embed queries with GPU-accelerated sentence-transformers

4. **What's the accuracy delta of re-ranking?**
   In academic benchmarks (MS MARCO), cross-encoder re-ranking over
   BM25 top-100 improves MRR@10 from ~0.18 to ~0.39 — roughly 2×.
   Our benchmark shows this qualitatively via `rerank_score` vs
   raw `score` in results.
