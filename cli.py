"""
cli.py — Interactive query interface

Run: python cli.py
Type any query to see cold/warm path behavior live.
Type 'stats' to see cache statistics.
Type 'quit' to exit.
"""

from middleware import TFIDFEmbedder, VectorDB, SemanticCache, CrossEncoderReranker, RetrievalMiddleware
from dataset import generate_corpus


def main():
    print("\n" + "=" * 60)
    print("  Retrieval Middleware — Interactive CLI")
    print("  Concrete Problem 2 | Anurag S. Chatterjee")
    print("=" * 60)
    print("  Building index...")

    ids, texts = generate_corpus(500)
    embedder = TFIDFEmbedder()
    embedder.fit(texts)
    embeddings = [embedder.embed(t) for t in texts]
    db = VectorDB()
    db.upsert(ids, texts, embeddings)
    cache = SemanticCache(capacity=100, threshold=0.85)
    reranker = CrossEncoderReranker()
    middleware = RetrievalMiddleware(embedder, db, cache, reranker)

    print("  Ready! Type a query (or 'stats' / 'quit')\n")

    while True:
        try:
            query = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query:
            continue
        if query.lower() == "quit":
            print("Bye!")
            break
        if query.lower() == "stats":
            print(f"\n  Hits: {cache.hits} | Misses: {cache.misses} | "
                  f"Hit rate: {cache.hit_rate*100:.1f}% | "
                  f"Entries: {len(cache.store)}\n")
            continue

        result = middleware.query(query)
        t = result["timings"]

        print(f"\n  Path  : {result['path']}", end="")
        if result["similarity_score"]:
            print(f" (sim={result['similarity_score']})", end="")
        print()
        print(f"  Total : {t['total_ms']}ms", end="")

        if result["path"] == "CACHE MISS":
            print(f" [embed={t['embed_ms']} | "
                  f"lookup={t['cache_lookup_ms']} | "
                  f"db={t['vector_db_ms']} | "
                  f"rerank={t['rerank_ms']} | "
                  f"store={t['cache_store_ms']}]")
        else:
            print(f" [embed={t['embed_ms']} | "
                  f"lookup={t['cache_lookup_ms']}]")

        print("\n  Top results:")
        for i, r in enumerate(result["results"], 1):
            score_key = "rerank_score" if "rerank_score" in r else "score"
            print(f"    {i}. [{r[score_key]:.3f}] {r['text'][:80]}")
        print()


if __name__ == "__main__":
    main()
 