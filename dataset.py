"""
Synthetic corpus generator.
Produces 500 realistic documents across 5 domains.
In production you'd point this at real documents.
"""

import random

random.seed(42)

DOMAINS = {
    "machine_learning": [
        "transformer attention mechanism self-supervised learning",
        "neural network gradient descent backpropagation training loss",
        "convolutional filters image classification feature extraction",
        "reinforcement learning reward policy optimization agent",
        "embedding vector space representation semantic similarity",
        "fine-tuning pre-trained model transfer learning downstream task",
        "tokenization vocabulary subword BPE encoding text preprocessing",
        "batch normalization dropout regularization overfitting generalization",
        "BERT GPT language model masked prediction next sentence",
        "RLHF human feedback alignment safety preference learning",
    ],
    "databases": [
        "SQL query join table relational database index optimization",
        "NoSQL document store MongoDB flexible schema horizontal scaling",
        "vector database embedding similarity search approximate nearest neighbor",
        "ACID transactions consistency isolation durability atomicity",
        "sharding partitioning distributed database replication failover",
        "B-tree index range query lookup write amplification",
        "cache Redis in-memory key value TTL eviction LRU",
        "columnar storage OLAP analytics Parquet Arrow compression",
        "graph database nodes edges relationships traversal Cypher",
        "time series database InfluxDB metrics aggregation downsampling",
    ],
    "retrieval_systems": [
        "information retrieval BM25 inverted index term frequency",
        "dense retrieval bi-encoder DPR query passage embedding",
        "hybrid search sparse dense fusion reciprocal rank",
        "semantic search cosine similarity dot product ranking",
        "cross-encoder re-ranking pairwise scoring candidate selection",
        "RAG retrieval augmented generation knowledge grounding LLM",
        "ANN HNSW FAISS approximate nearest neighbor index",
        "query expansion pseudo relevance feedback term enrichment",
        "multi-stage retrieval first-pass recall second-pass precision",
        "latency throughput p99 percentile SLA sub-second response",
    ],
    "system_design": [
        "microservices architecture API gateway load balancer scalability",
        "message queue Kafka pub-sub event streaming async decoupling",
        "CDN edge caching static assets content delivery network",
        "Kubernetes pod deployment rolling update health check orchestration",
        "rate limiting throttling circuit breaker retry backoff resilience",
        "observability metrics tracing logging Prometheus Grafana alerting",
        "CI/CD pipeline automated testing deployment blue-green canary",
        "object storage S3 blob immutable durability availability zone",
        "gRPC REST protocol buffer serialization API contract versioning",
        "autoscaling horizontal vertical pod CPU memory threshold",
    ],
    "nlp": [
        "named entity recognition NER span classification tagging",
        "sentiment analysis opinion polarity positive negative neutral",
        "question answering extractive span prediction reading comprehension",
        "summarization abstractive extractive ROUGE recall precision",
        "machine translation encoder decoder attention cross-lingual",
        "coreference resolution pronoun entity linking document understanding",
        "relation extraction event detection triplet knowledge graph",
        "text classification multi-label hierarchical category taxonomy",
        "dialogue systems conversational AI intent slot filling",
        "zero-shot few-shot in-context learning prompt engineering",
    ],
}

TEMPLATES = [
    "An overview of {topic} with focus on practical applications.",
    "Deep dive into {topic}: concepts, trade-offs, and real-world use.",
    "How {topic} enables scalable enterprise systems.",
    "Benchmarking {topic} across different configurations and workloads.",
    "A beginner's guide to understanding {topic}.",
    "Advanced techniques in {topic} for high-performance pipelines.",
    "Comparing approaches to {topic} and when to use each.",
    "Common pitfalls when implementing {topic} and how to avoid them.",
    "Case study: deploying {topic} at scale in production.",
    "Research trends and future directions in {topic}.",
]


def generate_corpus(n: int = 500) -> tuple[list[str], list[str]]:
    """
    Returns (ids, texts) for n synthetic documents.
    """
    ids, texts = [], []
    domain_list = list(DOMAINS.items())

    for i in range(n):
        domain_name, phrases = random.choice(domain_list)
        topic = random.choice(phrases)
        template = random.choice(TEMPLATES)
        # Add some extra terms for variety
        extra = random.choice(phrases)
        text = template.format(topic=topic) + " " + extra
        ids.append(f"doc_{i:04d}")
        texts.append(text)

    return ids, texts


if __name__ == "__main__":
    ids, texts = generate_corpus(500)
    print(f"Generated {len(ids)} documents.")
    print("Sample:")
    for i in range(3):
        print(f"  [{ids[i]}] {texts[i]}")
 