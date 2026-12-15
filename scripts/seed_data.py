"""Seed deterministic synthetic datasets and index the persistent local Qdrant store."""

from __future__ import annotations

from sentinelai.config import get_settings
from sentinelai.data.generators import generate_all_datasets
from sentinelai.rag.hybrid_search import HybridRetriever
from sentinelai.rag.vector_store import close_local_qdrant_clients


def main() -> None:
    settings = get_settings()
    print(f"[SentinelAI] Seeding synthetic dataset (seed={settings.random_seed})...")
    result = generate_all_datasets(settings=settings)
    print(
        f"[SentinelAI] Generated {len(result['incidents'])} incidents, "
        f"{len(result['logs'])} logs, {len(result['metrics'])} metric points, "
        f"{len(result['knowledge_docs'])} knowledge documents."
    )

    print(f"[SentinelAI] Indexing local Qdrant collection at {settings.qdrant_path}...")
    retriever = HybridRetriever(settings=settings, force_reindex=True)
    print(
        f"[SentinelAI] Indexed {len(retriever.chunks)} chunks into '{settings.qdrant_collection}' "
        f"using embedder='{retriever.vector_store.embedder.name}'."
    )
    close_local_qdrant_clients()


if __name__ == "__main__":
    main()
