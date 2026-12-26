"""Persistent local Qdrant vector store with P1 cloud Qdrant support."""

from __future__ import annotations

import uuid
from pathlib import Path
from threading import Lock
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)

from sentinelai.config import Settings, get_settings
from sentinelai.rag.embeddings import BaseEmbeddingProvider, create_embedding_provider
from sentinelai.rag.ingestion import DocumentChunk, date_str_to_int

_CLIENT_LOCK = Lock()
_LOCAL_CLIENTS: dict[str, QdrantClient] = {}


def get_qdrant_client(settings: Settings) -> QdrantClient:
    """Return a QdrantClient for cloud URL (P1) or persistent local storage (P0).

    Local Qdrant clients on Windows hold a directory file lock, so instances are
    cached per resolved path within the process to prevent lock collisions.
    """
    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
        )

    resolved = str(Path(settings.qdrant_path).resolve())
    with _CLIENT_LOCK:
        client = _LOCAL_CLIENTS.get(resolved)
        if client is None:
            Path(resolved).mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=resolved)
            _LOCAL_CLIENTS[resolved] = client
        return client


def close_local_qdrant_clients() -> None:
    """Close all cached local Qdrant clients (useful in tests or shutdown)."""
    with _CLIENT_LOCK:
        for client in _LOCAL_CLIENTS.values():
            try:
                client.close()
            except Exception:
                pass
        _LOCAL_CLIENTS.clear()


class QdrantVectorStore:
    """Wrapper around Qdrant collection indexing and metadata-filtered dense search."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: BaseEmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or create_embedding_provider(
            model_name=self.settings.embedding_model,
            allow_fallback=self.settings.allow_embedding_fallback,
        )
        self.collection_name = self.settings.qdrant_collection
        self.client = get_qdrant_client(self.settings)

    def collection_exists_and_populated(self) -> bool:
        """Check whether the target collection exists and has indexed vectors."""
        try:
            collections = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in collections:
                return False
            info = self.client.get_collection(self.collection_name)
            return (info.points_count or 0) > 0
        except Exception:
            return False

    def recreate_and_index(self, chunks: list[DocumentChunk]) -> int:
        """Recreate the Qdrant collection and index all knowledge chunks."""
        if not chunks:
            raise ValueError("Cannot index an empty chunk list into Qdrant.")

        vectors = self.embedder.embed_documents([c.text for c in chunks])
        dim = len(vectors[0])

        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in collections:
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )

        points: list[PointStruct] = []
        for chunk, vec in zip(chunks, vectors):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            payload: dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "doc_type": chunk.doc_type,
                "title": chunk.title,
                "service": chunk.service,
                "severity": chunk.severity,
                "incident_type": chunk.incident_type,
                "doc_date": chunk.doc_date,
                "doc_date_int": chunk.doc_date_int,
                "root_cause_key": chunk.root_cause_key,
                "source": chunk.source,
                "text": chunk.text,
                "content_hash": chunk.content_hash,
                "remediation_steps": chunk.remediation_steps,
                "risk_level": chunk.risk_level,
            }
            points.append(PointStruct(id=point_id, vector=vec, payload=payload))

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    @staticmethod
    def _build_filter(
        service: str | None = None,
        severity: str | None = None,
        doc_type: str | None = None,
        incident_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> Filter | None:
        must: list[FieldCondition] = []
        if service:
            must.append(FieldCondition(key="service", match=MatchValue(value=service)))
        if severity:
            must.append(FieldCondition(key="severity", match=MatchValue(value=severity)))
        if doc_type:
            must.append(FieldCondition(key="doc_type", match=MatchValue(value=doc_type)))
        if incident_type:
            must.append(
                FieldCondition(key="incident_type", match=MatchValue(value=incident_type))
            )
        gte_val = date_str_to_int(date_from)
        lte_val = date_str_to_int(date_to)
        if gte_val is not None or lte_val is not None:
            must.append(
                FieldCondition(
                    key="doc_date_int",
                    range=Range(gte=gte_val, lte=lte_val),
                )
            )
        return Filter(must=must) if must else None

    def search_dense(
        self,
        query: str,
        limit: int = 10,
        service: str | None = None,
        severity: str | None = None,
        doc_type: str | None = None,
        incident_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Run dense vector search against Qdrant with optional metadata filters."""
        query_vec = self.embedder.embed_query(query)
        q_filter = self._build_filter(
            service=service,
            severity=severity,
            doc_type=doc_type,
            incident_type=incident_type,
            date_from=date_from,
            date_to=date_to,
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=q_filter,
            limit=limit,
            with_payload=True,
        )
        results: list[tuple[dict[str, Any], float]] = []
        for point in response.points:
            if point.payload is not None:
                results.append((dict(point.payload), float(point.score)))
        return results
