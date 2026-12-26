"""Contextual document ingestion, chunking, and deduplication for SentinelAI RAG."""

from __future__ import annotations

import hashlib
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_knowledge_documents
from sentinelai.schemas import DocType, KnowledgeDocument, Severity


class DocumentChunk(BaseModel):
    """Chunked knowledge document with contextual header and full metadata."""

    chunk_id: str
    doc_id: str
    doc_type: DocType
    title: str
    service: str
    severity: Severity
    incident_type: str = "general"
    doc_date: str = "2026-10-01"
    doc_date_int: int = 20261001
    root_cause_key: str
    source: str
    text: str
    content_hash: str = ""
    remediation_steps: list[str]
    risk_level: str


def date_str_to_int(date_str: str | None) -> int | None:
    """Convert 'YYYY-MM-DD' into integer YYYYMMDD for Qdrant range filtering."""
    if not date_str:
        return None
    digits = re.sub(r"[^0-9]", "", date_str)[:8]
    if len(digits) == 8:
        return int(digits)
    return None


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def deduplicate_chunks(
    chunks: list[DocumentChunk],
    jaccard_threshold: float = 0.92,
) -> tuple[list[DocumentChunk], int]:
    """Remove exact-hash and near-duplicate chunks during ingestion."""
    kept: list[DocumentChunk] = []
    seen_hashes: set[str] = set()
    kept_tokens: list[set[str]] = []
    removed = 0

    for ch in chunks:
        if ch.content_hash in seen_hashes:
            removed += 1
            continue
        toks = _token_set(ch.text)
        if any(_jaccard(toks, prev) >= jaccard_threshold for prev in kept_tokens):
            removed += 1
            continue
        seen_hashes.add(ch.content_hash)
        kept_tokens.append(toks)
        kept.append(ch)
    return kept, removed


def chunk_knowledge_documents(
    docs: list[KnowledgeDocument],
    chunk_size: int = 550,
    chunk_overlap: int = 80,
    contextual: bool = True,
    deduplicate: bool = True,
) -> list[DocumentChunk]:
    """Split knowledge docs into overlapping chunks with optional contextual headers & dedup."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[DocumentChunk] = []
    for doc in docs:
        remediation_block = (
            "\nRemediation Steps:\n- " + "\n- ".join(doc.remediation_steps)
            if doc.remediation_steps
            else ""
        )
        full_text = f"{doc.content}{remediation_block}".strip()
        splits = splitter.split_text(full_text) or [full_text]
        d_int = date_str_to_int(doc.doc_date) or 20261001

        header = (
            f"[Type: {doc.doc_type} | Service: {doc.service} | "
            f"IncidentType: {doc.incident_type} | Severity: {doc.severity} | "
            f"Date: {doc.doc_date} | Title: {doc.title}]\n"
        )

        for idx, split_text in enumerate(splits):
            final_text = f"{header}{split_text}" if contextual else split_text
            content_hash = hashlib.sha256(_normalize_text(final_text).encode("utf-8")).hexdigest()[:16]
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}#chunk-{idx + 1}",
                    doc_id=doc.doc_id,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    service=doc.service,
                    severity=doc.severity,
                    incident_type=doc.incident_type,
                    doc_date=doc.doc_date,
                    doc_date_int=d_int,
                    root_cause_key=doc.root_cause_key,
                    source=doc.source,
                    text=final_text,
                    content_hash=content_hash,
                    remediation_steps=doc.remediation_steps,
                    risk_level=doc.risk_level,
                )
            )

    if deduplicate:
        chunks, _ = deduplicate_chunks(chunks)
    return chunks


def load_and_chunk_knowledge(
    settings: Settings | None = None,
    chunk_size: int = 550,
    chunk_overlap: int = 80,
) -> tuple[list[KnowledgeDocument], list[DocumentChunk]]:
    """Load knowledge documents from disk and return both docs and deduplicated contextual chunks."""
    cfg = settings or get_settings()
    docs = load_knowledge_documents(cfg, auto_seed=True)
    chunks = chunk_knowledge_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        contextual=cfg.enable_contextual_chunking,
        deduplicate=True,
    )
    return docs, chunks
