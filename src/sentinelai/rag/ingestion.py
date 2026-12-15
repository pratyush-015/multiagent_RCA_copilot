"""Document ingestion and chunking for SentinelAI RAG."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel

from sentinelai.config import Settings, get_settings
from sentinelai.data.generators import load_knowledge_documents
from sentinelai.schemas import DocType, KnowledgeDocument, Severity


class DocumentChunk(BaseModel):
    """Chunked knowledge document with full metadata for hybrid retrieval."""

    chunk_id: str
    doc_id: str
    doc_type: DocType
    title: str
    service: str
    severity: Severity
    root_cause_key: str
    source: str
    text: str
    remediation_steps: list[str]
    risk_level: str


def chunk_knowledge_documents(
    docs: list[KnowledgeDocument],
    chunk_size: int = 550,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    """Split knowledge documents into overlapping chunks preserving source attribution."""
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
        for idx, text in enumerate(splits):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}#chunk-{idx + 1}",
                    doc_id=doc.doc_id,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    service=doc.service,
                    severity=doc.severity,
                    root_cause_key=doc.root_cause_key,
                    source=doc.source,
                    text=text,
                    remediation_steps=doc.remediation_steps,
                    risk_level=doc.risk_level,
                )
            )
    return chunks


def load_and_chunk_knowledge(
    settings: Settings | None = None,
    chunk_size: int = 550,
    chunk_overlap: int = 80,
) -> tuple[list[KnowledgeDocument], list[DocumentChunk]]:
    """Load knowledge documents from disk and return both docs and chunks."""
    cfg = settings or get_settings()
    docs = load_knowledge_documents(cfg, auto_seed=True)
    chunks = chunk_knowledge_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return docs, chunks
