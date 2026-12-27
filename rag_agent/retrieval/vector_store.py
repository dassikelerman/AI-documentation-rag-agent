"""Pinecone דרך LlamaIndex: שמירת הסעיפים וחיפוש לפי משמעות."""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import List

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

from rag_agent.models import RetrievedDoc
from rag_agent.retrieval.markdown import content_hash, find_md_files, load_sections
from rag_agent.settings import require_env, settings
from rag_agent.text_utils import safe_str


def _connect() -> PineconeVectorStore:
    client = Pinecone(api_key=require_env("PINECONE_API_KEY"))
    host = client.describe_index(settings.pinecone_index).host
    return PineconeVectorStore(
        pinecone_index=client.Index(host=host), namespace=settings.pinecone_namespace
    )


def build_nodes(paths: List[Path]) -> List[TextNode]:
    """node לכל סעיף במסמך. ה-ID קבוע, כך שהרצה חוזרת מעדכנת ולא משכפלת."""
    nodes: List[TextNode] = []
    for path in paths:
        doc_hash = content_hash(path)
        modified = datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
        for section in load_sections([path]):
            metadata = {
                "tool": section.tool,
                "file_path": section.file,
                "file_name": path.name,
                "last_modified": modified,
                "content_hash": doc_hash,
                "heading": section.heading,
                "chunk_index": section.index,
            }
            nodes.append(
                TextNode(
                    id_=f"{doc_hash}::section::{section.index}",
                    text=section.content,
                    metadata=metadata,
                    # הכותרות כבר בתוך הטקסט; נתיבים ו-hash רק מוסיפים רעש ל-embedding
                    excluded_embed_metadata_keys=list(metadata),
                    excluded_llm_metadata_keys=list(metadata),
                )
            )
    return nodes


def index_nodes(nodes: List[TextNode]) -> None:
    """LlamaIndex מחשב embedding לכל node ושומר אותו ב-Pinecone."""
    storage_context = StorageContext.from_defaults(vector_store=_connect())
    VectorStoreIndex([], storage_context=storage_context).insert_nodes(nodes)


@lru_cache(maxsize=1)
def _get_index() -> VectorStoreIndex:
    return VectorStoreIndex.from_vector_store(vector_store=_connect())


def search_vectors(query: str, top_k: int) -> List[RetrievedDoc]:
    """חיפוש רק בקטעים ששייכים לגרסה הנוכחית של המסמכים.

    קטעים ישנים שנשארו ב-Pinecone (גרסה קודמת, README, כפילויות) מסוננים.
    """
    hashes = [content_hash(p) for p in find_md_files()]
    if not hashes:
        return []
    filters = MetadataFilters(
        filters=[MetadataFilter(key="content_hash", value=hashes, operator=FilterOperator.IN)]
    )
    retriever = _get_index().as_retriever(similarity_top_k=top_k, filters=filters)
    return [
        RetrievedDoc(
            text=hit.node.get_content(),
            file=safe_str(hit.node.metadata.get("file_path")),
            heading=safe_str(hit.node.metadata.get("heading")),
        )
        for hit in retriever.retrieve(query)
    ]
