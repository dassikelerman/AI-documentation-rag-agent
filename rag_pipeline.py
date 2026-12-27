from __future__ import annotations

import os
from dotenv import load_dotenv
from pinecone import Pinecone

from config import init_llamaindex_settings

init_llamaindex_settings()

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from llama_index.vector_stores.pinecone import PineconeVectorStore

from doc_search import find_md_files
from ingest_md import content_hash


load_dotenv()

_INDEX: VectorStoreIndex | None = None


def _require_env(name: str) -> str:
    val = (os.getenv(name) or "").strip()
    if not val:
        raise RuntimeError(f"Missing {name} in .env / environment")
    return val


def _get_vector_store() -> PineconeVectorStore:
    pinecone_key = _require_env("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME", "support-desk-rag")
    namespace = os.getenv("PINECONE_NAMESPACE") or None

    pc = Pinecone(api_key=pinecone_key)
    desc = pc.describe_index(index_name)
    host = getattr(desc, "host", None) or (desc.get("host") if isinstance(desc, dict) else None)

    if host:
        pinecone_index = pc.Index(host=host)
    else:
        pinecone_index = pc.Index(index_name)

    return PineconeVectorStore(
        pinecone_index=pinecone_index,
        namespace=namespace,
    )


def get_index() -> VectorStoreIndex:
    global _INDEX
    if _INDEX is not None:
        return _INDEX

    vector_store = _get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    _INDEX = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
    )
    return _INDEX


def retrieve_sections(query: str, top_k: int = 8):
    """חיפוש וקטורי, רק בקטעים ששייכים לגרסה הנוכחית של המסמכים.

    קטעים ישנים שנשארו ב-Pinecone (גרסה קודמת, README, כפילויות) מסוננים.
    """
    hashes = [content_hash(p) for p in find_md_files()]
    if not hashes:
        return []
    filters = MetadataFilters(
        filters=[MetadataFilter(key="content_hash", value=hashes, operator=FilterOperator.IN)]
    )
    retriever = get_index().as_retriever(similarity_top_k=max(1, int(top_k)), filters=filters)
    return retriever.retrieve(query)
