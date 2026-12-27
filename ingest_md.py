from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from pinecone import Pinecone

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.cohere import CohereEmbedding

from doc_search import find_md_files, load_sections


# =========================
# Config
# =========================
load_dotenv()


@dataclass(frozen=True)
class IngestConfig:
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "support-desk-rag")
    pinecone_namespace: Optional[str] = os.getenv("PINECONE_NAMESPACE") or None

    embed_model_name: str = os.getenv("COHERE_EMBED_MODEL", "embed-multilingual-v3.0")


CFG = IngestConfig()


# =========================
# Helpers
# =========================
def content_hash(path: Path) -> str:
    """hash של תוכן המסמך, זהה בכל מערכת הפעלה (בלי תלות ב-CRLF/LF)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iso_mtime(path: Path) -> str:
    ts = path.stat().st_mtime
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


# =========================
# Pinecone / LlamaIndex setup
# =========================
def init_embedder() -> None:
    if not CFG.cohere_api_key:
        raise RuntimeError("Missing COHERE_API_KEY in environment (.env).")
    Settings.embed_model = CohereEmbedding(
        api_key=CFG.cohere_api_key,
        model_name=CFG.embed_model_name,
    )


def get_vector_store() -> PineconeVectorStore:
    if not CFG.pinecone_api_key:
        raise RuntimeError("Missing PINECONE_API_KEY in environment (.env).")

    pc = Pinecone(api_key=CFG.pinecone_api_key)
    desc = pc.describe_index(CFG.pinecone_index_name)
    host = getattr(desc, "host", None) or desc.get("host")
    pinecone_index = pc.Index(host=host)

    # NOTE: namespace is optional; if you set PINECONE_NAMESPACE, it'll isolate runs.
    return PineconeVectorStore(pinecone_index=pinecone_index, namespace=CFG.pinecone_namespace)


# =========================
# Ingestion
# =========================
def build_nodes(md_paths: List[Path]) -> List[TextNode]:
    """node לכל סעיף במסמך. ה-ID קבוע, כך שהרצה חוזרת מעדכנת ולא משכפלת."""
    nodes: List[TextNode] = []
    for p in md_paths:
        doc_hash = content_hash(p)
        for section in load_sections([p]):
            metadata = {
                "tool": section.tool,
                "file_path": section.file,
                "file_name": p.name,
                "last_modified": iso_mtime(p),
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


def index_nodes_with_vectorstoreindex(nodes: List, vector_store: PineconeVectorStore) -> int:
    """
    ✅ "לפי סעיף" - אינדוקס רשמי דרך VectorStoreIndex (ולא add ידני ל-VectorStore).
    VectorStoreIndex ידאג ל:
      - Embeddings (לפי Settings.embed_model)
      - Upsert ל-Pinecone דרך ה-VectorStore
    """
    if not nodes:
        return 0

    if Settings.embed_model is None:
        raise RuntimeError("Settings.embed_model is not set. Did you call init_embedder()?")

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Create an empty index, then insert nodes.
    # This pattern works well across LlamaIndex versions.
    index = VectorStoreIndex([], storage_context=storage_context)
    index.insert_nodes(nodes)

    return len(nodes)


def main() -> None:
    md_files = find_md_files()
    print(f"📄 Found {len(md_files)} markdown files")
    for p in md_files:
        print(" -", p)

    init_embedder()
    vector_store = get_vector_store()

    nodes = build_nodes(md_files)
    print(f"✂️  Created {len(nodes)} sections")

    indexed = index_nodes_with_vectorstoreindex(nodes, vector_store)

    ns = CFG.pinecone_namespace or "(default)"
    print(f"✅ Indexed {indexed} nodes into Pinecone index '{CFG.pinecone_index_name}' namespace '{ns}'")


if __name__ == "__main__":
    main()
