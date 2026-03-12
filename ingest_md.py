from __future__ import annotations

import os
import re
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple, Optional

from dotenv import load_dotenv
from pinecone import Pinecone

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.cohere import CohereEmbedding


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

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    # Which folders to scan (edit defaults to your project paths)
    # You can also pass folders via env var MD_ROOTS separated by ;
    md_roots: str = os.getenv("MD_ROOTS", "")

    # Optional: only include these extensions
    exts: Tuple[str, ...] = (".md",)


CFG = IngestConfig()


# =========================
# Helpers
# =========================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iso_mtime(path: Path) -> str:
    ts = path.stat().st_mtime
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def guess_tool_from_path(p: Path) -> str:
    """
    "tool" = איזה כלי יצר/שמר את הקובץ.
    אנחנו מנחשים לפי שמות תיקיות נפוצות.
    אם תרצי, אפשר לעדכן את החוקים פה בקלות.
    """
    lowered_parts = [part.lower() for part in p.parts]

    # Cursor
    if ".cursor" in lowered_parts or "cursor" in lowered_parts:
        return "cursor"

    # Claude Code
    if ".claude" in lowered_parts or "claude" in lowered_parts:
        return "claude_code"

    # Kiro
    if ".kiro" in lowered_parts or "kiro" in lowered_parts:
        return "kiro"

    # WindSurf (NEW)
    if ".windsurf" in lowered_parts or "windsurf" in lowered_parts:
        return "windsurf"

    return "unknown_tool"


def extract_first_heading(md_text: str) -> str:
    """
    כותרת ראשונה (# ...) אם קיימת — עוזר מאוד לשלב ג' ולניווט.
    """
    m = re.search(r"^\s*#\s+(.+)\s*$", md_text, flags=re.MULTILINE)
    return (m.group(1).strip() if m else "")


def find_md_files(roots: Iterable[Path], exts: Tuple[str, ...]) -> List[Path]:
    out: List[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                out.append(p)
    return out


def read_text_file(path: Path) -> str:
    # utf-8 is common for md. errors="replace" prevents crashes.
    return path.read_text(encoding="utf-8", errors="replace")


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
def build_documents(md_paths: List[Path]) -> List[Document]:
    docs: List[Document] = []
    for p in md_paths:
        text = read_text_file(p).strip()
        if not text:
            continue

        tool = guess_tool_from_path(p)
        file_hash = sha256_file(p)
        heading = extract_first_heading(text)

        docs.append(
            Document(
                text=text,
                metadata={
                    "tool": tool,
                    "file_path": str(p.resolve()),
                    "file_name": p.name,
                    "last_modified": iso_mtime(p),
                    "file_hash": f"sha256:{file_hash}",
                    "heading": heading,
                    "ext": p.suffix.lower(),
                },
                # doc_id helps keep references stable (good practice)
                doc_id=str(p.resolve()),
            )
        )
    return docs


def chunk_documents(docs: List[Document]) -> List:
    splitter = SentenceSplitter(
        chunk_size=CFG.chunk_size,
        chunk_overlap=CFG.chunk_overlap,
    )
    nodes = splitter.get_nodes_from_documents(docs)

    # Give each node a stable ID so reruns do upsert instead of duplicates.
    # ID = file_hash + chunk_index (per file)
    per_file_counter = {}
    for n in nodes:
        md = n.metadata or {}
        file_hash = md.get("file_hash", "sha256:unknown")
        per_file_counter.setdefault(file_hash, 0)
        idx = per_file_counter[file_hash]
        per_file_counter[file_hash] += 1

        # LlamaIndex node id field is id_ (stable across versions)
        n.id_ = f"{file_hash}::chunk::{idx}"

        # keep chunk_index for later debug / extraction
        n.metadata["chunk_index"] = idx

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


def parse_roots() -> List[Path]:
    # roots can be passed via env MD_ROOTS: "C:\proj\.cursor;C:\proj\.claude"
    if CFG.md_roots.strip():
        parts = [p.strip() for p in CFG.md_roots.split(";") if p.strip()]
        return [Path(p) for p in parts]

    # Default guess (edit these to your actual project folders)
    # If you don't want defaults: set MD_ROOTS in .env.
    return [
        Path(".cursor"),
        Path(".claude"),
        Path(".kiro"),
        Path(".windsurf"),
        Path("."),  # fallback: scan current repo
    ]


def main() -> None:
    roots = parse_roots()
    print("🔎 Scanning roots:")
    for r in roots:
        print(" -", r)

    md_files = find_md_files(roots, CFG.exts)
    print(f"\n📄 Found {len(md_files)} markdown files")

    init_embedder()
    vector_store = get_vector_store()

    docs = build_documents(md_files)
    print(f"📦 Loaded {len(docs)} documents (non-empty)")

    nodes = chunk_documents(docs)
    print(f"✂️  Created {len(nodes)} chunks")

    indexed = index_nodes_with_vectorstoreindex(nodes, vector_store)

    ns = CFG.pinecone_namespace or "(default)"
    print(f"✅ Indexed {indexed} nodes into Pinecone index '{CFG.pinecone_index_name}' namespace '{ns}'")


if __name__ == "__main__":
    main()
