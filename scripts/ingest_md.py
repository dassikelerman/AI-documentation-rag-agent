"""שומר את סעיפי התיעוד ב-Pinecone. מריצים פעם ראשונה, ובכל פעם שהתיעוד משתנה.

python scripts/ingest_md.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag_agent.llm import configure_llama_index
from rag_agent.retrieval.markdown import display_path, find_md_files
from rag_agent.retrieval.vector_store import build_nodes, index_nodes
from rag_agent.settings import settings


def main() -> None:
    paths = find_md_files()
    print(f"📄 Found {len(paths)} markdown files")
    for path in paths:
        print(" -", display_path(path))

    nodes = build_nodes(paths)
    if not nodes:
        raise SystemExit("❌ לא נמצאו סעיפים לשמירה. בדקו את MD_ROOTS ב-.env")

    configure_llama_index()
    index_nodes(nodes)
    print(f"✅ Indexed {len(nodes)} sections into Pinecone index '{settings.pinecone_index}'")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
