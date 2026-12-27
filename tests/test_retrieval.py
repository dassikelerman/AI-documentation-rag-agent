import os
import subprocess
import sys

from rag_agent.models import ItemKind
from rag_agent.retrieval.markdown import find_md_files, split_markdown
from rag_agent.retrieval.structured_store import get_store
from rag_agent.retrieval.vector_store import build_nodes
from rag_agent.settings import ROOT


def test_time_filter():
    assert get_store().query(ItemKind.DECISIONS)
    assert get_store().query(ItemKind.DECISIONS, time_days=1) == []


def test_sections_and_ingest_have_no_duplicates():
    sections = split_markdown("# T\n## A\nx\n```\n## not a heading\n```\n## B\ny")
    assert [s.heading for s in sections] == ["A", "B"]
    nodes = build_nodes(find_md_files())
    assert len({n.id_ for n in nodes}) == len({n.text for n in nodes}) == len(nodes) > 0
    assert not any("README" in n.metadata["file_name"] for n in nodes)


def test_works_from_any_directory(tmp_path):
    code = (
        "from rag_agent.retrieval.markdown import load_sections;"
        "from rag_agent.retrieval.structured_store import get_store;"
        "get_store(); print({s.file for s in load_sections()})"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True,
    )
    assert "'.claude/claude_capabilities.md'" in run.stdout, run.stderr
