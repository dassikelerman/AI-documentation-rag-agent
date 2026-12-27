"""בדיקות ללא רשת: המודל ו-Pinecone מדומים."""
import asyncio
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["COHERE_API_KEY"] = "offline"
os.environ["PINECONE_API_KEY"] = "offline"

from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, ChatResponse, LLMMetadata
from llama_index.core.llms.mock import MockLLM

import app
import extract_structured_llamaindex as extract
import ingest_md
import li_router
import structured_query
import workflow_rag as w
from doc_search import find_md_files, split_markdown
from structured_store import StructuredStore


class FakeLLM(MockLLM):
    @property
    def metadata(self):
        return LLMMetadata(is_chat_model=True)

    async def achat(self, messages, **kwargs):
        CALLS.append(messages)
        reply = REPLIES.pop(0) if REPLIES else RuntimeError("down")
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(message=ChatMessage(role="assistant", content=reply))


CALLS, REPLIES = [], []


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    CALLS.clear()
    REPLIES.clear()
    monkeypatch.setattr(Settings, "_llm", FakeLLM())

    def no_vectors(*_):
        raise RuntimeError("offline")

    monkeypatch.setattr(w, "_vector_docs", no_vectors)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(w.asyncio, "sleep", lambda s: real_sleep(0))


def ask(query, *replies):
    REPLIES[:] = replies

    async def run():
        return await w.ProjectWorkflow(timeout=20).run(query=query)

    return str(asyncio.run(run()))


PLAN = '{"kind": "%s", "intent": "%s", "retrieval_mode": "%s"}'


def test_answer_has_no_role_prefix_and_lists_sources():
    out = ask("מה עושה RoleGuard?", PLAN % ("auto", "fact_lookup", "semantic"), "בודק תפקיד")
    assert out.startswith("בודק תפקיד")
    assert "claude_capabilities.md" in out


def test_structured_route_also_gets_document_text():
    ask("האם agent יכול למחוק טיקט?", PLAN % ("rules", "fact_lookup", "structured"), "לא")
    assert "מחיקת טיקט" in CALLS[-1][1].content


def test_refusal_triggers_one_wider_search():
    out = ask("שאלה על טיקט", PLAN % ("auto", "fact_lookup", "semantic"), w.NOT_FOUND, "נמצא")
    assert out.startswith("נמצא")
    assert len(CALLS[-1][1].content) > len(CALLS[-2][1].content)
    out = ask("שאלה על טיקט", PLAN % ("auto", "fact_lookup", "semantic"), w.NOT_FOUND, w.NOT_FOUND)
    assert w.NOT_FOUND in out and "מקורות" not in out


def test_llm_failure_is_reported():
    assert "לא זמין" in ask("מהם ה-endpoints?")


def test_rate_limit_recovers_or_is_named():
    class TooManyRequestsError(Exception):
        pass

    plan = PLAN % ("auto", "fact_lookup", "semantic")
    limit = TooManyRequestsError()
    assert ask("מה עושה RoleGuard?", plan, limit, limit, "הצליח").startswith("הצליח")
    assert "מגבלת הקצב" in ask("מה עושה RoleGuard?", plan, limit, limit, limit)


def test_sources_written_by_the_model_are_removed():
    strip = w.strip_model_sources
    assert strip("כן.\n\n**מקורות:**\n- [a.md | x]\n- b\n\n**הערה:** חשוב") == "כן.\n\n**הערה:** חשוב"
    assert strip("כן.\n\n**מקור**: a.md") == "כן."
    assert strip("- מקור האמת הוא localStorage\n- שני") == "- מקור האמת הוא localStorage\n- שני"


def test_question_without_any_match_is_not_found():
    assert w.NOT_FOUND in ask("xyzzy", PLAN % ("auto", "fact_lookup", "semantic"))


def test_invalid_mode_falls_to_llamaindex_router():
    raw = {"kind": "auto", "retrieval_mode": "nonsense", "entities": None}
    assert structured_query._normalize_plan(raw, "שאלה").retrieval_mode == ""
    REPLIES[:] = ['[{"choice": 3, "reason": "both"}]']
    decider = li_router.LlamaIndexRouteDecider()
    assert asyncio.run(decider.decide("שאלה")).route == "hybrid"


def test_history_formats():
    parts = [{"type": "text", "text": "מה עושה AuthGuard?"}]
    messages = [{"role": "user", "content": parts}, {"role": "assistant", "content": "בודק חיבור"}]
    expected = "User: מה עושה AuthGuard?\nAssistant: בודק חיבור"
    assert app._history_to_text(messages) == expected
    assert app._history_to_text([("מה עושה AuthGuard?", "בודק חיבור")]) == expected


def test_time_filter():
    store = StructuredStore.load("extracted_items.json")
    assert store.query(kind="decisions")
    assert store.query(kind="decisions", time_days=1) == []


def test_endpoints_with_same_path_are_kept():
    text = "### statuses\n| `get` | GET | `/statuses` |\n| `add` | POST | `/statuses` |\n- `GET /x/:id` - a\n- `GET /x/:xId` - b"
    found = extract.inject_endpoints_from_text(text, "t", "f", "s")
    merged = extract.merge_chunk_results([{"endpoints": found}])["endpoints"]
    assert [(e["method"], e["path"]) for e in merged] == [("GET", "/statuses"), ("POST", "/statuses"), ("GET", "/x/:id")]


def test_page_routes_and_invented_components_are_dropped():
    items = {
        "endpoints": [{"method": "GET", "path": "/login"}, {"method": "GET", "path": "/users"}],
        "components": [{"name": "Header.tsx"}, {"name": "TicketForm"}],
    }
    out = extract.drop_ungrounded(items, {"f": "/login → LoginPage\n`GET /users`\nHeader.tsx"})
    assert [e["path"] for e in out["endpoints"]] == ["/users"]
    assert [c["name"] for c in out["components"]] == ["Header"]


def test_sections_and_ingest_have_no_duplicates():
    sections = split_markdown("# T\n## A\nx\n```\n## not a heading\n```\n## B\ny")
    assert [s.heading for s in sections] == ["A", "B"]
    nodes = ingest_md.build_nodes(find_md_files())
    assert len({n.id_ for n in nodes}) == len({n.text for n in nodes}) == len(nodes)
    assert not any("README" in n.metadata["file_name"] for n in nodes)
