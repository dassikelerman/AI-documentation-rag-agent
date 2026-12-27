import asyncio

import pytest

from rag_agent.answering import strip_model_sources
from rag_agent.prompts import NOT_FOUND
from rag_agent.workflow import ask as ask_agent

PLAN = '{"kind": "%s", "intent": "%s", "retrieval_mode": "%s"}'
SEMANTIC = PLAN % ("auto", "fact_lookup", "semantic")


@pytest.fixture
def ask(fake_llm):
    def run(question, *replies):
        fake_llm.replies[:] = replies
        return asyncio.run(ask_agent(question))

    return run


def test_answer_has_no_role_prefix_and_lists_sources(ask):
    out = ask("מה עושה RoleGuard?", SEMANTIC, "בודק תפקיד")
    assert out.startswith("בודק תפקיד")
    assert "- .claude/claude_capabilities.md — " in out


def test_structured_route_also_gets_document_text(ask, fake_llm):
    ask("האם agent יכול למחוק טיקט?", PLAN % ("rules", "fact_lookup", "structured"), "לא")
    assert "מחיקת טיקט" in fake_llm.calls[-1][1].content


@pytest.mark.parametrize("route, has_items", [("structured", True), ("hybrid", True), ("semantic", False)])
def test_every_route_answers(ask, fake_llm, route, has_items):
    assert ask("מהם ה-endpoints?", PLAN % ("endpoints", "list", route), "רשימה").startswith("רשימה")
    assert ("=== רשימת עזר ===\nאין" not in fake_llm.calls[-1][1].content) == has_items


def test_refusal_triggers_one_wider_search(ask, fake_llm):
    out = ask("שאלה על טיקט", SEMANTIC, NOT_FOUND, "נמצא")
    assert out.startswith("נמצא")
    assert len(fake_llm.calls[-1][1].content) > len(fake_llm.calls[-2][1].content)
    out = ask("שאלה על טיקט", SEMANTIC, NOT_FOUND, NOT_FOUND)
    assert NOT_FOUND in out and "מקורות" not in out


def test_llm_failure_is_reported(ask):
    assert "לא זמין" in ask("מהם ה-endpoints?")


def test_rate_limit_recovers_or_is_named(ask):
    class TooManyRequestsError(Exception):
        pass

    limit = TooManyRequestsError()
    assert ask("מה עושה RoleGuard?", SEMANTIC, limit, limit, "הצליח").startswith("הצליח")
    assert "מגבלת הקצב" in ask("מה עושה RoleGuard?", SEMANTIC, limit, limit, limit)


def test_question_without_any_match_is_not_found(ask):
    assert NOT_FOUND in ask("xyzzy", SEMANTIC)


def test_empty_question(ask):
    assert "כתוב שאלה" in ask("  ")


def test_sources_written_by_the_model_are_removed():
    strip = strip_model_sources
    assert strip("כן.\n\n**מקורות:**\n- [a.md | x]\n- b\n\n**הערה:** חשוב") == "כן.\n\n**הערה:** חשוב"
    assert strip("כן.\n\n**מקור**: a.md") == "כן."
    assert strip("- מקור האמת הוא localStorage\n- שני") == "- מקור האמת הוא localStorage\n- שני"
