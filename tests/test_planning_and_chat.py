import asyncio

import app
from rag_agent.conversation import decide, history_to_text
from rag_agent.models import ChatAction, Intent, ItemKind, Route
from rag_agent.planning.planner import keyword_plan, parse_plan
from rag_agent.planning.router import decide_route


def test_invalid_plan_values_get_defaults():
    plan = parse_plan({"kind": "typo", "intent": 7, "retrieval_mode": "nonsense", "entities": None}, "שאלה")
    assert (plan.kind, plan.intent, plan.route, plan.terms) == (None, Intent.FIND_RELEVANT, None, ())


def test_llamaindex_router_picks_the_route(fake_llm):
    fake_llm.replies[:] = ['[{"choice": 3, "reason": "both"}]']
    assert asyncio.run(decide_route("שאלה")) is Route.HYBRID


def test_router_falls_back_to_keywords(fake_llm):
    assert asyncio.run(decide_route("מהם ה-endpoints?")) is Route.STRUCTURED


def test_keyword_plan():
    plan = keyword_plan("אילו החלטות התקבלו בשבוע האחרון?")
    assert (plan.kind, plan.intent, plan.time_days) == (ItemKind.DECISIONS, Intent.TIME_FILTERED_LIST, 7)


def test_history_formats():
    parts = [{"type": "text", "text": "מה עושה AuthGuard?"}]
    messages = [{"role": "user", "content": parts}, {"role": "assistant", "content": "בודק חיבור"}]
    expected = "User: מה עושה AuthGuard?\nAssistant: בודק חיבור"
    assert history_to_text(messages) == expected
    assert history_to_text([("מה עושה AuthGuard?", "בודק חיבור")]) == expected


def test_chat_decisions(fake_llm):
    def run(reply):
        fake_llm.replies[:] = [reply]
        decision = asyncio.run(decide("הודעה", []))
        return decision.action, decision.text

    assert run('{"action": "reply_direct", "reply": "בשמחה"}') == (ChatAction.REPLY_DIRECT, "בשמחה")
    rewrite = '{"action": "rewrite_and_search", "rewritten_query": "שאלה מלאה"}'
    assert run(rewrite) == (ChatAction.REWRITE_AND_SEARCH, "שאלה מלאה")
    assert run('{"action": "search", "rewritten_query": "אחר"}') == (ChatAction.SEARCH, "הודעה")
    assert run("לא JSON") == (ChatAction.SEARCH, "הודעה")


def test_chat_keeps_conversations_between_runs():
    demo = app.build_demo()
    assert demo.save_history
    assert demo.saved_conversations.storage_key == "rag_agent_conversations"
