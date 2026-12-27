"""הבנת הודעה בצ'אט: שאלה, שאלת המשך, או תגובה כמו "תודה"."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Tuple

from rag_agent.llm import chat_messages, complete, parse_json
from rag_agent.models import ChatAction
from rag_agent.prompts import CHAT_SYSTEM, CHAT_USER
from rag_agent.settings import settings
from rag_agent.text_utils import safe_str
from rag_agent.workflow import ask

logger = logging.getLogger(__name__)

DEFAULT_REPLY = "בשמחה 🙂"


@dataclass(frozen=True)
class ChatDecision:
    action: ChatAction
    text: str  # התשובה עצמה ב-REPLY_DIRECT, ואחרת השאלה לחיפוש


def _content_to_text(content: Any) -> str:
    """ב-Gradio 6 התוכן הוא רשימת חלקים; בגרסאות קודמות מחרוזת."""
    if isinstance(content, list):
        return "\n".join(filter(None, (_content_to_text(part) for part in content)))
    if isinstance(content, dict):
        return safe_str(content.get("text"))
    return safe_str(content)


def history_to_text(history: Any) -> str:
    pairs: List[Tuple[str, str]] = []
    for item in history or []:
        if isinstance(item, dict):
            pairs.append((item.get("role"), _content_to_text(item.get("content"))))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pairs += [("user", safe_str(item[0])), ("assistant", safe_str(item[1]))]

    rows = []
    for role, text in pairs[-2 * settings.history_turns:]:
        text = text.split("מקורות:")[0].strip()[:settings.history_message_chars]
        if text:
            rows.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")
    return "\n".join(rows)


async def decide(message: str, history: Any) -> ChatDecision:
    user = CHAT_USER.format(history=history_to_text(history) or "(ריקה)", message=message)
    try:
        data = parse_json(await complete(chat_messages(CHAT_SYSTEM, user), timeout=settings.planner_timeout))
        action = ChatAction(safe_str(data.get("action")))
    except Exception as e:
        logger.warning("Chat decision failed, searching as-is: %r", e)
        return ChatDecision(ChatAction.SEARCH, message)

    if action is ChatAction.REPLY_DIRECT:
        return ChatDecision(action, safe_str(data.get("reply")) or DEFAULT_REPLY)
    if action is ChatAction.REWRITE_AND_SEARCH:
        return ChatDecision(action, safe_str(data.get("rewritten_query")) or message)
    # שאלה עצמאית נשלחת כלשונה, כדי שניסוח מחדש לא ישנה את משמעותה
    return ChatDecision(action, message)


async def respond(message: str, history: Any) -> str:
    decision = await decide(message, history)
    if decision.action is ChatAction.REPLY_DIRECT:
        return decision.text
    return await ask(decision.text)
