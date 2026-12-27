from __future__ import annotations

import json
import logging

import gradio as gr

from config import init_llamaindex_settings
from workflow_rag import project_workflow

init_llamaindex_settings()

from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.workflow import WorkflowTimeoutError

logger = logging.getLogger(__name__)


def _safe_str(v) -> str:
    if v is None:
        return ""
    return str(v).strip()


def _content_to_text(content) -> str:
    """ב-Gradio 6 התוכן הוא רשימת חלקים; בגרסאות קודמות מחרוזת."""
    if isinstance(content, list):
        return "\n".join(filter(None, (_content_to_text(part) for part in content)))
    if isinstance(content, dict):
        return _safe_str(content.get("text"))
    return _safe_str(content)


def _history_to_text(history, max_turns: int = 4) -> str:
    pairs = []
    for item in history or []:
        if isinstance(item, dict):
            pairs.append((item.get("role"), _content_to_text(item.get("content"))))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            pairs += [("user", _safe_str(item[0])), ("assistant", _safe_str(item[1]))]

    rows = []
    for role, text in pairs[-2 * max_turns:]:
        text = text.split("מקורות:")[0].strip()[:1200]
        if text:
            rows.append(f"{'User' if role == 'user' else 'Assistant'}: {text}")
    return "\n".join(rows)


def _extract_text_from_llm_response(resp) -> str:
    if resp is None:
        return ""

    message = getattr(resp, "message", None)
    if message is not None:
        content = getattr(message, "content", None)

        if isinstance(content, str) and content.strip():
            return content.strip()

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    txt = item.get("text") or item.get("content") or ""
                    if txt:
                        parts.append(str(txt))
                else:
                    txt = getattr(item, "text", None)
                    if txt:
                        parts.append(str(txt))
            joined = "\n".join([p for p in parts if p]).strip()
            if joined:
                return joined

    text = getattr(resp, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    response_text = getattr(resp, "response", None)
    if isinstance(response_text, str) and response_text.strip():
        return response_text.strip()

    return _safe_str(resp)


async def _chat_decision(message: str, history) -> dict:
    """
    ה-LLM מחליט האם:
    - reply_direct: לענות ישירות בלי RAG
    - rewrite_and_search: לנסח מחדש כהמשך שיחה ואז לשלוח ל-RAG
    - search: לשלוח ישירות ל-RAG
    """
    llm = Settings.llm
    if llm is None:
        return {
            "action": "search",
            "reply": "",
            "rewritten_query": message,
        }

    history_text = _history_to_text(history)

    system = """את/ה מסייע/ת ניתוב עבור צ'אטבוט תיעוד פרויקט.

המשימה שלך היא להחליט איך לטפל בהודעת המשתמש האחרונה.

החזר/י JSON בלבד בפורמט הבא:
{
  "action": "reply_direct" | "rewrite_and_search" | "search",
  "reply": "<טקסט תשובה ישירה אם action=reply_direct, אחרת מחרוזת ריקה>",
  "rewritten_query": "<שאילתה עצמאית וברורה ל-RAG אם action=rewrite_and_search או action=search, אחרת מחרוזת ריקה>"
}

כללים:
- בחרי "reply_direct" אם המשתמש לא מבקש חיפוש בתיעוד, אלא מגיב בשיחה רגילה.
  דוגמאות:
  - תודה
  - תודה רבה
  - מעולה
  - יופי
  - אוקיי
  - הבנתי
  - אחלה
- בחרי "rewrite_and_search" אם ההודעה תלויה בהקשר הקודם.
  דוגמאות:
  - לא בדיוק
  - לא לזה התכוונתי
  - תדייק
  - תמשיך
  - תנסה שוב
  - התכוונתי ל...
  - ומה לגבי admin?
  - תפרט על השני
- בחרי "search" אם זו כבר שאלה עצמאית וברורה על הפרויקט או התיעוד.
- אם action הוא "reply_direct", כתבי reply קצר, טבעי, ורק בעברית.
- אם action הוא "rewrite_and_search", rewritten_query חייב להיות שאלה עצמאית וברורה בעברית.
- ב-rewritten_query פתרי כינויים והפניות ("זה", "השני") לפי ההיסטוריה, ושמרי במדויק שמות טכניים, נתיבים ומונחים באנגלית.
- אם יש ספק אם מדובר בשאלה, בחרי "search" ולא "reply_direct".
- אם action הוא "search", אפשר להחזיר את ההודעה כמו שהיא או לנסח אותה מעט יותר ברור.
- אל תעני על שאלת הפרויקט עצמה בתוך השלב הזה.
- אל תכתבי שום דבר מלבד JSON תקין.
"""

    user = (
        f"היסטוריית שיחה:\n{history_text or '(ריקה)'}\n\n"
        f"הודעת המשתמש האחרונה:\n{message}\n\n"
        "החזר/י JSON בלבד."
    )

    try:
        if hasattr(llm, "achat"):
            resp = await llm.achat(
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=system),
                    ChatMessage(role=MessageRole.USER, content=user),
                ]
            )
        else:
            import asyncio
            resp = await asyncio.to_thread(
                llm.chat,
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=system),
                    ChatMessage(role=MessageRole.USER, content=user),
                ],
            )

        text = _extract_text_from_llm_response(resp)

        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last != -1 and last > first:
            text = text[first:last + 1]

        data = json.loads(text)

        action = _safe_str(data.get("action"))
        reply = _safe_str(data.get("reply"))
        rewritten_query = _safe_str(data.get("rewritten_query"))

        if action not in {"reply_direct", "rewrite_and_search", "search"}:
            return {
                "action": "search",
                "reply": "",
                "rewritten_query": message,
            }

        if action == "reply_direct" and not reply:
            reply = "בשמחה 🙂"

        # שאלה עצמאית נשלחת כלשונה, כדי שניסוח מחדש לא ישנה את משמעותה
        if action == "search" or not rewritten_query:
            rewritten_query = message

        return {
            "action": action,
            "reply": reply,
            "rewritten_query": rewritten_query,
        }

    except Exception as e:
        logger.warning("Chat decision failed, searching as-is: %r", e)
        return {
            "action": "search",
            "reply": "",
            "rewritten_query": message,
        }


async def chat_fn(message, history):
    try:
        decision = await _chat_decision(message, history)

        action = decision.get("action", "search")
        reply = _safe_str(decision.get("reply"))
        rewritten_query = _safe_str(decision.get("rewritten_query"))

        if action == "reply_direct":
            return reply or "בשמחה 🙂"

        query = rewritten_query or message
        result = await project_workflow.run(query=query)
        return str(result)

    except (TimeoutError, WorkflowTimeoutError):
        return "⏱️ המערכת לקחה יותר מדי זמן. נסי לנסח שוב בקצרה או כהמשך ברור יותר."

    except Exception as e:
        logger.exception("Chat failed: %r", e)
        return "⚠️ אירעה שגיאה פנימית. הפרטים מופיעים בחלון שבו רצה המערכת."


demo = gr.ChatInterface(
    fn=chat_fn,
    chatbot=gr.Chatbot(rtl=True),
    textbox=gr.Textbox(rtl=True, placeholder="שאלה על תיעוד הפרויקט"),
    title="Chatbot",
    save_history=True,
    description="Ask about the project documentation",
    examples=[
        "איך עובדת ההתחברות מבחינת רכיבים וקומפוננטות?",
        "האם יש במערכת הנחיית RTL?",
        "מהם ה-endpoints הקיימים במערכת?",
        "מהם ה-endpoints הקשורים ל-tickets?",
        "מהן ההחלטות הטכניות שהתקבלו בפרויקט?",
        "איך עובדת ההתחברות מבחינת המשתמש?",
    ],
)

# השיחות נשמרות בדפדפן בלבד. כברירת מחדל Gradio מגריל מפתח ומזהה בכל הפעלה,
# והשיחות היו נעלמות אחרי הפעלה מחדש. זה לא סוד: הוא נשלח לדפדפן בכל מקרה.
demo.saved_conversations.storage_key = "rag_agent_conversations"
demo.saved_conversations.secret = "rag-agent-history"
demo.new_chat_button.value = "שיחה חדשה"


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    demo.launch()
