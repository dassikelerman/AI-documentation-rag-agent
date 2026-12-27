"""ממשק הצ'אט. הפעלה: python app.py"""
from __future__ import annotations

import logging

import gradio as gr
from llama_index.core.workflow import WorkflowTimeoutError

from rag_agent.conversation import respond
from rag_agent.llm import configure_llama_index

logger = logging.getLogger(__name__)

EXAMPLES = [
    "איך עובדת ההתחברות מבחינת רכיבים וקומפוננטות?",
    "האם יש במערכת הנחיית RTL?",
    "מהם ה-endpoints הקיימים במערכת?",
    "מהם ה-endpoints הקשורים ל-tickets?",
    "מהן ההחלטות הטכניות שהתקבלו בפרויקט?",
    "איך עובדת ההתחברות מבחינת המשתמש?",
]


async def chat_fn(message, history):
    try:
        return await respond(message, history)
    except (TimeoutError, WorkflowTimeoutError):
        return "⏱️ המערכת לקחה יותר מדי זמן. נסי לנסח שוב בקצרה או כהמשך ברור יותר."
    except Exception as e:
        logger.exception("Chat failed: %r", e)
        return "⚠️ אירעה שגיאה פנימית. הפרטים מופיעים בחלון שבו רצה המערכת."


def build_demo() -> gr.ChatInterface:
    demo = gr.ChatInterface(
        fn=chat_fn,
        chatbot=gr.Chatbot(rtl=True),
        textbox=gr.Textbox(rtl=True, placeholder="שאלה על תיעוד הפרויקט"),
        title="Chatbot",
        save_history=True,
        description="Ask about the project documentation",
        examples=EXAMPLES,
    )
    # השיחות נשמרות בדפדפן בלבד. כברירת מחדל Gradio מגריל מפתח ומזהה בכל הפעלה,
    # והשיחות היו נעלמות אחרי הפעלה מחדש. זה לא סוד: הוא נשלח לדפדפן בכל מקרה.
    demo.saved_conversations.storage_key = "rag_agent_conversations"
    demo.saved_conversations.secret = "rag-agent-history"
    demo.new_chat_button.value = "שיחה חדשה"
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    configure_llama_index()
    build_demo().launch()
