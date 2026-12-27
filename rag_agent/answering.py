"""הרכבת ההודעה למודל, וניקוי התשובה שחזרה ממנו."""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Callable, Dict, List

from llama_index.core.llms import ChatMessage

from rag_agent.llm import chat_messages
from rag_agent.models import ItemKind, QueryPlan, RetrievedDoc, StructuredItem
from rag_agent.prompts import ANSWER_SYSTEM, ANSWER_USER, NOT_FOUND, TIME_WINDOW_NOTE
from rag_agent.settings import settings
from rag_agent.text_utils import safe_str

# ---------- עיצוב המידע ----------


def _join(*parts: str) -> str:
    return " | ".join(p for p in parts if p)


def _labeled(label: str, value: Any) -> str:
    text = safe_str(value)
    return f"{label}{text}" if text else ""


def _with_details(text: str, details: str) -> str:
    return f"- {text} ({details})" if details else f"- {text}"


def _endpoint(it: Dict[str, Any]) -> str:
    details = _join(_labeled("מטרה: ", it.get("purpose")), _labeled("Auth: ", it.get("auth_required")))
    line = f"- {safe_str(it.get('method')).upper()} {safe_str(it.get('path'))}"
    return f"{line} — {details}" if details else line


def _rule(it: Dict[str, Any]) -> str:
    return _with_details(
        safe_str(it.get("rule")), _join(_labeled("scope=", it.get("scope")), safe_str(it.get("notes")))
    )


def _warning(it: Dict[str, Any]) -> str:
    return _with_details(
        safe_str(it.get("message")), _join(safe_str(it.get("severity")), _labeled("area=", it.get("area")))
    )


def _component(it: Dict[str, Any]) -> str:
    details = _join(safe_str(it.get("responsibility")), _labeled("area=", it.get("related_area")))
    line = f"- {safe_str(it.get('name'))}"
    return f"{line} — {details}" if details else line


def _titled(it: Dict[str, Any]) -> str:
    text = ": ".join(filter(None, (safe_str(it.get("title") or it.get("name")), safe_str(it.get("summary")))))
    return f"- {text}" if text else ""


def _flow(it: Dict[str, Any]) -> str:
    steps = [f"  {n}. {safe_str(s)}" for n, s in enumerate(it.get("steps") or [], 1) if safe_str(s)]
    return "\n".join([_titled(it), *steps])


_FORMATTERS: Dict[ItemKind, Callable[[Dict[str, Any]], str]] = {
    ItemKind.DECISIONS: _titled,
    ItemKind.CHANGES: _titled,
    ItemKind.RULES: _rule,
    ItemKind.WARNINGS: _warning,
    ItemKind.ENDPOINTS: _endpoint,
    ItemKind.COMPONENTS: _component,
    ItemKind.FLOWS: _flow,
}


def format_items(items: List[StructuredItem]) -> str:
    return "\n".join(filter(None, (_FORMATTERS[it.kind](it.data) for it in items)))


def format_docs(docs: List[RetrievedDoc], max_chars: int) -> str:
    parts: List[str] = []
    total = 0
    for doc in docs:
        piece = f"[{doc.file} | {doc.heading}]\n{doc.text}"
        if parts and total + len(piece) > max_chars:
            continue
        parts.append(piece)
        total += len(piece)
    return "\n\n---\n\n".join(parts)


def format_sources(docs: List[RetrievedDoc], items: List[StructuredItem]) -> str:
    pairs = [(d.file, d.heading) for d in docs]
    if not pairs:
        sources = [it.data.get("source") or {} for it in items]
        pairs = [(safe_str(s.get("file")), safe_str(s.get("section"))) for s in sources]
    lines = dict.fromkeys(f"- {file} — {heading}".strip(" —") for file, heading in pairs if file)
    return "\n".join(list(lines)[:settings.max_sources])


def build_messages(
    question: str, plan: QueryPlan, items: List[StructuredItem], docs: List[RetrievedDoc], wide: bool = False
) -> List[ChatMessage]:
    max_chars = settings.wide_context_chars if wide else settings.max_context_chars
    user = ANSWER_USER.format(
        today=date.today().isoformat(),
        notes=TIME_WINDOW_NOTE.format(days=plan.time_days) if plan.time_days else "",
        docs=format_docs(docs, max_chars) or "אין",
        items=format_items(items) or "אין",
        question=question,
    )
    return chat_messages(ANSWER_SYSTEM, user)


# ---------- ניקוי התשובה ----------


def strip_model_sources(answer: str) -> str:
    """המודל מוסיף לפעמים שורות "מקור: ..." משלו; המקורות האמיתיים מתווספים בקוד."""
    out: List[str] = []
    skipping = False
    for line in answer.splitlines():
        if re.match(r"[\s*_(>#-]*(?:מקורות|מקור)(?: המידע)?[\s*_]*:", line):
            skipping = True
            continue
        # הפריטים שמתחת לכותרת "מקורות:" הם חלק ממנה
        if skipping and (not line.strip() or re.match(r"\s*(?:[-*•]|\d+\.)\s", line)):
            continue
        if skipping:
            if out and out[-1].strip():
                out.append("")
            skipping = False
        out.append(line)
    return "\n".join(out).strip() or answer


def is_refusal(answer: str) -> bool:
    return re.sub(r"[\s.*]+", " ", answer).strip().startswith(NOT_FOUND.rstrip("."))
