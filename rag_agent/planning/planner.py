"""המתכנן: הופך שאלה לתוכנית שליפה. אם המודל לא זמין, מתכננים לפי מילות מפתח."""
from __future__ import annotations

import logging
import re
from enum import StrEnum
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from rag_agent.llm import chat_messages, complete, parse_json
from rag_agent.models import Intent, ItemKind, QueryPlan, Route
from rag_agent.prompts import PLANNER_SYSTEM, planner_prompt
from rag_agent.settings import settings
from rag_agent.text_utils import safe_str

logger = logging.getLogger(__name__)

E_ = TypeVar("E_", bound=StrEnum)

_MAX_TIME_DAYS = 3650
# שדות המונחים בתשובת המתכנן, וכמה לוקחים מכל אחד
_TERM_FIELDS = {"text_any": 20, "text_must": 10, "entities": 10, "concepts": 10}

# סוג מפורש בשאלה. בלי מילה כזו מחפשים בכל הסוגים, במקום לנחש.
_KIND_HINTS = [
    (ItemKind.ENDPOINTS, r"endpoint|\bapi\b|אנדפוינט|נקודות קצה|נקודת קצה"),
    (ItemKind.WARNINGS, r"warning|sensitive|risk|אזהר|רגיש|סיכו|בעיית|מגבלות"),
    (ItemKind.DECISIONS, r"decision|החלט"),
    (ItemKind.CHANGES, r"\bchange|שינוי|שינויים|השתנה"),
    (ItemKind.COMPONENTS, r"component|קומפוננט|רכיב"),
    (ItemKind.RULES, r"\brule|guideline|convention|כללים|הנחי|מוסכמ"),
    (ItemKind.FLOWS, r"\bflow|תהליך|תהליכ|זרימ|שלבי"),
]

# הכלל הראשון שמתאים קובע
_INTENT_HINTS = [
    (r"last week|past week|בשבוע האחרון|שבוע אחרון", Intent.TIME_FILTERED_LIST, 7, Route.STRUCTURED),
    (r"last month|past month|בחודש האחרון|חודש אחרון", Intent.TIME_FILTERED_LIST, 30, Route.STRUCTURED),
    (r"latest|current|recent|עדכני|נוכחי|האחרון", Intent.CURRENT_RULE, None, Route.STRUCTURED),
    (
        r"קשור|שייך|שייכ|משתמש|אחראי|אחראים|related|uses|used|belongs|responsible|connected",
        Intent.RELATION_LOOKUP, None, Route.HYBRID,
    ),
    (
        r"^(האם|יש|קיים|קיימת|קיימים|קיימות|(is|are|does|do|did|was|were|can) ).*\?$",
        Intent.FACT_LOOKUP, None, Route.STRUCTURED,
    ),
    (r"^(מהם|מהן|אילו|איזה|איזו)|רשימה|list|all ", Intent.LIST, None, Route.STRUCTURED),
    (r"^(איך|כיצד|למה|מדוע|(how|why|explain|describe) )", Intent.EXPLAIN_FLOW, None, Route.HYBRID),
]


def _kind_from_question(question: str) -> Optional[ItemKind]:
    q = question.lower()
    return next((kind for kind, pattern in _KIND_HINTS if re.search(pattern, q)), None)


def keyword_plan(question: str) -> QueryPlan:
    q = question.strip().lower()
    intent, time_days, route = next(
        (tuple(rest) for pattern, *rest in _INTENT_HINTS if re.search(pattern, q, flags=re.DOTALL)),
        (Intent.FIND_RELEVANT, None, Route.HYBRID),
    )
    return QueryPlan(kind=_kind_from_question(q), intent=intent, route=route, time_days=time_days)


def _as_enum(enum: Type[E_], value: Any) -> Optional[E_]:
    try:
        return enum(safe_str(value).lower())
    except ValueError:
        return None


def _as_time_days(value: Any) -> Optional[int]:
    try:
        days = int(value)
    except (TypeError, ValueError):
        return None
    return min(days, _MAX_TIME_DAYS) if days > 0 else None


def _terms(raw: Dict[str, Any]) -> Tuple[str, ...]:
    out: List[str] = []
    for field, limit in _TERM_FIELDS.items():
        values = raw.get(field)
        if isinstance(values, list):
            out.extend(list(dict.fromkeys(filter(None, map(safe_str, values))))[:limit])
    return tuple(dict.fromkeys(out))


def parse_plan(raw: Dict[str, Any], question: str) -> QueryPlan:
    """מה שהמודל החזיר לא מובטח להיות תקין, ולכן כל שדה נבדק."""
    return QueryPlan(
        kind=_as_enum(ItemKind, raw.get("kind")) or _kind_from_question(question),
        intent=_as_enum(Intent, raw.get("intent")) or Intent.FIND_RELEVANT,
        route=_as_enum(Route, raw.get("retrieval_mode")),
        terms=_terms(raw),
        time_days=_as_time_days(raw.get("time_days")),
    )


async def make_plan(question: str) -> QueryPlan:
    try:
        text = await complete(
            chat_messages(PLANNER_SYSTEM, planner_prompt(question)), timeout=settings.planner_timeout
        )
        return parse_plan(parse_json(text), question)
    except Exception as e:
        logger.warning("Planner LLM failed, using keyword plan: %r", e)
        return keyword_plan(question)
