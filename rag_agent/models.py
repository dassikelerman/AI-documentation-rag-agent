"""הסוגים שכל חלקי הסוכן מדברים בהם."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, Optional, Tuple


class Route(StrEnum):
    """מסלול השליפה."""

    STRUCTURED = "structured"
    HYBRID = "hybrid"
    SEMANTIC = "semantic"


class ItemKind(StrEnum):
    """סוגי הפריטים המובנים. הערכים הם גם המפתחות ב-extracted_items.json."""

    DECISIONS = "decisions"
    RULES = "rules"
    WARNINGS = "warnings"
    CHANGES = "changes"
    ENDPOINTS = "endpoints"
    COMPONENTS = "components"
    FLOWS = "flows"


class Intent(StrEnum):
    """מה השאלה מבקשת."""

    LIST = "list"
    CURRENT_RULE = "current_rule"
    TIME_FILTERED_LIST = "time_filtered_list"
    EXPLAIN_FLOW = "explain_flow"
    FACT_LOOKUP = "fact_lookup"
    RELATION_LOOKUP = "relation_lookup"
    FIND_RELEVANT = "find_relevant"

    @property
    def needs_full_list(self) -> bool:
        return self in {Intent.LIST, Intent.TIME_FILTERED_LIST, Intent.RELATION_LOOKUP}


class ChatAction(StrEnum):
    """מה עושים עם הודעה בצ'אט."""

    REPLY_DIRECT = "reply_direct"
    REWRITE_AND_SEARCH = "rewrite_and_search"
    SEARCH = "search"


@dataclass(frozen=True)
class QueryPlan:
    kind: Optional[ItemKind] = None  # None: מחפשים בכל הסוגים
    intent: Intent = Intent.FIND_RELEVANT
    route: Optional[Route] = None  # None: המתכנן לא החליט, והנתב יכריע
    terms: Tuple[str, ...] = ()
    time_days: Optional[int] = None


@dataclass(frozen=True)
class RetrievedDoc:
    """סעיף מהתיעוד, כפי שהוא נשלח למודל."""

    text: str
    file: str
    heading: str


@dataclass(frozen=True)
class StructuredItem:
    kind: ItemKind
    data: Dict[str, Any]
