from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from config import init_llamaindex_settings

init_llamaindex_settings()

logger = logging.getLogger(__name__)

from llama_index.core import Settings
from llama_index.core.base.response.schema import Response

try:
    from llama_index.core.query_engine import RouterQueryEngine  # type: ignore
    from llama_index.core.tools import QueryEngineTool, ToolMetadata  # type: ignore
except Exception:  # pragma: no cover
    RouterQueryEngine = None  # type: ignore
    QueryEngineTool = None  # type: ignore
    ToolMetadata = None  # type: ignore


class _ConstantQueryEngine:
    def __init__(self, route_name: str):
        self._route_name = route_name

    def query(self, _: str):
        # RouterQueryEngine כותב ל-response.metadata, ולכן מחרוזת רגילה מפילה אותו
        return Response(response=f"ROUTE={self._route_name}")

    async def aquery(self, _: str):
        return self.query(_)


@dataclass(frozen=True)
class RouteDecision:
    route: str  # semantic | structured | hybrid


class LlamaIndexRouteDecider:
    def __init__(self):
        self._router = self._build_router()

    def _build_router(self):
        if RouterQueryEngine is None or QueryEngineTool is None or ToolMetadata is None:
            return None

        tools = [
            QueryEngineTool(
                query_engine=_ConstantQueryEngine("semantic"),
                metadata=ToolMetadata(
                    name="semantic",
                    description=(
                        "Use for open ended documentation questions where semantic retrieval is sufficient."
                    ),
                ),
            ),
            QueryEngineTool(
                query_engine=_ConstantQueryEngine("structured"),
                metadata=ToolMetadata(
                    name="structured",
                    description=(
                        "Use for complete lists, latest/current rules, time-filtered queries, decisions, warnings, changes, endpoints, components or flows."
                    ),
                ),
            ),
            QueryEngineTool(
                query_engine=_ConstantQueryEngine("hybrid"),
                metadata=ToolMetadata(
                    name="hybrid",
                    description=(
                        "Use when the user needs both exact structured facts and explanatory context."
                    ),
                ),
            ),
        ]

        try:
            if Settings.llm is None:
                from rag_pipeline import get_index
                get_index()
            return RouterQueryEngine.from_defaults(query_engine_tools=tools)
        except Exception as e:
            logger.warning("LlamaIndex router unavailable, using keywords: %r", e)
            return None

    def _fallback(self, query: str) -> RouteDecision:
        q = (query or "").lower()

        structured_markers = [
            "רשימה", "כל ", "אילו", "איזה שדות", "מה ההנחיה", "עדכני", "האחרון",
            "בשבוע", "בחודש", "recent", "latest", "list", "all", "current rule",
            "warnings", "decisions", "changes", "endpoints", "components", "flows",
        ]
        hybrid_markers = [
            "איך עובד", "איך פועל", "למה", "explain", "flow", "process",
            "איך בנוי", "איך מתבצע", "מה הקשר",
        ]

        if any(x in q for x in structured_markers):
            return RouteDecision(route="structured")
        if any(x in q for x in hybrid_markers):
            return RouteDecision(route="hybrid")
        return RouteDecision(route="semantic")

    async def decide(self, query: str) -> RouteDecision:
        q = (query or "").strip()
        if not q:
            return RouteDecision(route="semantic")

        if self._router is not None:
            try:
                if hasattr(self._router, "aquery"):
                    resp = await self._router.aquery(q)
                else:
                    resp = self._router.query(q)

                text = str(resp)
                if "ROUTE=structured" in text:
                    return RouteDecision(route="structured")
                if "ROUTE=hybrid" in text:
                    return RouteDecision(route="hybrid")
                return RouteDecision(route="semantic")
            except Exception:
                pass

        return self._fallback(q)


_DECIDER: Optional[LlamaIndexRouteDecider] = None


def get_route_decider() -> LlamaIndexRouteDecider:
    global _DECIDER
    if _DECIDER is None:
        _DECIDER = LlamaIndexRouteDecider()
    return _DECIDER
