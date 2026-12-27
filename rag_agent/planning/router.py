"""נתב גיבוי של LlamaIndex: בוחר מסלול כשהמתכנן לא החזיר מסלול תקין."""
from __future__ import annotations

import logging

from llama_index.core.base.response.schema import Response
from llama_index.core.query_engine import CustomQueryEngine, RouterQueryEngine
from llama_index.core.tools import QueryEngineTool

from rag_agent.models import Route
from rag_agent.planning.planner import keyword_plan

logger = logging.getLogger(__name__)

_DESCRIPTIONS = {
    Route.SEMANTIC: "Use for open ended documentation questions where semantic retrieval is sufficient.",
    Route.STRUCTURED: (
        "Use for complete lists, latest/current rules, time-filtered queries, decisions, warnings, "
        "changes, endpoints, components or flows."
    ),
    Route.HYBRID: "Use when the user needs both exact structured facts and explanatory context.",
}


class _RouteName(CustomQueryEngine):
    """לא מחפש כלום: רק מחזיר את שם המסלול שהנתב בחר."""

    route: Route

    def custom_query(self, query_str: str) -> Response:
        # RouterQueryEngine כותב ל-response.metadata, ולכן מחרוזת רגילה מפילה אותו
        return Response(response=self.route.value)


async def decide_route(question: str) -> Route:
    try:
        router = RouterQueryEngine.from_defaults(
            query_engine_tools=[
                QueryEngineTool.from_defaults(
                    query_engine=_RouteName(route=route), name=route.value, description=description
                )
                for route, description in _DESCRIPTIONS.items()
            ]
        )
        return Route(str(await router.aquery(question)))
    except Exception as e:
        logger.warning("LlamaIndex router failed, using keywords: %r", e)
        return keyword_plan(question).route or Route.SEMANTIC
