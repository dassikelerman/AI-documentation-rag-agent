"""ה-Flow של הסוכן: כל שלב מקבל אירוע ומחזיר את האירוע הבא."""
from __future__ import annotations

from dataclasses import replace
from typing import List

from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

from rag_agent.answering import build_messages, format_sources, is_refusal, strip_model_sources
from rag_agent.llm import LLMUnavailable, complete
from rag_agent.models import QueryPlan, RetrievedDoc, Route, StructuredItem
from rag_agent.planning.planner import make_plan
from rag_agent.planning.router import decide_route
from rag_agent.prompts import NOT_FOUND
from rag_agent.retrieval.retriever import collect_docs, collect_items
from rag_agent.settings import settings
from rag_agent.text_utils import rtl, safe_str


class ValidatedEvent(Event):
    query: str


class PlannedEvent(Event):
    query: str
    plan: QueryPlan


class StructuredQueryEvent(PlannedEvent):
    pass


class HybridQueryEvent(PlannedEvent):
    pass


class SemanticQueryEvent(PlannedEvent):
    pass


class WidenSearchEvent(PlannedEvent):
    pass


class ContextReadyEvent(PlannedEvent):
    facts: List[StructuredItem]
    docs: List[RetrievedDoc]
    wide: bool = False


class ErrorEvent(Event):
    message: str


class ProjectWorkflow(Workflow):
    @step
    async def validate(self, ctx: Context, ev: StartEvent) -> ValidatedEvent | ErrorEvent:
        query = safe_str(getattr(ev, "query", ""))
        if not query:
            return ErrorEvent(message="כתוב שאלה 🙂")
        return ValidatedEvent(query=query)

    @step
    async def route(
        self, ctx: Context, ev: ValidatedEvent
    ) -> StructuredQueryEvent | HybridQueryEvent | SemanticQueryEvent:
        plan = await make_plan(ev.query)
        route = plan.route or await decide_route(ev.query)
        await ctx.store.set("route", route.value)
        if route is Route.STRUCTURED:
            return StructuredQueryEvent(query=ev.query, plan=plan)
        if route is Route.HYBRID:
            return HybridQueryEvent(query=ev.query, plan=plan)
        return SemanticQueryEvent(query=ev.query, plan=plan)

    @step
    async def structured_retrieve(self, ctx: Context, ev: StructuredQueryEvent) -> ContextReadyEvent:
        items = collect_items(ev.query, ev.plan)
        docs = await collect_docs(ev.query, ev.plan, settings.structured_sections)
        return ContextReadyEvent(query=ev.query, plan=ev.plan, facts=items, docs=docs)

    @step
    async def hybrid_retrieve(self, ctx: Context, ev: HybridQueryEvent) -> ContextReadyEvent:
        items = collect_items(ev.query, ev.plan)
        docs = await collect_docs(ev.query, ev.plan, settings.hybrid_sections)
        return ContextReadyEvent(query=ev.query, plan=ev.plan, facts=items, docs=docs)

    @step
    async def semantic_retrieve(self, ctx: Context, ev: SemanticQueryEvent) -> ContextReadyEvent:
        docs = await collect_docs(ev.query, ev.plan, settings.semantic_sections)
        return ContextReadyEvent(query=ev.query, plan=ev.plan, facts=[], docs=docs)

    @step
    async def widen_search(self, ctx: Context, ev: WidenSearchEvent) -> ContextReadyEvent:
        """ניסיון שני: הרבה יותר סעיפים, ופריטים מכל הסוגים."""
        items = collect_items(ev.query, replace(ev.plan, kind=None))
        docs = await collect_docs(ev.query, ev.plan, settings.wide_sections)
        return ContextReadyEvent(query=ev.query, plan=ev.plan, facts=items, docs=docs, wide=True)

    @step
    async def answer(self, ctx: Context, ev: ContextReadyEvent) -> StopEvent | WidenSearchEvent | ErrorEvent:
        text = NOT_FOUND
        if ev.facts or ev.docs:
            messages = build_messages(ev.query, ev.plan, ev.facts, ev.docs, ev.wide)
            try:
                text = await complete(
                    messages, timeout=settings.answer_timeout, attempts=settings.answer_attempts
                )
            except LLMUnavailable as e:
                if e.rate_limited:
                    return ErrorEvent(message="⏳ הגענו למגבלת הקצב של Cohere. נסו שוב בעוד כדקה.")
                return ErrorEvent(message="⚠️ מודל השפה לא זמין כרגע, ולכן לא ניסחתי תשובה. נסו שוב בעוד רגע.")
            text = strip_model_sources(text)

        if is_refusal(text):
            # לפני שאומרים "לא מופיע", מחפשים פעם אחת בהיקף רחב
            if not ev.wide:
                return WidenSearchEvent(query=ev.query, plan=ev.plan)
            return StopEvent(result=rtl(NOT_FOUND))

        sources = format_sources(ev.docs, ev.facts)
        if sources:
            text += "\n\n" + rtl("מקורות:\n" + sources)
        return StopEvent(result=text)

    @step
    async def handle_error(self, ctx: Context, ev: ErrorEvent) -> StopEvent:
        return StopEvent(result=rtl(ev.message))


async def ask(question: str) -> str:
    """שואל את הסוכן שאלה עצמאית אחת."""
    return str(await ProjectWorkflow(timeout=settings.workflow_timeout).run(query=question))
