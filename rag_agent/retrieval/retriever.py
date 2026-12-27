"""איסוף המידע לשאלה: פריטים מובנים, וסעיפים משני חיפושים שמתאחדים לדירוג אחד."""
from __future__ import annotations

import asyncio
import logging
from typing import Dict, List

from rag_agent.models import ItemKind, QueryPlan, RetrievedDoc, StructuredItem
from rag_agent.retrieval.lexical import get_doc_search
from rag_agent.retrieval.structured_store import get_store
from rag_agent.retrieval.vector_store import search_vectors
from rag_agent.settings import settings

logger = logging.getLogger(__name__)

_RRF_K = 60


def _search_text(query: str, plan: QueryPlan) -> str:
    return " ".join([query, *plan.terms])


def collect_items(query: str, plan: QueryPlan) -> List[StructuredItem]:
    """ברשימה מחזירים את כל הסוג, כדי שלא יחסרו פריטים; המודל מסנן."""
    store = get_store()
    text = _search_text(query, plan)

    primary: List[StructuredItem] = []
    if plan.kind:
        full_list = plan.intent.needs_full_list
        limit = settings.max_list_items if full_list else settings.max_lookup_items
        found = store.query(plan.kind, text=text, time_days=plan.time_days, limit=limit)
        primary = [item for _, item in found]
        if full_list:
            return primary

    others = [
        pair
        for kind in ItemKind
        if kind != plan.kind
        for pair in store.query(
            kind,
            text=text,
            time_days=plan.time_days,
            limit=settings.max_items_per_other_kind,
            only_matching=True,
        )
    ]
    others.sort(key=lambda pair: pair[0], reverse=True)
    limit = settings.max_other_items if primary else settings.max_lookup_items
    return primary + [item for _, item in others[:limit]]


def search_local(query: str, plan: QueryPlan, limit: int) -> List[RetrievedDoc]:
    return [
        RetrievedDoc(text=s.content, file=s.file, heading=s.heading)
        for s in get_doc_search().search(_search_text(query, plan), limit)
    ]


def fuse(rankings: List[List[RetrievedDoc]], limit: int) -> List[RetrievedDoc]:
    """Reciprocal Rank Fusion: סעיף שדורג גבוה בשני החיפושים עולה למעלה."""
    scores: Dict[str, float] = {}
    docs: Dict[str, RetrievedDoc] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            key = " ".join(doc.text.split())
            scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank)
            docs.setdefault(key, doc)
    return [docs[k] for k in sorted(scores, key=scores.get, reverse=True)[:limit]]


async def _search_vectors_safely(query: str, limit: int) -> List[RetrievedDoc]:
    try:
        found = await asyncio.wait_for(
            asyncio.to_thread(search_vectors, query, limit), timeout=settings.vector_timeout
        )
    except Exception as e:
        logger.warning("Vector search failed, using local search only: %r", e)
        return []
    if not found:
        logger.warning("No up-to-date vectors in Pinecone. Run: python scripts/ingest_md.py")
    return found


async def collect_docs(query: str, plan: QueryPlan, limit: int) -> List[RetrievedDoc]:
    rankings = await asyncio.gather(
        _search_vectors_safely(query, limit), asyncio.to_thread(search_local, query, plan, limit)
    )
    return fuse(rankings, limit)
