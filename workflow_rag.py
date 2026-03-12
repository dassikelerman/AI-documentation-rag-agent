from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from config import init_llamaindex_settings

init_llamaindex_settings()

from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.prompts import PromptTemplate
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import Context, Event, StartEvent, StopEvent, Workflow, step

from li_router import get_route_decider
from rag_pipeline import build_retriever
from structured_store import StructuredStore
from structured_query import plan_structured_query


TOP_K = 8
MAX_CHARS_PER_CHUNK = 1100
MAX_TOTAL_CONTEXT_CHARS = 9000
EXTRACTED_JSON_PATH = "extracted_items.json"

ALL_STRUCTURED_KINDS = [
    "decisions",
    "rules",
    "warnings",
    "changes",
    "endpoints",
    "components",
    "flows",
]

DEFAULT_CHAT_STATE: Dict[str, Any] = {
    "turns": [],
    "last_query": "",
    "last_route": "",
}

SAFE_QA_TEMPLATE = PromptTemplate(
    "ענה רק על בסיס ההקשר שסופק.\n"
    "אם אין מספיק מידע, כתוב בדיוק: מידע זה לא מופיע בתיעוד.\n\n"
    "כללים:\n"
    "- ענה תשובה מדויקת, ממוקדת ונעימה לקריאה.\n"
    "- אל תכלול מידע שאינו עוזר ישירות לענות על השאלה.\n"
    "- אם השאלה מבקשת תהליך, פרט את השלבים לפי הסדר.\n"
    "- אם השאלה מבקשת רשימה, כלול את כל הפריטים הרלוונטיים שנמצאו בהקשר.\n"
    "- אם השאלה מבקשת כלל, רכיב, החלטה או שינוי - נסח תשובה ישירה ולא dump של ממצאים.\n"
    "- אל תמציא מידע.\n\n"
    "הקשר:\n{context_str}\n\n"
    "שאלה:\n{query_str}\n\n"
    "תשובה:"
)

FINAL_ANSWER_SYSTEM = """את/ה מסייע/ת לענות על שאלות על תיעוד פרויקט תוכנה.

ענה/י בעברית.
השתמש/י רק במידע שסופק.
אל תמציא/י פרטים.
אם אין מספיק מידע, כתוב/כתבי בדיוק: מידע זה לא מופיע בתיעוד.

עקרונות לתשובה:
- תן/י תשובה ישירה לשאלה.
- כלול/י רק מידע שרלוונטי ישירות לשאלה.
- אל תוסיף/י פריטים צדדיים רק כי הם הופיעו במידע שנשלף.
- אם השאלה היא על רכיבים/קומפוננטות, התמקד/י רק ברכיבים הרלוונטיים ובתפקיד של כל אחד.
- אם השאלה היא על תהליך, פרט/י רק את שלבי התהליך הרלוונטי.
- אם השאלה היא על כלל/הנחיה, נסח/י את הכלל עצמו בצורה ברורה.
- אם השאלה היא על רשימה, החזר/י רק את הפריטים ששייכים לשאלה.
- אם יש structured facts, תעדיף/י אותם לעובדות.
- אם יש semantic context, השתמש/י בו רק כדי להשלים ולהבהיר.
- אם חלק מהמידע שנשלף אינו קשור ישירות לשאלה, התעלם/י ממנו.
- נסח/י תשובה נעימה, מקצועית, ברורה וממוקדת.
"""

_STRUCTURED_STORE_CACHE: Optional[StructuredStore] = None
_STRUCTURED_STORE_LOCK = asyncio.Lock()


class ValidatedEvent(Event):
    query: str


class StructuredQueryEvent(Event):
    query: str
    plan: dict


class HybridQueryEvent(Event):
    query: str
    plan: dict


class SemanticQueryEvent(Event):
    query: str
    plan: dict


class RetrievedEvent(Event):
    query: str
    plan: dict
    nodes: List[NodeWithScore]


class ErrorEvent(Event):
    message: str


def safe_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v).strip()


def safe_list(v: Any) -> List[Any]:
    return v if isinstance(v, list) else []


def _make_rtl_friendly(text: str) -> str:
    text = safe_str(text)
    if not text:
        return text
    rlm = "\u200F"
    return "\n".join([(rlm + line) if line.strip() else line for line in text.splitlines()])


async def _load_structured_store() -> StructuredStore:
    global _STRUCTURED_STORE_CACHE
    async with _STRUCTURED_STORE_LOCK:
        if _STRUCTURED_STORE_CACHE is None:
            _STRUCTURED_STORE_CACHE = StructuredStore.load(EXTRACTED_JSON_PATH)
        return _STRUCTURED_STORE_CACHE


async def _get_chat_state(ctx: Context) -> Dict[str, Any]:
    st = await ctx.store.get("chat_state", None)
    if not st:
        st = {**DEFAULT_CHAT_STATE}
        await ctx.store.set("chat_state", st)

    for k, v in DEFAULT_CHAT_STATE.items():
        if k not in st:
            st[k] = [] if isinstance(v, list) else v
    return st


def _tokenize(text: str) -> List[str]:
    text = safe_str(text).lower()
    normalized = (
        text.replace("/", " ")
        .replace("-", " ")
        .replace("_", " ")
        .replace(".", " ")
        .replace(",", " ")
        .replace(":", " ")
        .replace("(", " ")
        .replace(")", " ")
    )

    seen = set()
    tokens = []
    for tok in normalized.split():
        tok = tok.strip()
        if len(tok) < 2:
            continue
        if tok in seen:
            continue
        seen.add(tok)
        tokens.append(tok)
    return tokens


def _plan_to_dict(plan: Any) -> dict:
    if hasattr(plan, "to_dict"):
        try:
            return plan.to_dict()
        except Exception:
            pass

    return {
        "intent": safe_str(getattr(plan, "intent", "")),
        "kind": safe_str(getattr(plan, "kind", "")),
        "retrieval_mode": safe_str(getattr(plan, "retrieval_mode", "")),
        "limit": getattr(plan, "limit", None),
        "text_any": getattr(plan, "text_any", None),
        "text_must": getattr(plan, "text_must", None),
    }


def _normalized_plan_value(plan_dict: dict, key: str) -> str:
    return safe_str(plan_dict.get(key)).lower()


def _semantic_top_k_from_plan_dict(plan_dict: dict) -> int:
    try:
        limit_num = int(plan_dict.get("limit", 0) or 0)
    except Exception:
        limit_num = 0

    if limit_num >= 10:
        return 10
    if limit_num >= 6:
        return 8
    return TOP_K


def _node_source_key(nws: NodeWithScore) -> Tuple[str, str]:
    md = nws.node.metadata or {}
    tool = safe_str(md.get("tool") or md.get("source_tool"))
    path = safe_str(md.get("file_path") or md.get("path") or md.get("file"))
    return tool, path


def _format_sources(nodes: List[NodeWithScore], limit: int = 6) -> str:
    seen = set()
    lines = []
    for nws in nodes:
        tool, path = _node_source_key(nws)
        key = (tool, path)
        if not path or key in seen:
            continue
        seen.add(key)
        lines.append(f"- {tool} — {path}".strip(" —"))
        if len(lines) >= limit:
            break
    return "\n".join(lines)


def _format_structured_sources(items: List[dict], limit: int = 8) -> str:
    seen = set()
    lines = []

    for it in items:
        if not isinstance(it, dict):
            continue
        src = it.get("source") if isinstance(it.get("source"), dict) else {}
        tool = safe_str(src.get("tool"))
        file = safe_str(src.get("file"))
        key = (tool, file)
        if not file or key in seen:
            continue
        seen.add(key)
        lines.append(f"- {tool} — {file}".strip(" —"))
        if len(lines) >= limit:
            break

    return "\n".join(lines)


def _metadata_text(nws: NodeWithScore) -> str:
    md = nws.node.metadata or {}
    parts = [
        f"tool={safe_str(md.get('tool'))}",
        f"file={safe_str(md.get('file_name') or md.get('file_path'))}",
        f"heading={safe_str(md.get('heading'))}",
        f"chunk_index={safe_str(md.get('chunk_index'))}",
    ]
    return " | ".join([p for p in parts if not p.endswith("=")])


def _build_context(nodes: List[NodeWithScore]) -> str:
    parts = []
    total = 0

    for nws in nodes:
        txt = safe_str(nws.node.get_content())
        if not txt:
            continue

        txt = txt[:MAX_CHARS_PER_CHUNK]
        header = _metadata_text(nws)
        piece = f"[{header}]\n{txt}" if header else txt

        if total + len(piece) > MAX_TOTAL_CONTEXT_CHARS:
            break

        parts.append(piece)
        total += len(piece)

    return "\n\n---\n\n".join(parts)


def _rerank_nodes(query: str, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
    q_tokens = _tokenize(query)

    def score(nws: NodeWithScore) -> float:
        base = float(getattr(nws, "score", 0.0) or 0.0)
        txt = safe_str(nws.node.get_content()).lower()
        md = nws.node.metadata or {}
        heading = safe_str(md.get("heading")).lower()
        file_name = safe_str(md.get("file_name") or md.get("file_path")).lower()

        lexical = 0.0
        for tok in q_tokens:
            if tok in heading:
                lexical += 1.6
            if tok in file_name:
                lexical += 1.2
            if tok in txt:
                lexical += 0.35

        return base + lexical

    return sorted(nodes, key=score, reverse=True)


def _detect_item_kind(item: dict) -> str:
    if not isinstance(item, dict):
        return ""
    if "path" in item and "method" in item:
        return "endpoints"
    if "rule" in item:
        return "rules"
    if "message" in item:
        return "warnings"
    if "steps" in item or "related_components" in item or "related_endpoints" in item:
        return "flows"
    if "responsibility" in item:
        return "components"
    if "title" in item and "summary" in item:
        return "decisions"
    return ""


def _item_to_search_text(item: dict) -> str:
    parts: List[str] = []

    for key, value in item.items():
        if key == "source":
            continue
        if isinstance(value, list):
            parts.extend([safe_str(x) for x in value])
        elif isinstance(value, dict):
            parts.extend([safe_str(v) for v in value.values()])
        else:
            parts.append(safe_str(value))

    src = item.get("source") if isinstance(item.get("source"), dict) else {}
    parts.append(safe_str(src.get("tool")))
    parts.append(safe_str(src.get("file")))
    parts.append(safe_str(src.get("section")))

    return " || ".join([p for p in parts if p]).lower()


def _unique_items(items: List[dict]) -> List[dict]:
    seen = set()
    out = []

    for it in items:
        if not isinstance(it, dict):
            continue
        src = it.get("source") if isinstance(it.get("source"), dict) else {}
        key = (
            _detect_item_kind(it),
            safe_str(
                it.get("title")
                or it.get("name")
                or it.get("rule")
                or it.get("message")
                or it.get("path")
                or it.get("summary")
            ),
            safe_str(src.get("file")),
            safe_str(src.get("section")),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(it)

    return out


def _score_item_against_query(query: str, item: dict, preferred_kind: str = "") -> Tuple[int, int, int, int]:
    q_tokens = _tokenize(query)
    item_text = _item_to_search_text(item)
    item_kind = _detect_item_kind(item)

    lexical_score = 0
    matched_tokens = 0

    for tok in q_tokens:
        if tok in item_text:
            lexical_score += 10
            matched_tokens += 1

    kind_bonus = 40 if preferred_kind and item_kind == preferred_kind else 0

    richness_bonus = 0
    if item_kind == "flows":
        richness_bonus = len(safe_list(item.get("steps")))
    elif item_kind == "components":
        richness_bonus = 1 if safe_str(item.get("responsibility")) else 0
    elif item_kind == "rules":
        richness_bonus = 1 if safe_str(item.get("notes")) else 0
    elif item_kind == "decisions":
        richness_bonus = 1 if safe_str(item.get("summary")) else 0

    return (kind_bonus, matched_tokens, lexical_score, richness_bonus)

def _sort_items_by_relevance(query: str, items: List[dict], preferred_kind: str = "") -> List[dict]:
    return sorted(
        items,
        key=lambda item: _score_item_against_query(query, item, preferred_kind=preferred_kind),
        reverse=True,
    )

def _supplemental_kinds_from_plan(plan_dict: dict) -> List[str]:
    preferred_kind = _normalized_plan_value(plan_dict, "kind")

    related_map = {
        "components": ["components", "flows", "rules"],
        "flows": ["flows", "components", "endpoints"],
        "rules": ["rules", "warnings", "components"],
        "warnings": ["warnings", "rules", "components"],
        "decisions": ["decisions", "changes", "rules"],
        "changes": ["changes", "decisions", "endpoints"],
        "endpoints": ["endpoints", "flows", "components"],
    }

    if preferred_kind in related_map:
        ordered = related_map[preferred_kind]
        rest = [k for k in ALL_STRUCTURED_KINDS if k not in ordered]
        return ordered + rest

    return ALL_STRUCTURED_KINDS[:]

def _query_structured_store_from_plan_dict(store: StructuredStore, plan_dict: dict) -> List[dict]:
    kind = _normalized_plan_value(plan_dict, "kind")
    if kind not in ALL_STRUCTURED_KINDS:
        kind = ""

    text_any = plan_dict.get("text_any")
    text_must = plan_dict.get("text_must")

    try:
        limit = max(6, int(plan_dict.get("limit", 8) or 8))
    except Exception:
        limit = 8

    return store.query(
        kind=kind or None,
        text_any=text_any,
        text_must=text_must,
        limit=limit,
    )


async def _collect_structured(store: StructuredStore, plan_dict: dict, query: str) -> List[dict]:
    preferred_kind = _normalized_plan_value(plan_dict, "kind")
    limit_raw = plan_dict.get("limit", 8)

    try:
        target_limit = max(4, int(limit_raw or 8))
    except Exception:
        target_limit = 8

    items = _query_structured_store_from_plan_dict(store, plan_dict)
    items = _unique_items(items)
    items = _sort_items_by_relevance(query, items, preferred_kind=preferred_kind)

    # אם יש כבר תוצאות טובות מה-kind הראשי, לא מרחיבים
    good_primary_items = []
    for item in items:
        item_kind = _detect_item_kind(item)
        score = _score_item_against_query(query, item, preferred_kind=preferred_kind)
        matched_tokens = score[1]

        if preferred_kind and item_kind == preferred_kind and matched_tokens >= 1:
            good_primary_items.append(item)

    if len(good_primary_items) >= min(3, target_limit):
        return good_primary_items[:target_limit]

    # רק אם אין מספיק תוצאות טובות - מרחיבים בהדרגה
    for extra_kind in _supplemental_kinds_from_plan(plan_dict):
        if len(items) >= target_limit:
            break

        if extra_kind == preferred_kind:
            continue

        more = store.query(
            kind=extra_kind,
            text_any=plan_dict.get("text_any"),
            text_must=plan_dict.get("text_must"),
            limit=min(target_limit, 6),
        )

        items.extend(more)
        items = _unique_items(items)
        items = _sort_items_by_relevance(query, items, preferred_kind=preferred_kind)

    # סינון סופי: לשמור רק פריטים שיש להם התאמה אמיתית לשאלה
    filtered = []
    for item in items:
        score = _score_item_against_query(query, item, preferred_kind=preferred_kind)
        matched_tokens = score[1]
        kind_bonus = score[0]

        if matched_tokens > 0 or kind_bonus > 0:
            filtered.append(item)

    if filtered:
        return filtered[:target_limit]

    return items[:target_limit]


def _format_structured_items(items: List[dict]) -> str:
    if not items:
        return "מידע זה לא מופיע בתיעוד."

    lines: List[str] = []

    for it in items:
        kind = _detect_item_kind(it)

        if kind == "endpoints":
            method = safe_str(it.get("method")).upper()
            path = safe_str(it.get("path"))
            purpose = safe_str(it.get("purpose"))
            auth_required = safe_str(it.get("auth_required"))

            extras = []
            if purpose:
                extras.append(f"מטרה: {purpose}")
            if auth_required:
                extras.append(f"Auth: {auth_required}")

            line = f"- {method} {path}"
            if extras:
                line += " — " + " | ".join(extras)
            lines.append(line)
            continue

        if kind == "rules":
            rule = safe_str(it.get("rule"))
            scope = safe_str(it.get("scope"))
            notes = safe_str(it.get("notes"))

            extras = []
            if scope:
                extras.append(f"scope={scope}")
            if notes:
                extras.append(notes)

            lines.append(f"- {rule}" + (f" ({' | '.join(extras)})" if extras else ""))
            continue

        if kind == "warnings":
            msg = safe_str(it.get("message"))
            area = safe_str(it.get("area"))
            sev = safe_str(it.get("severity"))

            extras = []
            if sev:
                extras.append(sev)
            if area:
                extras.append(f"area={area}")

            lines.append(f"- {msg}" + (f" ({' | '.join(extras)})" if extras else ""))
            continue

        if kind == "components":
            name = safe_str(it.get("name"))
            responsibility = safe_str(it.get("responsibility"))
            related_area = safe_str(it.get("related_area"))

            extras = []
            if responsibility:
                extras.append(responsibility)
            if related_area:
                extras.append(f"area={related_area}")

            lines.append(f"- {name}" + (f" — {' | '.join(extras)}" if extras else ""))
            continue

        if kind == "flows":
            name = safe_str(it.get("name"))
            summary = safe_str(it.get("summary"))
            steps = safe_list(it.get("steps"))

            if steps:
                lines.append(f"- {name}: {summary}" if summary else f"- {name}")
                for idx, step_text in enumerate(steps, 1):
                    step_text = safe_str(step_text)
                    if step_text:
                        lines.append(f"  {idx}. {step_text}")
            else:
                lines.append(f"- {name}: {summary}" if summary else f"- {name}")
            continue

        title = safe_str(it.get("title"))
        summary = safe_str(it.get("summary"))
        if title or summary:
            lines.append(f"- {title}: {summary}" if title and summary else f"- {title or summary}")

    return "\n".join(lines) if lines else "מידע זה לא מופיע בתיעוד."


async def _call_llm(messages: List[ChatMessage]) -> str:
    llm = Settings.llm
    if llm is None:
        return ""

    try:
        if hasattr(llm, "achat"):
            resp = await llm.achat(messages)
        else:
            resp = await asyncio.to_thread(llm.chat, messages)
        return safe_str(resp)
    except Exception:
        return ""


async def _llm_style_answer(query: str, plan_dict: dict, structured_text: str, semantic_text: str) -> str:
    user = (
        f"שאלה:\n{query}\n\n"
        f"Intent:\n{safe_str(plan_dict.get('intent')) or 'unknown'}\n\n"
        f"Kind:\n{safe_str(plan_dict.get('kind')) or 'unknown'}\n\n"
        f"Structured facts:\n{structured_text or 'אין'}\n\n"
        f"Semantic context:\n{semantic_text or 'אין'}\n\n"
        "ענה/י תשובה סופית למשתמש."
    )

    answer = await _call_llm(
        [
            ChatMessage(role=MessageRole.SYSTEM, content=FINAL_ANSWER_SYSTEM),
            ChatMessage(role=MessageRole.USER, content=user),
        ]
    )

    if answer:
        return answer

    if structured_text and structured_text != "מידע זה לא מופיע בתיעוד.":
        return structured_text
    if semantic_text:
        return semantic_text
    return "מידע זה לא מופיע בתיעוד."


class ProjectWorkflow(Workflow):
    @step
    async def validate(self, ctx: Context, ev: StartEvent) -> ValidatedEvent | ErrorEvent:
        q = safe_str(getattr(ev, "query", ""))
        if not q:
            return ErrorEvent(message="כתוב שאלה 🙂")

        st = await _get_chat_state(ctx)
        st["last_query"] = q
        await ctx.store.set("chat_state", st)
        return ValidatedEvent(query=q)

    @step
    async def route(self, ctx: Context, ev: ValidatedEvent) -> StructuredQueryEvent | HybridQueryEvent | SemanticQueryEvent:
        q = ev.query
        plan = await plan_structured_query(q)
        plan_dict = _plan_to_dict(plan)

        route = _normalized_plan_value(plan_dict, "retrieval_mode")
        if route not in {"structured", "hybrid", "semantic"}:
            route = ""

        if not route:
            router_decision = await get_route_decider().decide(q)
            route = safe_str(getattr(router_decision, "route", "semantic")).lower()

        intent = _normalized_plan_value(plan_dict, "intent")

        if intent in {"list", "time_filtered_list", "current_rule", "fact_lookup"}:
            route = "structured"
        elif intent in {"relation_lookup", "explain_flow"}:
            route = "hybrid"
        elif route not in {"structured", "hybrid", "semantic"}:
            route = "semantic"

        st = await _get_chat_state(ctx)
        st["last_route"] = route
        await ctx.store.set("chat_state", st)

        if route == "structured":
            return StructuredQueryEvent(query=q, plan=plan_dict)
        if route == "hybrid":
            return HybridQueryEvent(query=q, plan=plan_dict)
        return SemanticQueryEvent(query=q, plan=plan_dict)

    @step
    async def structured_answer(self, ctx: Context, ev: StructuredQueryEvent) -> StopEvent | ErrorEvent:
        try:
            store = await _load_structured_store()
            items = await _collect_structured(store, ev.plan, ev.query)
        except Exception as e:
            return ErrorEvent(message=f"שגיאה בהרצת שאילתה מובנית: {e}")

        structured_text = _format_structured_items(items)
        if structured_text == "מידע זה לא מופיע בתיעוד.":
            return StopEvent(result=structured_text)

        final_text = await _llm_style_answer(ev.query, ev.plan, structured_text, "")
        sources = _format_structured_sources(items)

        if sources:
            final_text += "\n\n" + _make_rtl_friendly("מקורות:\n" + sources)

        st = await _get_chat_state(ctx)
        st["turns"].append((ev.query, final_text))
        await ctx.store.set("chat_state", st)

        return StopEvent(result=final_text)

    @step
    async def hybrid_answer(self, ctx: Context, ev: HybridQueryEvent) -> StopEvent | ErrorEvent:
        try:
            store = await _load_structured_store()
            structured_items = await _collect_structured(store, ev.plan, ev.query)
        except Exception as e:
            return ErrorEvent(message=f"שגיאה בטעינת structured: {e}")

        structured_text = _format_structured_items(structured_items)
        structured_sources = _format_structured_sources(structured_items)

        semantic_text = ""
        semantic_sources = ""

        try:
            retriever = build_retriever(top_k=_semantic_top_k_from_plan_dict(ev.plan))
            if hasattr(retriever, "aretrieve"):
                nodes = await asyncio.wait_for(retriever.aretrieve(ev.query), timeout=25)
            else:
                nodes = await asyncio.wait_for(asyncio.to_thread(retriever.retrieve, ev.query), timeout=25)
        except Exception:
            nodes = []

        if nodes:
            nodes = _rerank_nodes(ev.query, nodes)
            try:
                synth = get_response_synthesizer(text_qa_template=SAFE_QA_TEMPLATE)
                if hasattr(synth, "asynthesize"):
                    resp = await asyncio.wait_for(
                        synth.asynthesize(query=ev.query, nodes=nodes),
                        timeout=25,
                    )
                else:
                    resp = await asyncio.wait_for(
                        asyncio.to_thread(synth.synthesize, query=ev.query, nodes=nodes),
                        timeout=25,
                    )

                semantic_text = safe_str(resp)
                semantic_sources = _format_sources(nodes)
            except Exception:
                semantic_text = ""

        if structured_text == "מידע זה לא מופיע בתיעוד." and not semantic_text:
            final_answer = "מידע זה לא מופיע בתיעוד."
        else:
            final_answer = await _llm_style_answer(
                ev.query,
                ev.plan,
                "" if structured_text == "מידע זה לא מופיע בתיעוד." else structured_text,
                semantic_text,
            )

        source_parts = []
        if structured_sources:
            source_parts.append("מקורות (structured):\n" + structured_sources)
        if semantic_sources:
            source_parts.append("מקורות (semantic):\n" + semantic_sources)

        if source_parts:
            final_answer += "\n\n" + _make_rtl_friendly("\n\n".join(source_parts))

        st = await _get_chat_state(ctx)
        st["turns"].append((ev.query, final_answer))
        await ctx.store.set("chat_state", st)

        return StopEvent(result=final_answer)

    @step
    async def retrieve(self, ctx: Context, ev: SemanticQueryEvent) -> RetrievedEvent | ErrorEvent:
        try:
            retriever = build_retriever(top_k=_semantic_top_k_from_plan_dict(ev.plan))

            if hasattr(retriever, "aretrieve"):
                nodes = await asyncio.wait_for(retriever.aretrieve(ev.query), timeout=45)
            else:
                nodes = await asyncio.wait_for(asyncio.to_thread(retriever.retrieve, ev.query), timeout=45)
        except Exception:
            return ErrorEvent(message="לא הצלחתי להשלים את החיפוש הסמנטי מתוך התיעוד הזמין.")

        if not nodes:
            return ErrorEvent(message="מידע זה לא מופיע בתיעוד.")

        nodes = _rerank_nodes(ev.query, nodes)
        return RetrievedEvent(query=ev.query, plan=ev.plan, nodes=nodes)

    @step
    async def synthesize(self, ctx: Context, ev: RetrievedEvent) -> StopEvent | ErrorEvent:
        context = _build_context(ev.nodes)
        if not context.strip():
            return ErrorEvent(message="מידע זה לא מופיע בתיעוד.")

        try:
            synth = get_response_synthesizer(text_qa_template=SAFE_QA_TEMPLATE)
            if hasattr(synth, "asynthesize"):
                resp = await asyncio.wait_for(
                    synth.asynthesize(query=ev.query, nodes=ev.nodes),
                    timeout=60,
                )
            else:
                resp = await asyncio.wait_for(
                    asyncio.to_thread(synth.synthesize, query=ev.query, nodes=ev.nodes),
                    timeout=60,
                )

            semantic_text = safe_str(resp)
        except Exception:
            return ErrorEvent(message="לא הצלחתי לנסח תשובה מתוך תוצאות החיפוש הסמנטי.")

        final_text = await _llm_style_answer(ev.query, ev.plan, "", semantic_text)

        srcs = _format_sources(ev.nodes)
        if srcs:
            final_text += "\n\n" + _make_rtl_friendly("מקורות:\n" + srcs)

        st = await _get_chat_state(ctx)
        st["turns"].append((ev.query, final_text))
        await ctx.store.set("chat_state", st)

        return StopEvent(result=final_text)

    @step
    async def handle_error(self, ctx: Context, ev: ErrorEvent) -> StopEvent:
        st = await _get_chat_state(ctx)
        st["turns"].append((st.get("last_query", ""), ev.message))
        await ctx.store.set("chat_state", st)
        return StopEvent(result=_make_rtl_friendly(ev.message))


project_workflow = ProjectWorkflow(timeout=300, verbose=False)