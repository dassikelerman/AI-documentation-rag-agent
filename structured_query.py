from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.cohere import Cohere

load_dotenv()

EXTRACTED_JSON_PATH = os.getenv("EXTRACT_OUT_FILE", "extracted_items.json")

ALLOWED_KINDS = {
    "auto",
    "decisions",
    "rules",
    "warnings",
    "changes",
    "endpoints",
    "components",
    "flows",
}

ALLOWED_INTENTS = {
    "list",
    "current_rule",
    "time_filtered_list",
    "explain_flow",
    "fact_lookup",
    "relation_lookup",
    "find_relevant",
}

ALLOWED_RETRIEVAL_MODES = {"structured", "semantic", "hybrid"}

ALLOWED_ANSWER_MODES = {
    "default",
    "pure_list",
    "yes_no",
    "concise_fact",
    "relation_fact",
    "process_explanation",
}

_KIND_FIELDS = {
    "endpoints": ["method", "path", "resource", "purpose", "auth_required"],
    "decisions": ["title", "summary", "tags"],
    "rules": ["rule", "scope", "notes"],
    "warnings": ["area", "message", "severity"],
    "changes": ["title", "summary", "tags"],
    "components": ["name", "kind", "responsibility", "related_area", "tags"],
    "flows": ["name", "summary", "steps", "related_components", "related_endpoints", "tags"],
}


@dataclass
class StructuredQueryPlan:
    kind: str = "auto"
    intent: str = "find_relevant"
    entities: List[str] = field(default_factory=list)
    concepts: List[str] = field(default_factory=list)
    text_must: List[str] = field(default_factory=list)
    text_any: List[str] = field(default_factory=list)
    fields: Optional[List[str]] = None
    time_days: Optional[int] = None
    limit: int = 12
    want_explanation: bool = False
    retrieval_mode: str = "hybrid"
    answer_mode: str = "default"
    strict_kind: bool = False
    sql_query: Optional[str] = None
    sql_params: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "intent": self.intent,
            "entities": self.entities,
            "concepts": self.concepts,
            "text_must": self.text_must,
            "text_any": self.text_any,
            "fields": self.fields,
            "time_days": self.time_days,
            "limit": self.limit,
            "want_explanation": self.want_explanation,
            "retrieval_mode": self.retrieval_mode,
            "answer_mode": self.answer_mode,
            "strict_kind": self.strict_kind,
            "sql_query": self.sql_query,
            "sql_params": self.sql_params,
        }


def safe_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v).strip()


def _clean_json_text(text: str) -> str:
    text = safe_str(text)

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    if text.lower().startswith("json"):
        text = text[4:].strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text.strip()


def _tokenize(text: str) -> List[str]:
    parts = re.findall(r"[a-zA-Z0-9_:/.-]+|[\u0590-\u05FF]+", safe_str(text).lower())
    out: List[str] = []
    seen = set()

    for p in parts:
        p = p.strip()
        if len(p) < 2:
            continue
        if p not in seen:
            seen.add(p)
            out.append(p)

    return out


def _dedupe(values: List[str], limit: int | None = None) -> List[str]:
    out: List[str] = []
    seen = set()

    for v in values:
        s = safe_str(v)
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if limit is not None and len(out) >= limit:
            break

    return out


def _coerce_kind(kind: Any) -> str:
    k = safe_str(kind).lower()
    return k if k in ALLOWED_KINDS else "auto"


def _coerce_intent(intent: Any) -> str:
    i = safe_str(intent).lower()
    return i if i in ALLOWED_INTENTS else "find_relevant"


def _coerce_retrieval_mode(mode: Any) -> str:
    m = safe_str(mode).lower()
    return m if m in ALLOWED_RETRIEVAL_MODES else "hybrid"


def _coerce_answer_mode(mode: Any) -> str:
    m = safe_str(mode).lower()
    return m if m in ALLOWED_ANSWER_MODES else "default"


def _coerce_time_days(v: Any) -> Optional[int]:
    if v is None or safe_str(v) == "":
        return None
    try:
        n = int(v)
    except Exception:
        return None
    if n <= 0:
        return None
    return min(n, 3650)


def _coerce_limit(v: Any, intent: str) -> int:
    defaults = {
        "list": 25,
        "time_filtered_list": 25,
        "fact_lookup": 8,
        "current_rule": 8,
        "relation_lookup": 10,
        "explain_flow": 10,
        "find_relevant": 12,
    }
    default_limit = defaults.get(intent, 12)

    try:
        n = int(v)
        if n <= 0:
            return default_limit
        return min(n, 100)
    except Exception:
        return default_limit


def _fallback_detect_intent(question: str) -> tuple[str, bool, Optional[int], str]:
    q = safe_str(question).strip().lower()

    if not q:
        return "find_relevant", False, None, "semantic"

    if any(x in q for x in ["last week", "past week", "בשבוע האחרון", "שבוע אחרון"]):
        return "time_filtered_list", False, 7, "structured"

    if any(x in q for x in ["last month", "past month", "בחודש האחרון", "חודש אחרון"]):
        return "time_filtered_list", False, 30, "structured"

    if any(x in q for x in ["latest", "current", "recent", "עדכני", "העדכני", "נוכחי", "האחרון"]):
        return "current_rule", False, None, "structured"

    relation_markers = [
        "קשור", "קשורים", "קשורה", "שייך", "שייכת", "שייכים", "משתמש", "משתמשים",
        "אחראי", "אחראית", "אחראים", "related", "uses", "used", "belongs", "responsible", "connected"
    ]
    if any(x in q for x in relation_markers):
        return "relation_lookup", False, None, "hybrid"

    if q.endswith("?") and (
        q.startswith(("האם", "יש", "קיים", "קיימת", "קיימים", "קיימות"))
        or q.startswith(("is ", "are ", "does ", "do ", "did ", "was ", "were ", "can "))
    ):
        return "fact_lookup", False, None, "structured"

    if (
        q.startswith(("מהם", "מהן", "אילו", "איזה", "איזו"))
        or "רשימה" in q
        or "list" in q
        or "all " in q
    ):
        return "list", False, None, "structured"

    if (
        q.startswith(("איך", "כיצד", "למה", "מדוע"))
        or q.startswith(("how ", "why ", "explain ", "describe "))
    ):
        return "explain_flow", True, None, "hybrid"

    return "find_relevant", True, None, "hybrid"


def _load_corpus() -> Dict[str, List[str]]:
    path = Path(EXTRACTED_JSON_PATH)
    if not path.exists():
        return {k: [] for k in ALLOWED_KINDS if k != "auto"}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {k: [] for k in ALLOWED_KINDS if k != "auto"}

    items = payload.get("items") or {}
    corpus: Dict[str, List[str]] = {}

    for kind in [k for k in ALLOWED_KINDS if k != "auto"]:
        texts: List[str] = []
        for it in items.get(kind, []) or []:
            if isinstance(it, dict):
                texts.append(json.dumps(it, ensure_ascii=False))
        corpus[kind] = texts

    return corpus


_CORPUS = _load_corpus()


def _kind_score(kind: str, terms: List[str]) -> int:
    texts = _CORPUS.get(kind, [])
    if not texts:
        return 0

    joined = "\n".join(texts).lower()
    score = 0

    for t in terms:
        if t in joined:
            score += 10
            if f" {t} " in f" {joined} ":
                score += 2
            if f"/{t}" in joined:
                score += 2

    return score


def _best_kind_from_corpus(terms: List[str], intent: str) -> str:
    scores = {kind: _kind_score(kind, terms) for kind in [k for k in ALLOWED_KINDS if k != "auto"]}

    if intent == "explain_flow":
        scores["flows"] += 8
        scores["components"] += 5

    if intent == "relation_lookup":
        scores["components"] += 6
        scores["flows"] += 5
        scores["endpoints"] += 4

    best_kind = max(scores, key=scores.get) if scores else "auto"
    if scores.get(best_kind, 0) <= 0:
        if intent == "explain_flow":
            return "flows"
        if intent == "relation_lookup":
            return "components"
        return "auto"
    return best_kind


def _normalize_plan(raw: Dict[str, Any], question: str) -> StructuredQueryPlan:
    kind = _coerce_kind(raw.get("kind"))
    intent = _coerce_intent(raw.get("intent"))
    retrieval_mode = _coerce_retrieval_mode(raw.get("retrieval_mode"))
    answer_mode = _coerce_answer_mode(raw.get("answer_mode"))
    time_days = _coerce_time_days(raw.get("time_days"))
    want_explanation = bool(raw.get("want_explanation", False))
    strict_kind = bool(raw.get("strict_kind", False))

    entities = _dedupe([safe_str(x) for x in raw.get("entities", [])], limit=10)
    concepts = _dedupe([safe_str(x) for x in raw.get("concepts", [])], limit=10)
    text_must = _dedupe([safe_str(x) for x in raw.get("text_must", [])], limit=10)
    text_any = _dedupe([safe_str(x) for x in raw.get("text_any", [])], limit=20)

    if not text_any:
        text_any = _dedupe(_tokenize(question), limit=20)

    if kind == "auto":
        corpus_kind = _best_kind_from_corpus(text_any + concepts + entities, intent)
        if corpus_kind != "auto":
            kind = corpus_kind

    fields = raw.get("fields")
    if not isinstance(fields, list):
        fields = _KIND_FIELDS.get(kind)
    else:
        fields = [safe_str(x) for x in fields if safe_str(x)]
        if not fields:
            fields = _KIND_FIELDS.get(kind)

    if answer_mode == "default":
        if intent in {"list", "time_filtered_list"}:
            answer_mode = "pure_list"
        elif intent == "fact_lookup":
            answer_mode = "yes_no"
        elif intent == "current_rule":
            answer_mode = "concise_fact"
        elif intent == "relation_lookup":
            answer_mode = "relation_fact"
        elif intent == "explain_flow":
            answer_mode = "process_explanation"

    if kind in {"endpoints", "rules", "warnings", "components"} and intent in {
        "list", "fact_lookup", "current_rule", "time_filtered_list"
    }:
        strict_kind = True

    return StructuredQueryPlan(
        kind=kind,
        intent=intent,
        entities=entities,
        concepts=concepts,
        text_must=text_must,
        text_any=text_any,
        fields=fields,
        time_days=time_days,
        limit=_coerce_limit(raw.get("limit"), intent),
        want_explanation=want_explanation,
        retrieval_mode=retrieval_mode,
        answer_mode=answer_mode,
        strict_kind=strict_kind,
        sql_query=None,
        sql_params=[],
    )


def _get_llm() -> Optional[Cohere]:
    try:
        api_key = (os.getenv("COHERE_API_KEY") or "").strip()
        if not api_key:
            return None

        return Cohere(
            api_key=api_key,
            model=os.getenv("COHERE_LLM_MODEL", "command-r-plus-08-2024"),
            timeout=int(os.getenv("COHERE_TIMEOUT", "180")),
        )
    except Exception:
        return None


async def _llm_plan(question: str) -> Optional[StructuredQueryPlan]:
    llm = Settings.llm or _get_llm()
    if llm is None:
        return None

    schema_description = {
        "decisions": {"meaning": "documented technical or product decisions", "fields": _KIND_FIELDS["decisions"]},
        "rules": {"meaning": "rules, policies, guidelines, conventions, constraints", "fields": _KIND_FIELDS["rules"]},
        "warnings": {"meaning": "warnings, sensitive areas, risky areas, do-not-touch notes", "fields": _KIND_FIELDS["warnings"]},
        "changes": {"meaning": "important changes over time", "fields": _KIND_FIELDS["changes"]},
        "endpoints": {"meaning": "true API endpoints only, method/path style entries", "fields": _KIND_FIELDS["endpoints"]},
        "components": {"meaning": "components/modules with responsibilities", "fields": _KIND_FIELDS["components"]},
        "flows": {"meaning": "processes, workflows, step-by-step journeys", "fields": _KIND_FIELDS["flows"]},
    }

    prompt = f"""
You are planning retrieval over a structured documentation schema.

Return ONLY valid JSON in this exact shape:
{{
  "kind": "auto|decisions|rules|warnings|changes|endpoints|components|flows",
  "intent": "list|current_rule|time_filtered_list|explain_flow|fact_lookup|relation_lookup|find_relevant",
  "entities": [],
  "concepts": [],
  "text_must": [],
  "text_any": [],
  "fields": [],
  "time_days": null,
  "limit": 12,
  "want_explanation": false,
  "retrieval_mode": "structured|semantic|hybrid",
  "answer_mode": "default|pure_list|yes_no|concise_fact|relation_fact|process_explanation",
  "strict_kind": false
}}

Schema:
{json.dumps(schema_description, ensure_ascii=False, indent=2)}

Rules:
1. Choose ONE structured kind when the question clearly targets one type.
2. Use endpoints only for real API endpoints.
3. Use flows for process explanations.
4. Use components for component/module responsibility questions.
5. Use rules for policy/guideline questions.
6. Use decisions for decision questions.
7. Use warnings for sensitive/risky/do-not-touch questions.
8. Use changes for recent/updated-over-time questions.
9. Use relation_lookup for questions about what is related to what, who uses what, what belongs to what, or which items are connected.
10. Use auto only when there is no clear structured target.
11. retrieval_mode:
   - structured: structured data is enough
   - hybrid: structured helps, but semantic context may improve the answer
   - semantic: structured is not a good fit
12. answer_mode:
   - pure_list for clean typed lists
   - yes_no for yes/no questions
   - concise_fact for short factual answers
   - relation_fact for relation questions
   - process_explanation for process questions
13. strict_kind should be true only when the answer must stay inside one kind.
14. JSON only.

Question:
{question}
"""

    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a retrieval planner that returns JSON only."),
        ChatMessage(role=MessageRole.USER, content=prompt),
    ]

    try:
        if hasattr(llm, "achat"):
            resp = await asyncio.wait_for(llm.achat(messages), timeout=20)
        else:
            resp = await asyncio.wait_for(asyncio.to_thread(llm.chat, messages), timeout=20)

        txt = resp.message.content if getattr(resp, "message", None) else str(resp)
        raw = json.loads(_clean_json_text(txt))
        return _normalize_plan(raw, question)
    except Exception:
        return None


def _fallback_plan(question: str) -> StructuredQueryPlan:
    intent, want_explanation, time_days, retrieval_mode = _fallback_detect_intent(question)

    answer_mode = "default"
    if intent in {"list", "time_filtered_list"}:
        answer_mode = "pure_list"
    elif intent == "fact_lookup":
        answer_mode = "yes_no"
    elif intent == "current_rule":
        answer_mode = "concise_fact"
    elif intent == "relation_lookup":
        answer_mode = "relation_fact"
    elif intent == "explain_flow":
        answer_mode = "process_explanation"

    terms = _dedupe(_tokenize(question), limit=20)
    kind = _best_kind_from_corpus(terms, intent)

    strict_kind = kind in {"endpoints", "rules", "warnings", "components"} and intent in {
        "list", "fact_lookup", "current_rule", "time_filtered_list"
    }

    return StructuredQueryPlan(
        kind=kind,
        intent=intent,
        entities=[],
        concepts=[],
        text_must=[],
        text_any=terms,
        fields=_KIND_FIELDS.get(kind),
        time_days=time_days,
        limit=_coerce_limit(None, intent),
        want_explanation=want_explanation,
        retrieval_mode=retrieval_mode,
        answer_mode=answer_mode,
        strict_kind=strict_kind,
        sql_query=None,
        sql_params=[],
    )


async def plan_structured_query(question: str) -> StructuredQueryPlan:
    q = safe_str(question)

    if not q:
        return StructuredQueryPlan(
            kind="auto",
            intent="find_relevant",
            retrieval_mode="semantic",
            answer_mode="default",
            strict_kind=False,
            limit=10,
        )

    plan = await _llm_plan(q)
    if plan is not None:
        return plan

    return _fallback_plan(q)