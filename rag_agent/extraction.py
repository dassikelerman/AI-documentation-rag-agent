"""עיבוד הפריטים המובנים בלי מודל: זיהוי לפי כללים, איחוד, וסינון פריטים שלא כתובים בתיעוד.

הקריאה למודל עצמה נמצאת ב-scripts/extract_items.py.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from rag_agent.models import ItemKind
from rag_agent.retrieval.lexical import words
from rag_agent.text_utils import safe_str

VALID_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}

Items = Dict[str, List[Dict[str, Any]]]


def empty_items() -> Items:
    return {kind.value: [] for kind in ItemKind}


def extract_first_heading(text: str) -> str:
    m = re.search(r"^\s*#\s+(.+?)\s*$", text, flags=re.MULTILINE)
    return m.group(1).strip() if m else ""


def chunk_text(text: str, max_chars: int, overlap: int) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        target_end = min(start + max_chars, n)
        piece = text[start:target_end]

        split_at = piece.rfind("\n## ")
        if split_at < int(max_chars * 0.5):
            split_at = piece.rfind("\n# ")
        if split_at < int(max_chars * 0.5):
            split_at = piece.rfind("\n")

        if split_at > int(max_chars * 0.5):
            end = start + split_at
        else:
            end = target_end

        min_advance = max(400, max_chars // 2)
        if end - start < min_advance:
            end = min(start + max_chars, n)

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = start + min_advance

        start = min(next_start, n)

    return chunks


def _ensure_source(it: Dict[str, Any], tool: str, file_str: str, section_hint: str = "") -> None:
    src = it.get("source") if isinstance(it.get("source"), dict) else {}
    src.setdefault("tool", tool)
    src.setdefault("file", file_str)
    src.setdefault("section", section_hint or "")
    src.setdefault("line", 1)
    it["source"] = src


def endpoint_key(it: Dict[str, Any]) -> tuple:
    """method + path, כאשר :id ו-:ticketId נחשבים לאותו פרמטר."""
    path = re.sub(r":\w+|\{\w+\}", ":param", safe_str(it.get("path")).rstrip("/"))
    return safe_str(it.get("method")).upper(), path


def normalize_endpoints(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key: Dict[tuple, Dict[str, Any]] = {}

    for it in items:
        if not isinstance(it, dict):
            continue

        method = safe_str(it.get("method")).upper()
        path = safe_str(it.get("path"))
        if method not in VALID_METHODS or not path.startswith("/") or " " in path:
            continue

        it["method"] = method
        it["path"] = path
        for field in ("resource", "purpose", "auth_required"):
            it[field] = safe_str(it.get(field))

        kept = by_key.setdefault(endpoint_key(it), it)
        for field in ("resource", "purpose", "auth_required"):
            kept[field] = kept[field] or it[field]

    return list(by_key.values())


def inject_rtl_rule_if_present(text: str, tool: str, file_str: str, section_hint: str) -> Dict[str, Any] | None:
    tl = text.lower()
    if any(x in tl for x in ["rtl", "direction: rtl", "right-to-left", "right to left"]):
        return {
            "rule": "יש הנחיה לתמיכה ב-RTL בממשק.",
            "scope": "ui",
            "notes": "נמצא אזכור ל-RTL בתיעוד.",
            "source": {"tool": tool, "file": file_str, "section": section_hint or "auto-detected", "line": 1},
        }
    return None


def inject_warning_items_from_text(text: str, tool: str, file_str: str, section_hint: str) -> List[Dict[str, Any]]:
    """רק אזהרות מפורשות. כותרות, שורות טבלה והרשאות רגילות (admin only) אינן אזהרה."""
    out: List[Dict[str, Any]] = []
    pattern = r"\b(do not (touch|change|modify)|don't (touch|change|modify)|sensitive|critical|risky|fragile)\b"
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith(("#", "|", "```")):
            continue
        if re.search(pattern, ln, flags=re.IGNORECASE):
            out.append(
                {
                    "area": section_hint or "general",
                    "message": ln.strip("-* \t")[:250],
                    "severity": "high",
                    "source": {"tool": tool, "file": file_str, "section": section_hint or "auto-detected", "line": 1},
                }
            )
    return out[:12]


def inject_endpoints_from_text(text: str, tool: str, file_str: str, section_hint: str) -> List[Dict[str, Any]]:
    """מזהה endpoints בלי LLM: שורות `GET /x` - תיאור, ושורות טבלה | תיאור | GET | `/x` |."""
    out: List[Dict[str, Any]] = []
    section = group = section_hint
    methods = "|".join(sorted(VALID_METHODS))

    for line_no, line in enumerate(text.splitlines(), 1):
        ln = line.strip()
        heading = re.match(r"#{1,6}\s+(.+)$", ln)
        bold = re.match(r"\*\*(.+?)\*\*$", ln)
        if heading:
            section = group = heading.group(1).strip()
            continue
        if bold:
            group = bold.group(1).strip()
            continue

        m = re.search(rf"\b({methods})\b[\s`|]+(/[\w\-/:{{}}]*)", ln)
        if not m:
            continue
        if ln.startswith("|"):
            purpose = ln.strip("|").split("|")[0].strip(" `")
        else:
            purpose = ln[m.end():].strip(" `-–—:")
        out.append(
            {
                "method": m.group(1),
                "path": m.group(2),
                "resource": re.sub(r"\s*\(.*?\)", "", group),
                "purpose": purpose,
                "auth_required": "admin only" if "admin only" in group.lower() else "",
                "source": {"tool": tool, "file": file_str, "section": section, "line": line_no},
            }
        )

    return out


def drop_ungrounded(items: Items, texts: Dict[str, str]) -> Items:
    """מסיר פריטים שה-LLM הסיק ואינם כתובים בתיעוד, או שסווגו לסוג הלא נכון."""
    everything = "\n".join(texts.values())
    known_words = set(words(everything))
    real_endpoints = {
        endpoint_key(e) for t in texts.values() for e in inject_endpoints_from_text(t, "", "", "")
    }

    def section(it: Dict[str, Any]) -> str:
        return safe_str((it.get("source") or {}).get("section")).lower()

    def base_name(name: Any) -> str:
        return re.sub(r"\.tsx?$", "", safe_str(name))

    def exists(name: Any) -> bool:
        parts = re.findall(r"[a-z0-9\u0590-\u05FF]+", base_name(name).lower())
        return bool(parts) and all(p in known_words for p in parts)

    components: Dict[str, Dict[str, Any]] = {}
    for it in items.get("components", []):
        if not exists(it.get("name")):
            continue
        it["name"] = base_name(it["name"])
        kept = components.setdefault(it["name"], it)
        extra = safe_str(it.get("responsibility"))
        if kept is not it and extra and extra not in safe_str(kept.get("responsibility")):
            kept["responsibility"] = f"{safe_str(kept.get('responsibility'))}; {extra}".strip("; ")

    return {
        **items,
        "endpoints": [e for e in items.get("endpoints", []) if endpoint_key(e) in real_endpoints],
        "components": list(components.values()),
        "flows": [
            f for f in items.get("flows", [])
            if all(exists(c) for c in f.get("related_components") or [])
        ],
        "changes": [c for c in items.get("changes", []) if not re.search(r"future|roadmap|עתיד", section(c))],
        "rules": [r for r in items.get("rules", []) if "database schema" not in safe_str(r.get("scope")).lower()],
    }


def _item_name(it: Dict[str, Any]) -> str:
    fields = ("title", "name", "rule", "message", "summary", "path")
    return safe_str(next((it[f] for f in fields if it.get(f)), ""))


def merge_chunk_results(results: List[Dict[str, Any]]) -> Items:
    merged = empty_items()

    seen = set()

    def sig(cat: str, it: Dict[str, Any]):
        src = it.get("source") if isinstance(it.get("source"), dict) else {}
        return (
            cat,
            endpoint_key(it) if cat == ItemKind.ENDPOINTS else _item_name(it),
            safe_str(src.get("file")),
            safe_str(src.get("section")),
        )

    for res in results:
        if not isinstance(res, dict):
            continue
        for cat in merged.keys():
            lst = res.get(cat, [])
            if not isinstance(lst, list):
                continue
            for it in lst:
                if not isinstance(it, dict):
                    continue
                s = sig(cat, it)
                if not s[1] or s in seen:
                    continue
                seen.add(s)
                merged[cat].append(it)

    merged["endpoints"] = normalize_endpoints(merged["endpoints"])
    return merged


def normalize_categories(raw: Dict[str, Any], tool: str, file_str: str, section_hint: str) -> Items:
    result = empty_items()

    if not isinstance(raw, dict):
        return result

    for cat in result.keys():
        lst = raw.get(cat, [])
        if not isinstance(lst, list):
            continue
        for it in lst:
            if not isinstance(it, dict):
                continue
            _ensure_source(it, tool, file_str, section_hint)
            result[cat].append(it)

    result["endpoints"] = normalize_endpoints(result["endpoints"])
    return result
