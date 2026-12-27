from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.cohere import Cohere

from doc_search import find_md_files, guess_tool, words

load_dotenv()


@dataclass(frozen=True)
class Cfg:
    out_file: str = os.getenv("EXTRACT_OUT_FILE", "extracted_items.json")
    max_chars_per_file: int = int(os.getenv("EXTRACT_MAX_CHARS_PER_FILE", "80000"))
    cohere_model: str = os.getenv("COHERE_LLM_MODEL", "command-a-03-2025")
    timeout: int = int(os.getenv("COHERE_TIMEOUT", "180"))
    max_retries: int = int(os.getenv("EXTRACT_LLM_RETRIES", "3"))
    retry_sleep_sec: float = float(os.getenv("EXTRACT_LLM_RETRY_SLEEP", "2"))
    chunk_chars: int = int(os.getenv("EXTRACT_CHUNK_CHARS", "9000"))
    chunk_overlap: int = int(os.getenv("EXTRACT_CHUNK_OVERLAP", "1200"))


CFG = Cfg()
VALID_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}

SYSTEM = """את/ה מסייע/ת לחלץ מידע מובנה מתוך קבצי Markdown של פרויקט תוכנה.

החזר/י JSON בלבד, ללא שום טקסט נוסף, לפי הסכמה הזו בדיוק:

{
  "decisions": [
    {
      "title": str,
      "summary": str,
      "tags": [str],
      "source": {"tool": str, "file": str, "section": str, "line": int}
    }
  ],
  "rules": [
    {
      "rule": str,
      "scope": str,
      "notes": str,
      "source": {"tool": str, "file": str, "section": str, "line": int}
    }
  ],
  "warnings": [
    {
      "area": str,
      "message": str,
      "severity": str,
      "source": {"tool": str, "file": str, "section": str, "line": int}
    }
  ],
  "changes": [
    {
      "title": str,
      "summary": str,
      "tags": [str],
      "source": {"tool": str, "file": str, "section": str, "line": int}
    }
  ],
  "endpoints": [
    {
      "method": str,
      "path": str,
      "resource": str,
      "purpose": str,
      "auth_required": str,
      "source": {"tool": str, "file": str, "section": str, "line": int}
    }
  ],
  "components": [
    {
      "name": str,
      "kind": str,
      "responsibility": str,
      "related_area": str,
      "tags": [str],
      "source": {"tool": str, "file": str, "section": str, "line": int}
    }
  ],
  "flows": [
    {
      "name": str,
      "summary": str,
      "steps": [str],
      "related_components": [str],
      "related_endpoints": [str],
      "tags": [str],
      "source": {"tool": str, "file": str, "section": str, "line": int}
    }
  ]
}

כללים חשובים:
- אל תמציא/י מידע שלא מופיע בטקסט.
- החזר/י כמה פריטים שצריך. אין מגבלת "3 פריטים".
- אם יש רשימות, שלבים, headings או bullets – נסה/י למצות מהם את כל הפריטים הרלוונטיים.
- "warnings" כוללים גם ניסוחים עקיפים כמו:
  sensitive, risky, do not change, do not touch, critical, protected, guarded, admin only, restricted, fragile.
- "changes" כוללים גם שינויי schema, rename, add/remove field, refactor חשוב, breaking change, migration, update to DB/API/model.
- "components" כוללים components, pages, hooks, contexts, services, controllers, repositories, guards, middleware, reducers, forms.
- "flows" כוללים תהליכים כמו login, register, create ticket, auth flow, navigation flow, dashboard flow, role/permission flow.
- "changes" הם רק שינויים שכבר בוצעו. תוכניות עתידיות (Roadmap / Future) אינן changes ואינן decisions.
- אל תסיק/י flow או component שלא מתוארים בטקסט במפורש.
- endpoint חייב לכלול method תקין ו-path שמתחיל ב-/, ושניהם חייבים להופיע יחד בטקסט.
- נתיבי דפים בצד הלקוח (Routing, למשל /login או /dashboard) אינם endpoints.
- אם יש הנחיה לגבי RTL / direction: rtl / right-to-left – החזר/י rule מתאים.
- section צריך להיות heading אם אפשר, ולא סתם "chunk".
- line יכול להיות משוער אם אין דרך מדויקת.
"""

USER_TMPL = (
    "tool: {tool}\n"
    "file: {file}\n"
    "section hint: {section_hint}\n"
    "chunk label: {chunk_label}\n\n"
    "text:\n```md\n{text}\n```\n\n"
    "חלץ/י אך ורק מידע שמופיע בטקסט הזה.\n"
    "החזר/י JSON בלבד."
)


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def iso_from_mtime(p: Path) -> str:
    ts = p.stat().st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def safe_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v).strip()


def _clean_json_text(s: str) -> str:
    s = (s or "").strip()

    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    if s.lower().startswith("json"):
        s = s[4:].strip()

    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last != -1 and last > first:
        s = s[first:last + 1]

    return s


def _require_env(name: str) -> str:
    v = (os.getenv(name) or "").strip()
    if not v:
        raise RuntimeError(f"Missing {name} in .env")
    return v


def _init_llm() -> None:
    key = _require_env("COHERE_API_KEY")
    Settings.llm = Cohere(
        api_key=key,
        model=CFG.cohere_model,
        timeout=CFG.timeout,
        temperature=0.0,
    )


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


def drop_ungrounded(items: Dict[str, List[Dict[str, Any]]], texts: Dict[str, str]) -> Dict[str, List[Dict[str, Any]]]:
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


def merge_chunk_results(results: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    merged: Dict[str, List[Dict[str, Any]]] = {
        "decisions": [],
        "rules": [],
        "warnings": [],
        "changes": [],
        "endpoints": [],
        "components": [],
        "flows": [],
    }

    seen = set()

    def sig(cat: str, it: Dict[str, Any]):
        src = it.get("source") if isinstance(it.get("source"), dict) else {}
        return (
            cat,
            endpoint_key(it) if cat == "endpoints" else safe_str(it.get("title") or it.get("name") or it.get("rule") or it.get("message") or it.get("summary") or it.get("path")),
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


def refresh_existing() -> None:
    """עדכון extracted_items.json בלי LLM: endpoints מחדש מהמסמכים, וניקוי פריטים לא מבוססים."""
    path = Path(CFG.out_file)
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload["items"]
    observed: Dict[str, str] = {}

    for lst in items.values():
        for it in lst:
            src = it.setdefault("source", {})
            src["file"] = safe_str(src.get("file")).replace("\\", "/")
            observed.setdefault(src["file"], safe_str(it.get("observed_at")))

    texts: Dict[str, str] = {}
    fresh_endpoints: List[Dict[str, Any]] = []
    for p in find_md_files():
        file_str = p.as_posix()
        text = p.read_text(encoding="utf-8", errors="ignore")
        texts[file_str] = text
        title = extract_first_heading(text)
        # אזהרות שזוהו אוטומטית בגרסה קודמת מסומנות בכותרת המסמך כ-area
        items["warnings"] = [
            w for w in items["warnings"] if not (w["source"]["file"] == file_str and w.get("area") == title)
        ]
        found = inject_endpoints_from_text(text, guess_tool(p), file_str, title)
        new_items = found + inject_warning_items_from_text(text, guess_tool(p), file_str, title)
        for it in new_items:
            it["observed_at"] = observed.get(file_str) or iso_from_mtime(p)
        fresh_endpoints.extend(found)
        items["warnings"].extend(new_items[len(found):])

    items["endpoints"] = fresh_endpoints
    payload["items"] = drop_ungrounded(merge_chunk_results([items]), texts)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for cat, lst in payload["items"].items():
        print(f" - {cat}: {len(lst)}")


def normalize_categories(raw: Dict[str, Any], tool: str, file_str: str, section_hint: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {
        "decisions": [],
        "rules": [],
        "warnings": [],
        "changes": [],
        "endpoints": [],
        "components": [],
        "flows": [],
    }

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


def _resp_to_text(resp: Any) -> str:
    if resp is None:
        return ""

    message = getattr(resp, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    txt = item.get("text") or item.get("content") or ""
                    if txt:
                        parts.append(str(txt))
                else:
                    txt = getattr(item, "text", None)
                    if txt:
                        parts.append(str(txt))
            joined = "\n".join([p for p in parts if p]).strip()
            if joined:
                return joined

    text = getattr(resp, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    response_text = getattr(resp, "response", None)
    if isinstance(response_text, str) and response_text.strip():
        return response_text.strip()

    return str(resp).strip()


def repair_json_with_llm(bad_json_text: str) -> Dict[str, Any]:
    llm = Settings.llm
    if llm is None:
        raise RuntimeError("LLM is not initialized")

    repair_system = """You repair invalid JSON.
Return ONLY valid JSON.
Do not add explanations.
Do not remove information unless required to make the JSON valid.
The output must be a single valid JSON object."""
    
    repair_user = (
        "The following text was intended to be JSON but is invalid.\n"
        "Fix it and return ONLY valid JSON.\n\n"
        f"{bad_json_text}"
    )

    resp = llm.chat(
        [
            ChatMessage(role=MessageRole.SYSTEM, content=repair_system),
            ChatMessage(role=MessageRole.USER, content=repair_user),
        ]
    )

    repaired_text = _clean_json_text(_resp_to_text(resp))
    if not repaired_text:
        raise RuntimeError("LLM repair returned empty response")

    return json.loads(repaired_text)


def call_llm_extract(tool: str, file_path: str, section_hint: str, chunk_label: str, text: str) -> Dict[str, Any]:
    llm = Settings.llm
    if llm is None:
        raise RuntimeError("LLM is not initialized")

    user = USER_TMPL.format(
        tool=tool,
        file=file_path,
        section_hint=section_hint,
        chunk_label=chunk_label,
        text=text,
    )

    last_err: Exception | None = None

    for attempt in range(1, CFG.max_retries + 1):
        try:
            print(f"➡️ BEFORE LLM | file={file_path} | chunk={chunk_label} | attempt={attempt}")

            resp = llm.chat(
                [
                    ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM),
                    ChatMessage(role=MessageRole.USER, content=user),
                ]
            )

            print(f"⬅️ AFTER LLM | file={file_path} | chunk={chunk_label} | attempt={attempt}")

            resp_text = _resp_to_text(resp)
            cleaned = _clean_json_text(resp_text)

            if not cleaned:
                raise RuntimeError(f"Empty LLM response on attempt {attempt}")

            try:
                parsed = json.loads(cleaned)
                print(f"✅ JSON PARSED | file={file_path} | chunk={chunk_label}")
                return parsed

            except json.JSONDecodeError as je:
                print(f"🔧 INVALID JSON, TRYING REPAIR | file={file_path} | chunk={chunk_label} | attempt={attempt} | {repr(je)}")
                parsed = repair_json_with_llm(cleaned)
                print(f"✅ JSON REPAIRED | file={file_path} | chunk={chunk_label}")
                return parsed

        except Exception as e:
            last_err = e
            print(f"⚠️ LLM ERROR | file={file_path} | chunk={chunk_label} | attempt={attempt} | {repr(e)}")
            if attempt < CFG.max_retries:
                time.sleep(CFG.retry_sleep_sec)

    raise RuntimeError(f"Structured extraction failed after {CFG.max_retries} attempts: {repr(last_err)}")


def main() -> None:
    _init_llm()

    md_files = find_md_files()
    failed: List[str] = []
    texts: Dict[str, str] = {}
    print(f"📄 Found {len(md_files)} markdown files")

    merged: Dict[str, List[Dict[str, Any]]] = {
        "decisions": [],
        "rules": [],
        "warnings": [],
        "changes": [],
        "endpoints": [],
        "components": [],
        "flows": [],
    }
    sources_map: Dict[str, Dict[str, Any]] = {}

    for i, p in enumerate(md_files, 1):
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if not text.strip():
                print(f"⚠️ Skipping empty file: {p}")
                continue

            if len(text) > CFG.max_chars_per_file:
                text = text[:CFG.max_chars_per_file]

            tool = guess_tool(p)
            file_str = p.as_posix()
            texts[file_str] = text
            observed_at = iso_from_mtime(p)
            section_hint = extract_first_heading(text)

            chunks = chunk_text(text, CFG.chunk_chars, CFG.chunk_overlap)
            print(f"🧩 {file_str} -> {len(chunks)} chunks")

            chunk_results: List[Dict[str, Any]] = []

            for idx, chunk in enumerate(chunks, 1):
                raw = call_llm_extract(
                    tool=tool,
                    file_path=file_str,
                    section_hint=section_hint,
                    chunk_label=f"{idx}/{len(chunks)}",
                    text=chunk,
                )
                normalized = normalize_categories(raw, tool, file_str, section_hint)
                chunk_results.append(normalized)

            merged_file = merge_chunk_results(chunk_results)

            rtl_item = inject_rtl_rule_if_present(text, tool, file_str, section_hint)
            if rtl_item:
                merged_file["rules"].append(rtl_item)

            merged_file["warnings"].extend(
                inject_warning_items_from_text(text, tool, file_str, section_hint)
            )
            merged_file["endpoints"] = normalize_endpoints(
                inject_endpoints_from_text(text, tool, file_str, section_hint) + merged_file["endpoints"]
            )

            for cat, lst in merged_file.items():
                for it in lst:
                    it["observed_at"] = observed_at
                    merged[cat].append(it)

            if tool not in sources_map:
                sources_map[tool] = {"tool": tool, "root_path": str(p.parent), "files": []}

            sources_map[tool]["files"].append(
                {
                    "path": file_str,
                    "last_modified": observed_at,
                    "hash": sha256_text(text),
                }
            )

            print(f"✅ [{i}/{len(md_files)}] {file_str}")

        except Exception as e:
            print(f"⚠️ Failed to process {p}: {repr(e)}")
            traceback.print_exc()
            failed.append(str(p))

    if failed:
        # לא דורסים קובץ תקין בתוצאה חלקית
        raise SystemExit(f"❌ החילוץ נכשל עבור: {', '.join(failed)}. {CFG.out_file} לא עודכן.")

    merged = drop_ungrounded(merge_chunk_results([merged]), texts)

    payload = {
        "schema_version": "1.1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources": list(sources_map.values()),
        "items": merged,
    }

    Path(CFG.out_file).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n💾 Wrote structured data to: {CFG.out_file}")
    for cat, lst in merged.items():
        print(f" - {cat}: {len(lst)}")


if __name__ == "__main__":
    if "--refresh" in sys.argv:
        refresh_existing()
    else:
        main()
