"""מחלץ מהתיעוד פריטים מובנים לקובץ extracted_items.json.

python scripts/extract_items.py             חילוץ מלא בעזרת המודל, דורש .env
python scripts/extract_items.py --refresh   רענון endpoints ואזהרות וניקוי פריטים, בלי מודל
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core import Settings

from rag_agent.extraction import (
    Items,
    chunk_text,
    drop_ungrounded,
    empty_items,
    extract_first_heading,
    inject_endpoints_from_text,
    inject_rtl_rule_if_present,
    inject_warning_items_from_text,
    merge_chunk_results,
    normalize_categories,
    normalize_endpoints,
)
from rag_agent.llm import chat_messages, configure_llama_index, json_text, parse_json
from rag_agent.prompts import EXTRACT_SYSTEM, EXTRACT_USER, JSON_REPAIR_SYSTEM, JSON_REPAIR_USER
from rag_agent.retrieval.markdown import display_path, find_md_files, guess_tool
from rag_agent.settings import settings
from rag_agent.text_utils import safe_str


def _modified_at(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _ask_llm(system: str, user: str) -> str:
    text = safe_str(Settings.llm.chat(chat_messages(system, user)).message.content)
    if not text:
        raise RuntimeError("Empty LLM response")
    return text


def _extract_chunk(**fields: str) -> Dict[str, Any]:
    where = f"{fields['file']} | chunk {fields['chunk_label']}"
    last: Exception | None = None
    for attempt in range(1, settings.extract_attempts + 1):
        try:
            text = _ask_llm(EXTRACT_SYSTEM, EXTRACT_USER.format(**fields))
            try:
                return parse_json(text)
            except ValueError as e:
                print(f"🔧 INVALID JSON, TRYING REPAIR | {where} | {e!r}")
                return parse_json(_ask_llm(JSON_REPAIR_SYSTEM, JSON_REPAIR_USER.format(text=json_text(text))))
        except Exception as e:
            last = e
            print(f"⚠️ LLM ERROR | {where} | attempt={attempt} | {e!r}")
            if attempt < settings.extract_attempts:
                time.sleep(settings.extract_retry_delay)
    raise RuntimeError(f"Structured extraction failed after {settings.extract_attempts} attempts: {last!r}")


def _extract_file(path: Path, text: str) -> Items:
    tool, file, title = guess_tool(path), display_path(path), extract_first_heading(text)
    chunks = chunk_text(text, settings.extract_chunk_chars, settings.extract_chunk_overlap)
    print(f"🧩 {file} -> {len(chunks)} chunks")

    results = []
    for n, chunk in enumerate(chunks, 1):
        raw = _extract_chunk(
            tool=tool, file=file, section_hint=title, chunk_label=f"{n}/{len(chunks)}", text=chunk
        )
        results.append(normalize_categories(raw, tool, file, title))
    items = merge_chunk_results(results)

    # מה שאפשר לזהות לפי כללים לא תלוי במודל
    rtl_rule = inject_rtl_rule_if_present(text, tool, file, title)
    if rtl_rule:
        items["rules"].append(rtl_rule)
    items["warnings"].extend(inject_warning_items_from_text(text, tool, file, title))
    items["endpoints"] = normalize_endpoints(
        inject_endpoints_from_text(text, tool, file, title) + items["endpoints"]
    )
    for found in items.values():
        for item in found:
            item["observed_at"] = _modified_at(path)
    return items


def _save(payload: Dict[str, Any]) -> None:
    settings.items_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 Wrote {settings.items_path}")
    for kind, found in payload["items"].items():
        print(f" - {kind}: {len(found)}")


def extract_all() -> None:
    configure_llama_index(timeout=settings.extract_timeout)
    merged = empty_items()
    texts: Dict[str, str] = {}
    sources: Dict[str, Dict[str, Any]] = {}
    failed: List[str] = []

    for path in find_md_files():
        file, tool = display_path(path), guess_tool(path)
        text = path.read_text(encoding="utf-8", errors="ignore")[:settings.extract_max_chars_per_file]
        if not text.strip():
            continue
        try:
            for kind, found in _extract_file(path, text).items():
                merged[kind].extend(found)
        except Exception:
            traceback.print_exc()
            failed.append(file)
            continue
        texts[file] = text
        source = sources.setdefault(
            tool, {"tool": tool, "root_path": display_path(path.parent), "files": []}
        )
        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        source["files"].append(
            {"path": file, "last_modified": _modified_at(path), "hash": f"sha256:{digest}"}
        )
        print(f"✅ {file}")

    if failed:
        # לא דורסים קובץ תקין בתוצאה חלקית
        raise SystemExit(f"❌ החילוץ נכשל עבור: {', '.join(failed)}. {settings.items_path.name} לא עודכן.")

    _save(
        {
            "schema_version": "1.1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources": list(sources.values()),
            "items": drop_ungrounded(merge_chunk_results([merged]), texts),
        }
    )


def refresh_existing() -> None:
    payload = json.loads(settings.items_path.read_text(encoding="utf-8"))
    items: Items = payload["items"]
    observed: Dict[str, str] = {}
    for found in items.values():
        for item in found:
            source = item.setdefault("source", {})
            source["file"] = safe_str(source.get("file")).replace("\\", "/")
            observed.setdefault(source["file"], safe_str(item.get("observed_at")))

    texts: Dict[str, str] = {}
    items["endpoints"] = []
    for path in find_md_files():
        file, tool = display_path(path), guess_tool(path)
        text = texts[file] = path.read_text(encoding="utf-8", errors="ignore")
        title = extract_first_heading(text)
        # אזהרות שזוהו לפי כללים מסומנות בכותרת המסמך כ-area, והן מזוהות כאן מחדש
        items["warnings"] = [
            w for w in items["warnings"] if not (w["source"]["file"] == file and w.get("area") == title)
        ]
        endpoints = inject_endpoints_from_text(text, tool, file, title)
        warnings = inject_warning_items_from_text(text, tool, file, title)
        for item in endpoints + warnings:
            item["observed_at"] = observed.get(file) or _modified_at(path)
        items["endpoints"].extend(endpoints)
        items["warnings"].extend(warnings)

    payload["items"] = drop_ungrounded(merge_chunk_results([items]), texts)
    _save(payload)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    refresh_existing() if "--refresh" in sys.argv else extract_all()
