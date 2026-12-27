from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from doc_search import match_count, query_terms, term_set


ALLOWED_TABLES = {
    "decisions",
    "rules",
    "warnings",
    "changes",
    "endpoints",
    "components",
    "flows",
}


def safe_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v).strip()


def _cutoff_iso(days: int) -> str:
    dt = datetime.now(timezone.utc) - timedelta(days=days)
    return dt.isoformat()


@dataclass
class StructuredStore:
    conn: sqlite3.Connection

    @classmethod
    def load(cls, json_path: str) -> "StructuredStore":
        path = Path(json_path)
        if not path.exists():
            raise FileNotFoundError(f"Structured JSON not found: {json_path}")

        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("items") or {}

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.row_factory = sqlite3.Row

        store = cls(conn=conn)
        store._create_tables()
        store._insert_items(items)
        return store

    def _create_tables(self) -> None:
        cur = self.conn.cursor()

        cur.execute("""
        CREATE TABLE decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            summary TEXT,
            tags_json TEXT,
            observed_at TEXT,
            tool TEXT,
            file TEXT,
            section TEXT,
            line INTEGER,
            raw_json TEXT
        )
        """)

        cur.execute("""
        CREATE TABLE rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rule TEXT,
            scope TEXT,
            notes TEXT,
            observed_at TEXT,
            tool TEXT,
            file TEXT,
            section TEXT,
            line INTEGER,
            raw_json TEXT
        )
        """)

        cur.execute("""
        CREATE TABLE warnings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            area TEXT,
            message TEXT,
            severity TEXT,
            observed_at TEXT,
            tool TEXT,
            file TEXT,
            section TEXT,
            line INTEGER,
            raw_json TEXT
        )
        """)

        cur.execute("""
        CREATE TABLE changes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            summary TEXT,
            tags_json TEXT,
            observed_at TEXT,
            tool TEXT,
            file TEXT,
            section TEXT,
            line INTEGER,
            raw_json TEXT
        )
        """)

        cur.execute("""
        CREATE TABLE endpoints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            method TEXT,
            path TEXT,
            resource TEXT,
            purpose TEXT,
            auth_required TEXT,
            observed_at TEXT,
            tool TEXT,
            file TEXT,
            section TEXT,
            line INTEGER,
            raw_json TEXT
        )
        """)

        cur.execute("""
        CREATE TABLE components (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            kind TEXT,
            responsibility TEXT,
            related_area TEXT,
            tags_json TEXT,
            observed_at TEXT,
            tool TEXT,
            file TEXT,
            section TEXT,
            line INTEGER,
            raw_json TEXT
        )
        """)

        cur.execute("""
        CREATE TABLE flows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            summary TEXT,
            steps_json TEXT,
            related_components_json TEXT,
            related_endpoints_json TEXT,
            tags_json TEXT,
            observed_at TEXT,
            tool TEXT,
            file TEXT,
            section TEXT,
            line INTEGER,
            raw_json TEXT
        )
        """)

        self.conn.commit()

    def _insert_items(self, items: Dict[str, Any]) -> None:
        cur = self.conn.cursor()

        for it in items.get("decisions", []) or []:
            src = it.get("source") or {}
            cur.execute("""
                INSERT INTO decisions(title, summary, tags_json, observed_at, tool, file, section, line, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                safe_str(it.get("title")),
                safe_str(it.get("summary")),
                json.dumps(it.get("tags") or [], ensure_ascii=False),
                safe_str(it.get("observed_at")),
                safe_str(src.get("tool")),
                safe_str(src.get("file")),
                safe_str(src.get("section")),
                int(src.get("line") or 1),
                json.dumps(it, ensure_ascii=False),
            ))

        for it in items.get("rules", []) or []:
            src = it.get("source") or {}
            cur.execute("""
                INSERT INTO rules(rule, scope, notes, observed_at, tool, file, section, line, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                safe_str(it.get("rule")),
                safe_str(it.get("scope")),
                safe_str(it.get("notes")),
                safe_str(it.get("observed_at")),
                safe_str(src.get("tool")),
                safe_str(src.get("file")),
                safe_str(src.get("section")),
                int(src.get("line") or 1),
                json.dumps(it, ensure_ascii=False),
            ))

        for it in items.get("warnings", []) or []:
            src = it.get("source") or {}
            cur.execute("""
                INSERT INTO warnings(area, message, severity, observed_at, tool, file, section, line, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                safe_str(it.get("area")),
                safe_str(it.get("message")),
                safe_str(it.get("severity")),
                safe_str(it.get("observed_at")),
                safe_str(src.get("tool")),
                safe_str(src.get("file")),
                safe_str(src.get("section")),
                int(src.get("line") or 1),
                json.dumps(it, ensure_ascii=False),
            ))

        for it in items.get("changes", []) or []:
            src = it.get("source") or {}
            cur.execute("""
                INSERT INTO changes(title, summary, tags_json, observed_at, tool, file, section, line, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                safe_str(it.get("title")),
                safe_str(it.get("summary")),
                json.dumps(it.get("tags") or [], ensure_ascii=False),
                safe_str(it.get("observed_at")),
                safe_str(src.get("tool")),
                safe_str(src.get("file")),
                safe_str(src.get("section")),
                int(src.get("line") or 1),
                json.dumps(it, ensure_ascii=False),
            ))

        for it in items.get("endpoints", []) or []:
            src = it.get("source") or {}
            cur.execute("""
                INSERT INTO endpoints(method, path, resource, purpose, auth_required, observed_at, tool, file, section, line, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                safe_str(it.get("method")).upper(),
                safe_str(it.get("path")),
                safe_str(it.get("resource")),
                safe_str(it.get("purpose")),
                safe_str(it.get("auth_required")),
                safe_str(it.get("observed_at")),
                safe_str(src.get("tool")),
                safe_str(src.get("file")),
                safe_str(src.get("section")),
                int(src.get("line") or 1),
                json.dumps(it, ensure_ascii=False),
            ))

        for it in items.get("components", []) or []:
            src = it.get("source") or {}
            cur.execute("""
                INSERT INTO components(name, kind, responsibility, related_area, tags_json, observed_at, tool, file, section, line, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                safe_str(it.get("name")),
                safe_str(it.get("kind")),
                safe_str(it.get("responsibility")),
                safe_str(it.get("related_area")),
                json.dumps(it.get("tags") or [], ensure_ascii=False),
                safe_str(it.get("observed_at")),
                safe_str(src.get("tool")),
                safe_str(src.get("file")),
                safe_str(src.get("section")),
                int(src.get("line") or 1),
                json.dumps(it, ensure_ascii=False),
            ))

        for it in items.get("flows", []) or []:
            src = it.get("source") or {}
            cur.execute("""
                INSERT INTO flows(name, summary, steps_json, related_components_json, related_endpoints_json, tags_json, observed_at, tool, file, section, line, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                safe_str(it.get("name")),
                safe_str(it.get("summary")),
                json.dumps(it.get("steps") or [], ensure_ascii=False),
                json.dumps(it.get("related_components") or [], ensure_ascii=False),
                json.dumps(it.get("related_endpoints") or [], ensure_ascii=False),
                json.dumps(it.get("tags") or [], ensure_ascii=False),
                safe_str(it.get("observed_at")),
                safe_str(src.get("tool")),
                safe_str(src.get("file")),
                safe_str(src.get("section")),
                int(src.get("line") or 1),
                json.dumps(it, ensure_ascii=False),
            ))

        self.conn.commit()

    def _rows_to_items(self, rows: List[sqlite3.Row]) -> List[dict]:
        out: List[dict] = []
        for r in rows:
            try:
                obj = json.loads(r["raw_json"])
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                continue
        return out

    def query(
        self,
        *,
        kind: str,
        text: str = "",
        time_days: Optional[int] = None,
        limit: int = 50,
        only_matching: bool = False,
    ) -> List[Tuple[float, dict]]:
        """מחזיר (ציון התאמה, פריט), מהמתאים ביותר לפחות. בציון שווה: החדש קודם."""
        if kind not in ALLOWED_TABLES:
            raise ValueError(f"Unknown kind: {kind}")

        where, params = "1=1", []
        if time_days:
            where = "observed_at >= ?"
            params.append(_cutoff_iso(time_days))

        rows = self.conn.execute(
            f"SELECT raw_json FROM {kind} WHERE {where} ORDER BY observed_at DESC, id", params
        ).fetchall()

        groups = query_terms(text)
        scored = [(match_count(groups, term_set(_item_text(it))), it) for it in self._rows_to_items(rows)]
        if only_matching:
            scored = [x for x in scored if x[0] > 0]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:limit]


def _item_text(item: dict) -> str:
    parts: List[str] = []
    for key, value in item.items():
        if key in {"source", "observed_at"}:
            continue
        parts.extend(safe_str(v) for v in value) if isinstance(value, list) else parts.append(safe_str(value))
    return " ".join(parts)
