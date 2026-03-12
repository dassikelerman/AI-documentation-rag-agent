from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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


def _tokenize_terms(values: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()

    for value in values:
        text = safe_str(value).lower()
        if not text:
            continue

        parts = re.findall(r"[a-zA-Z0-9_:/.-]+|[\u0590-\u05FF]+", text)
        for p in parts:
            p = p.strip().lower()
            if not p or len(p) < 2 or p in seen:
                continue
            seen.add(p)
            out.append(p)

    return out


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

    def _searchable_columns(self, kind: str) -> List[str]:
        mapping = {
            "decisions": ["title", "summary", "tags_json", "tool", "file", "section"],
            "rules": ["rule", "scope", "notes", "tool", "file", "section"],
            "warnings": ["area", "message", "severity", "tool", "file", "section"],
            "changes": ["title", "summary", "tags_json", "tool", "file", "section"],
            "endpoints": ["method", "path", "resource", "purpose", "auth_required", "tool", "file", "section"],
            "components": ["name", "kind", "responsibility", "related_area", "tags_json", "tool", "file", "section"],
            "flows": ["name", "summary", "steps_json", "related_components_json", "related_endpoints_json", "tags_json", "tool", "file", "section"],
        }
        return mapping.get(kind, ["raw_json"])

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

    def _candidate_sql(self, *, kind: str, time_days: Optional[int], limit: int) -> Tuple[str, List[Any]]:
        where_parts = ["1=1"]
        params: List[Any] = []

        if time_days:
            where_parts.append("observed_at >= ?")
            params.append(_cutoff_iso(time_days))

        sql = f"""
            SELECT raw_json
            FROM {kind}
            WHERE {' AND '.join(where_parts)}
            ORDER BY
                CASE WHEN observed_at IS NULL OR observed_at = '' THEN 1 ELSE 0 END,
                observed_at DESC,
                id DESC
            LIMIT ?
        """
        params.append(int(max(limit * 8, 80)))
        return sql, params

    def _rank_items(
        self,
        *,
        kind: str,
        items: List[dict],
        tokens: List[str],
        fields: Optional[List[str]],
        limit: int,
    ) -> List[dict]:
        if not items:
            return []

        cols = self._searchable_columns(kind)
        fields_for_score = [f for f in (fields or []) if f] or cols

        scored: List[Tuple[int, dict]] = []

        for it in items:
            text_parts = []

            for field in fields_for_score:
                v = it.get(field)
                if isinstance(v, list):
                    text_parts.extend([safe_str(x) for x in v])
                elif isinstance(v, dict):
                    text_parts.append(json.dumps(v, ensure_ascii=False))
                else:
                    text_parts.append(safe_str(v))

            src = it.get("source") if isinstance(it.get("source"), dict) else {}
            text_parts.append(safe_str(src.get("tool")))
            text_parts.append(safe_str(src.get("file")))
            text_parts.append(safe_str(src.get("section")))

            hay = " || ".join([x.lower() for x in text_parts if x]).strip()
            score = 0

            for tok in tokens:
                if tok in hay:
                    score += 10
                    if f" {tok} " in f" {hay} ":
                        score += 3
                    if hay.startswith(tok) or f"/{tok}" in hay:
                        score += 2

            if kind == "endpoints" and it.get("path"):
                score += 6
            if kind == "rules" and it.get("rule"):
                score += 5
            if kind == "warnings" and it.get("message"):
                score += 5
            if kind == "components" and (it.get("responsibility") or it.get("name")):
                score += 5
            if kind == "flows" and (it.get("steps") or it.get("summary")):
                score += 5
            if kind in {"decisions", "changes"} and (it.get("title") or it.get("summary")):
                score += 5

            scored.append((score, it))

        scored.sort(key=lambda x: x[0], reverse=True)

        positive = [it for score, it in scored if score > 0]
        if positive:
            return positive[:limit]

        # חשוב: בשאלות broad על kind מפורש, גם בלי התאמה לקסיקלית,
        # עדיף להחזיר candidate טובים מאותו kind ולא רשימה ריקה.
        return [it for _, it in scored[:limit]]

    def query_plan(self, plan) -> List[dict]:
        kind = safe_str(getattr(plan, "kind", "auto")).lower()
        if kind == "auto" or kind not in ALLOWED_TABLES:
            kind = "flows" if getattr(plan, "want_explanation", False) else "decisions"

        tokens = _tokenize_terms(
            (getattr(plan, "text_must", None) or [])
            + (getattr(plan, "text_any", None) or [])
            + (getattr(plan, "entities", None) or [])
            + (getattr(plan, "concepts", None) or [])
        )

        limit = int(getattr(plan, "limit", 12) or 12)
        fields = getattr(plan, "fields", None)
        time_days = getattr(plan, "time_days", None)

        cur = self.conn.cursor()
        sql, params = self._candidate_sql(kind=kind, time_days=time_days, limit=limit)
        rows = cur.execute(sql, params).fetchall()
        items = self._rows_to_items(rows)

        return self._rank_items(
            kind=kind,
            items=items,
            tokens=tokens,
            fields=fields,
            limit=limit,
        )

    def query(
        self,
        *,
        kind: str,
        time_days: Optional[int] = None,
        text_must: Optional[List[str]] = None,
        text_any: Optional[List[str]] = None,
        fields: Optional[List[str]] = None,
        limit: int = 50,
    ) -> List[dict]:
        class _Plan:
            pass

        p = _Plan()
        p.kind = kind
        p.time_days = time_days
        p.text_must = text_must or []
        p.text_any = text_any or []
        p.entities = []
        p.concepts = []
        p.fields = fields
        p.limit = limit
        p.sql_query = None
        p.sql_params = []
        p.want_explanation = False
        return self.query_plan(p)