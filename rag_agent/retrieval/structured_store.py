"""הפריטים המובנים (extracted_items.json) בטבלת SQLite בזיכרון."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rag_agent.models import ItemKind, StructuredItem
from rag_agent.retrieval.lexical import match_count, query_terms, term_set
from rag_agent.settings import settings
from rag_agent.text_utils import safe_str


class StructuredStore:
    def __init__(self, items: Dict[str, List[Dict[str, Any]]]):
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, kind TEXT, observed_at TEXT, data TEXT)"
        )
        self._conn.executemany(
            "INSERT INTO items (kind, observed_at, data) VALUES (?, ?, ?)",
            [
                (kind.value, safe_str(item.get("observed_at")), json.dumps(item, ensure_ascii=False))
                for kind in ItemKind
                for item in items.get(kind) or []
            ],
        )
        self._conn.commit()

    @classmethod
    def load(cls, path: Path) -> "StructuredStore":
        return cls(json.loads(path.read_text(encoding="utf-8")).get("items") or {})

    def query(
        self,
        kind: ItemKind,
        *,
        text: str = "",
        time_days: Optional[int] = None,
        limit: int = 50,
        only_matching: bool = False,
    ) -> List[Tuple[float, StructuredItem]]:
        """מחזיר (ציון התאמה, פריט), מהמתאים ביותר לפחות. בציון שווה: החדש קודם."""
        since = ""
        if time_days:
            since = (datetime.now(timezone.utc) - timedelta(days=time_days)).isoformat()
        rows = self._conn.execute(
            "SELECT data FROM items WHERE kind = ? AND observed_at >= ? ORDER BY observed_at DESC, id",
            (kind.value, since),
        )

        groups = query_terms(text)
        scored = []
        for (data,) in rows:
            item = json.loads(data)
            score = match_count(groups, term_set(_searchable_text(item)))
            if score > 0 or not only_matching:
                scored.append((score, StructuredItem(kind, item)))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:limit]


def _searchable_text(item: Dict[str, Any]) -> str:
    parts: List[str] = []
    for key, value in item.items():
        if key not in {"source", "observed_at"}:
            parts.extend(safe_str(v) for v in (value if isinstance(value, list) else [value]))
    return " ".join(parts)


@lru_cache(maxsize=1)
def get_store() -> StructuredStore:
    return StructuredStore.load(settings.items_path)
