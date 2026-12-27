"""כל ההגדרות, הנתיבים והמגבלות במקום אחד. מפתחות מגיעים רק מ-.env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from dotenv import load_dotenv

# הנתיבים נקבעים לפי מיקום הפרויקט, ולא לפי התיקייה שממנה מריצים
ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")


def env(name: str, default: str = "") -> str:
    """ערך ריק ב-.env נחשב כאילו לא הוגדר."""
    return (os.getenv(name) or "").strip() or default


def require_env(name: str) -> str:
    value = env(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Please set it in .env")
    return value


def _paths(value: str) -> Tuple[Path, ...]:
    return tuple(ROOT / p.strip() for p in value.split(";") if p.strip())


@dataclass(frozen=True)
class AppSettings:
    # מודלים. אותו מודל embedding חייב לשמש גם לאינדוקס וגם לשאילתות
    llm_model: str = env("COHERE_LLM_MODEL", "command-a-03-2025")
    embed_model: str = env("COHERE_EMBED_MODEL", "embed-multilingual-v3.0")
    temperature: float = float(env("LLM_TEMPERATURE", "0"))

    # Pinecone
    pinecone_index: str = env("PINECONE_INDEX_NAME", "support-desk-rag")
    pinecone_namespace: Optional[str] = env("PINECONE_NAMESPACE") or None

    # קבצים
    md_roots: Tuple[Path, ...] = _paths(env("MD_ROOTS", ".cursor;.claude;.kiro;.windsurf"))
    items_path: Path = ROOT / env("EXTRACT_OUT_FILE", "extracted_items.json")
    glossary_path: Path = ROOT / "glossary.json"
    diagram_path: Path = ROOT / "workflow_diagram.html"

    # חלוקת המסמכים. שינוי כאן מחייב להריץ שוב scripts/ingest_md.py
    max_section_chars: int = 1600

    # כמה סעיפים מצורפים בכל מסלול. גם structured מקבל סעיפים,
    # כי הפריטים המובנים הם תקציר ולא מכילים את כל מה שכתוב בתיעוד.
    structured_sections: int = 4
    hybrid_sections: int = 8
    semantic_sections: int = 8
    wide_sections: int = 20
    max_context_chars: int = 14000
    wide_context_chars: int = 45000

    # כמה פריטים מובנים מצורפים
    max_list_items: int = 60
    max_lookup_items: int = 14
    max_items_per_other_kind: int = 8
    max_other_items: int = 6
    max_sources: int = 5

    # זמני המתנה, בשניות
    vector_timeout: float = 25
    planner_timeout: float = 30
    answer_timeout: float = 60
    workflow_timeout: float = 300
    answer_attempts: int = 3
    retry_delay: float = 2
    # מגבלת הקצב של Cohere נמדדת לדקה, ולכן ממתינים יותר
    rate_limit_delays: Tuple[float, ...] = (10, 25)

    # הבנת שאלות המשך
    history_turns: int = 4
    history_message_chars: int = 1200

    # חילוץ פריטים מובנים (scripts/extract_items.py)
    extract_timeout: float = float(env("COHERE_TIMEOUT", "180"))
    extract_max_chars_per_file: int = int(env("EXTRACT_MAX_CHARS_PER_FILE", "80000"))
    extract_attempts: int = int(env("EXTRACT_LLM_RETRIES", "3"))
    extract_retry_delay: float = float(env("EXTRACT_LLM_RETRY_SLEEP", "2"))
    extract_chunk_chars: int = int(env("EXTRACT_CHUNK_CHARS", "9000"))
    extract_chunk_overlap: int = int(env("EXTRACT_CHUNK_OVERLAP", "1200"))


settings = AppSettings()
