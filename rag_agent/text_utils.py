from __future__ import annotations

from typing import Any


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


def rtl(text: str) -> str:
    """מוסיף לכל שורה סימן כיווניות, כדי ששורות שמתחילות באנגלית יוצגו מימין לשמאל."""
    return "\n".join("\u200f" + line if line.strip() else line for line in text.splitlines())
