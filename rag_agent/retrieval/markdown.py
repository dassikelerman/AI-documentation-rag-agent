"""איתור קבצי ה-Markdown וחלוקתם לסעיפים.

משמש גם את האינדוקס ל-Pinecone וגם את החיפוש המקומי, כך ששניהם עובדים על אותם קטעים.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rag_agent.settings import ROOT, settings

_IGNORED_DIRS = {"node_modules", ".venv", "venv"}
_TOOLS = {"cursor": "cursor", "claude": "claude_code", "kiro": "kiro", "windsurf": "windsurf"}


@dataclass(frozen=True)
class Section:
    tool: str
    file: str
    title: str
    heading: str
    text: str
    index: int

    @property
    def content(self) -> str:
        """הטקסט שנשלח ל-embedding ולמודל: כולל את המיקום במסמך."""
        return f"{self.title} > {self.heading}\n{self.text}"


def display_path(path: Path) -> str:
    """הנתיב שמוצג כמקור: יחסית לפרויקט, ועם / בכל מערכת הפעלה."""
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def guess_tool(path: Path) -> str:
    parts = {p.lower().lstrip(".") for p in Path(display_path(path)).parts}
    return next((name for key, name in _TOOLS.items() if key in parts), "unknown_tool")


def content_hash(path: Path) -> str:
    """hash של תוכן המסמך, זהה בכל מערכת הפעלה (בלי תלות ב-CRLF/LF)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_md_files() -> List[Path]:
    found: Dict[Path, Path] = {}
    for root in settings.md_roots:
        if root.exists():
            for p in sorted(root.rglob("*.md")):
                if p.is_file() and not _IGNORED_DIRS & set(p.relative_to(root).parts):
                    found.setdefault(p.resolve(), p)
    return list(found.values())


def _split_long(text: str, limit: int) -> List[str]:
    """מחלק טקסט ארוך בשורות ריקות, בלי לחתוך בלוק קוד באמצע."""
    paragraphs: List[str] = []
    current: List[str] = []
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not line.strip() and not fenced:
            if current:
                paragraphs.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append("\n".join(current))
    return _pack(paragraphs, limit)


def _pack(parts: List[str], limit: int) -> List[str]:
    out: List[str] = []
    for part in parts:
        if out and len(out[-1]) + len(part) + 2 <= limit:
            out[-1] += "\n\n" + part
        else:
            out.append(part)
    return out


def split_markdown(
    text: str, tool: str = "", file: str = "", limit: int = settings.max_section_chars
) -> List[Section]:
    title = ""
    groups: List[Tuple[str, List[Tuple[str, List[str]]]]] = [("", [("", [])])]
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        m = None if fenced else re.match(r"(#{1,6})\s+(.+?)\s*$", line)
        if m and len(m.group(1)) == 1 and not title:
            title = m.group(2)
        elif m and len(m.group(1)) <= 2:
            groups.append((m.group(2), [("", [])]))
        elif m and len(m.group(1)) == 3:
            groups[-1][1].append((m.group(2), [line]))
        elif line.strip() != "---":
            groups[-1][1][-1][1].append(line)

    out: List[Section] = []

    def add(heading: str, body: str) -> None:
        if body.strip():
            out.append(Section(tool, file, title or file, heading or "פתיחה", body.strip(), len(out)))

    for parent, subs in groups:
        buffer, names = "", []

        def flush() -> None:
            nonlocal buffer, names
            label = f"{parent} > {names[0]}" if len(names) == 1 else parent
            add(label, buffer)
            buffer, names = "", []

        for name, lines in subs:
            body = "\n".join(lines).strip()
            if not body:
                continue
            if len(body) > limit:
                flush()
                for piece in _split_long(body, limit):
                    add(f"{parent} > {name}" if name else parent, piece)
                continue
            if buffer and len(buffer) + len(body) > limit:
                flush()
            buffer = f"{buffer}\n\n{body}" if buffer else body
            if name:
                names.append(name)
        flush()
    return out


def load_sections(paths: Optional[List[Path]] = None) -> List[Section]:
    out: List[Section] = []
    for p in paths if paths is not None else find_md_files():
        text = p.read_text(encoding="utf-8", errors="replace")
        out.extend(split_markdown(text, guess_tool(p), display_path(p)))
    return out
