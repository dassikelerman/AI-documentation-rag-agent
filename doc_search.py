"""חלוקת קבצי Markdown לסעיפים, וחיפוש מילולי (BM25) מקומי בעברית ובאנגלית.

משמש גם את האינדוקס ל-Pinecone וגם את השליפה, כך ששניהם עובדים על אותם קטעים.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

DEFAULT_ROOTS = ".cursor;.claude;.kiro;.windsurf"
MAX_SECTION_CHARS = 1600

_STOPWORDS = set(
    """של את על עם אל מה מי האם יש אין זה זו הוא היא הם הן איך כיצד למה מדוע איזה איזו אילו מהם מהן
    מהו מהי כל גם או לא כן אם כי רק יותר לפי בין אחרי לפני כמה איפה היכן מתי שם
    קיים קיימת קיימים קיימות מערכת פרויקט
    the a an of to in on for and or is are was be with what which how why who does do it this that""".split()
)

# מונחים שמופיעים בשאלות בעברית אך בתיעוד לעיתים רק באנגלית
_GLOSSARY = {
    "התחברות": "login auth", "כניסה": "login", "הרשמה": "register", "נרשם": "register",
    "אימות": "auth authentication", "התנתקות": "logout", "הרשאה": "role access", "הרשאות": "role access",
    "תפקיד": "role", "תפקידים": "role", "אבטחה": "security", "ביצועים": "performance",
    "נגישות": "accessibility", "טבלה": "table", "טבלת": "table", "שדה": "field", "שדות": "field",
    "פניה": "ticket", "פניות": "ticket", "טיקט": "ticket", "טיקטים": "ticket",
    "משתמש": "user", "משתמשים": "user", "תגובה": "comment", "תגובות": "comment",
    "עדיפות": "priority", "עדיפויות": "priority", "סטטוס": "status", "סטטוסים": "status",
    "נציג": "agent", "לקוח": "customer", "מנהל": "admin", "דשבורד": "dashboard",
    "סיידבר": "sidebar", "צבע": "color", "צבעים": "color", "טופס": "form", "טפסים": "form",
    "גרסה": "version", "גרסאות": "version", "עתיד": "future roadmap", "עתידי": "future roadmap",
    "עתידיים": "future", "מתוכנן": "future planned", "מתוכננים": "future planned",
    "שמות": "naming", "מוסכמות": "conventions", "מבנה": "structure", "תיקיות": "structure folders",
    "החלטה": "decision", "החלטות": "decisions", "שגיאה": "error", "שגיאות": "error",
    "רגיש": "sensitive", "רגישים": "sensitive", "בעיה": "issue", "בעיות": "issues",
    "מגבלות": "limitations", "בדיקות": "testing tests", "התראות": "notifications",
    "קבצים": "file files", "קובץ": "file", "נתיב": "route path", "נתיבים": "route routing",
    "ניתוב": "routing", "מסד": "database schema", "נתונים": "data", "סיסמה": "password",
    "ספריה": "library", "ספריות": "library", "ספרייה": "library", "טכנולוגיות": "stack tech",
}


# ---------- נרמול טקסט ----------

@lru_cache(maxsize=20000)
def _variants(word: str) -> frozenset:
    """צורות אפשריות של מילה: בלי אותיות שימוש, ובלי סיומות ריבוי."""
    out = {word}
    if re.match(r"[\u0590-\u05FF]", word):
        stem = word
        for _ in range(2):
            if len(stem) > 3 and stem[0] in "הושבלכמ":
                stem = stem[1:]
                out.add(stem)
        for w in list(out):
            for suffix in ("ים", "ות", "ה", "ת"):
                if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                    out.add(w[: -len(suffix)])
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        out.add(word[:-3] + "y" if word.endswith("ies") else word[:-1])
        if word.endswith("ses"):
            out.add(word[:-2])
    return frozenset(out)


def words(text: str) -> List[str]:
    """מילים בסיסיות. camelCase נשמר בשלמותו וגם מפורק לחלקיו."""
    out: List[str] = []
    for raw in re.findall(r"[A-Za-z0-9]+|[\u0590-\u05FF]+", text or ""):
        low = raw.lower()
        if len(low) > 1:
            out.append(low)
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", raw)
        if len(parts) > 1:
            out.extend(p.lower() for p in parts if len(p) > 1)
    return out


def term_set(text: str) -> Set[str]:
    out: Set[str] = set()
    for w in words(text):
        out |= _variants(w)
    return out


def query_terms(text: str) -> List[Dict[str, float]]:
    """כל מילה בשאלה הופכת לקבוצת צורות עם משקל; מילות קישור מוסרות."""
    groups: List[Dict[str, float]] = []
    seen = set()
    for w in words(text):
        forms = _variants(w)
        if w in seen or forms & _STOPWORDS:
            continue
        seen.add(w)
        group = {f: (1.0 if f == w else 0.85) for f in forms}
        for f in forms:
            for extra in _GLOSSARY.get(f, "").split():
                for v in _variants(extra):
                    group.setdefault(v, 0.7)
        groups.append(group)
    return groups


def match_count(groups: List[Dict[str, float]], terms: Set[str]) -> float:
    return sum(max((w for f, w in g.items() if f in terms), default=0.0) for g in groups)


# ---------- חלוקה לסעיפים ----------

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


def guess_tool(path: Path) -> str:
    parts = {p.lower().lstrip(".") for p in path.parts}
    for key, name in (("cursor", "cursor"), ("claude", "claude_code"), ("kiro", "kiro"), ("windsurf", "windsurf")):
        if key in parts:
            return name
    return "unknown_tool"


def find_md_files(roots: Optional[Iterable[Path]] = None) -> List[Path]:
    if roots is None:
        roots = [Path(p.strip()) for p in (os.getenv("MD_ROOTS") or DEFAULT_ROOTS).split(";") if p.strip()]
    found: Dict[Path, Path] = {}
    for root in roots:
        if root.exists():
            for p in sorted(root.rglob("*.md")):
                if p.is_file() and not {"node_modules", ".venv", "venv"} & set(p.parts):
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


def split_markdown(text: str, tool: str = "", file: str = "", limit: int = MAX_SECTION_CHARS) -> List[Section]:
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
        out.extend(split_markdown(text, guess_tool(p), p.as_posix()))
    return out


# ---------- BM25 ----------

class DocSearch:
    def __init__(self, sections: List[Section]):
        self.sections = sections
        self._tf: List[Counter] = []
        self._heading_terms: List[Set[str]] = []
        for s in sections:
            tf: Counter = Counter()
            for w in words(s.text):
                tf.update(_variants(w))
            heading = term_set(s.heading)
            tf.update(heading)
            self._tf.append(tf)
            self._heading_terms.append(heading)
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        self._df: Counter = Counter(t for tf in self._tf for t in tf)

    def search(self, query: str, top_k: int = 8) -> List[Section]:
        groups = query_terms(query)
        n = len(self.sections)
        scored = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            norm = 1.2 * (0.25 + 0.75 * self._len[i] / self._avg)
            for group in groups:
                best = 0.0
                for form, weight in group.items():
                    if form in tf:
                        idf = math.log(1 + (n - self._df[form] + 0.5) / (self._df[form] + 0.5))
                        boost = 1.5 if form in self._heading_terms[i] else 1.0
                        best = max(best, weight * boost * idf * tf[form] * 2.2 / (tf[form] + norm))
                score += best
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.sections[i] for _, i in scored[:top_k]]


_SEARCH: Optional[DocSearch] = None


def get_doc_search() -> DocSearch:
    global _SEARCH
    if _SEARCH is None:
        _SEARCH = DocSearch(load_sections())
    return _SEARCH
