"""חיפוש מילולי (BM25) מקומי, בעברית ובאנגלית."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Set

from rag_agent.retrieval.markdown import Section, load_sections
from rag_agent.settings import settings

_STOPWORDS = set(
    """של את על עם אל מה מי האם יש אין זה זו הוא היא הם הן איך כיצד למה מדוע איזה איזו אילו מהם מהן
    מהו מהי כל גם או לא כן אם כי רק יותר לפי בין אחרי לפני כמה איפה היכן מתי שם
    קיים קיימת קיימים קיימות מערכת פרויקט
    the a an of to in on for and or is are was be with what which how why who does do it this that""".split()
)


@lru_cache(maxsize=1)
def _glossary() -> Dict[str, str]:
    """מונחים שמופיעים בשאלות בעברית אך בתיעוד לעיתים רק באנגלית. מותאם לתיעוד הנוכחי."""
    path = settings.glossary_path
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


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
            for extra in _glossary().get(f, "").split():
                for v in _variants(extra):
                    group.setdefault(v, 0.7)
        groups.append(group)
    return groups


def match_count(groups: List[Dict[str, float]], terms: Set[str]) -> float:
    return sum(max((w for f, w in g.items() if f in terms), default=0.0) for g in groups)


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


@lru_cache(maxsize=1)
def get_doc_search() -> DocSearch:
    return DocSearch(load_sections())
