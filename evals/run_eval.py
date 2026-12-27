"""מדידת איכות הסוכן על סט שאלות קבוע.

python evals/run_eval.py             שליפה בלבד: האם המידע הדרוש מגיע למודל. בלי מפתחות ובלי רשת.
python evals/run_eval.py --answers   תשובות אמיתיות: Cohere ו-Pinecone, דורש .env.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8")


# שמות פנימיים של ההקשר, שהמשתמש לא אמור לראות
INTERNAL_TERMS = ["פריטים מובנים", "קטעים מהתיעוד", "רשימת עזר", "רשימת העזר", "**מקור"]


def missing_facts(facts: list, text: str) -> list:
    low = text.lower()
    return [f for f in facts if not any(o.lower() in low for o in (f if isinstance(f, list) else [f]))]


def report(rows: list) -> None:
    for ok, question, detail in rows:
        print(f"{'✅' if ok else '❌'} {question}" + (f"\n     {detail}" if not ok else ""))
    print(f"\n{sum(ok for ok, *_ in rows)} / {len(rows)}")


def eval_retrieval(cases: list) -> list:
    os.environ["COHERE_API_KEY"] = "offline"  # config דורש ערך; שום קריאה לא יוצאת
    import workflow_rag as w
    from structured_query import _fallback_plan

    rows = []
    for case in cases:
        if case.get("expect_not_found"):
            continue
        q = case["question"]
        plan = _fallback_plan(q).to_dict()
        route = plan["retrieval_mode"]
        facts = [] if route == "semantic" else w.collect_items(q, plan)
        docs = w._local_docs(w._search_text(q, plan), w.DOC_SECTIONS[route])
        ev = w.ContextReadyEvent(query=q, plan=plan, facts=facts, docs=docs)
        context = w.build_messages(ev)[1].content.split("=== שאלה ===")[0]
        missing = missing_facts(case.get("context_contains") or case["answer_contains"], context)
        rows.append((not missing, q, f"route={route} kind={plan['kind']} missing={missing}"))
    return rows


async def eval_answers(cases: list, per_minute: float, out: str) -> list:
    import workflow_rag as w

    async def one(index: int, case: dict):
        # כל שאלה היא 2-3 קריאות למודל, ומפתח ניסיון של Cohere מוגבל ל-20 בדקה
        await asyncio.sleep(index * 60 / per_minute)
        answer = str(await w.project_workflow.run(query=case["question"]))
        if out:
            with open(out, "a", encoding="utf-8") as f:
                f.write(f"## {case['question']}\n{answer}\n\n")
        body = answer.replace("\u200f", "").split("מקורות:")[0].strip()
        if case.get("expect_not_found"):
            return w.is_refusal(body), case["question"], f"היה צריך לומר שהמידע לא מופיע. ענה: {body[:200]}"
        missing = missing_facts(case["answer_contains"], body)
        forbidden = [t for t in case.get("answer_excludes", []) + INTERNAL_TERMS if t.lower() in body.lower()]
        ok = not missing and not forbidden and not w.is_refusal(body)
        return ok, case["question"], f"missing={missing} forbidden={forbidden} ענה: {body[:200]}"

    return list(await asyncio.gather(*(one(i, c) for i, c in enumerate(cases))))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--per-minute", type=float, default=8.5, help="שאלות בדקה")
    parser.add_argument("--out", default="", help="קובץ לשמירת התשובות המלאות")
    parser.add_argument("--only", default="", help="רק שאלות שמכילות אחד מהביטויים, מופרדים בפסיק")
    args = parser.parse_args()
    cases = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if any(t.strip() in c["question"] for t in args.only.split(","))]
    report(asyncio.run(eval_answers(cases, args.per_minute, args.out)) if args.answers else eval_retrieval(cases))


if __name__ == "__main__":
    main()
