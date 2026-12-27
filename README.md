# RAG with LlamaIndex — Project Knowledge Base for Agentic Coding Docs

## מטרת הפרויקט
הפרויקט בונה מערכת RAG שמרכזת את קבצי ה־Markdown שנוצרים על ידי כלי Agentic Coding כמו `Windsurf`, `Claude Code`, `Cursor` ו־`Kiro`, ומאפשרת לשאול עליהם שאלות בשפה חופשית.

המטרה היא לא רק לבצע חיפוש סמנטי, אלא לבחור בצורה חכמה בין שלושה מסלולי אחזור:

- **Semantic Retrieval** — חיפוש וקטורי ב־Pinecone על chunks של מסמכי ה־md.
- **Structured Retrieval** — שליפה מתוך שכבת נתונים מובנית (`extracted_items.json`) עבור שאלות רשימתיות, עדכניות, מבוססות זמן או שאלות עובדתיות.
- **Hybrid Retrieval** — שילוב בין הנתונים המובנים לבין חיפוש סמנטי, כשצריך גם עובדות מדויקות וגם הסבר טבעי.

בנוסף, הפרויקט ממומש כ־**Event-Driven Workflow** עם Steps ו־Events ברוח דרישות המטלה.

---

## מה המערכת יודעת לעשות
המערכת יודעת לענות, בין השאר, על שאלות כמו:

- אילו החלטות טכניות התקבלו בפרויקט?
- האם קיימת הנחיית RTL במערכת?
- מהם ה־endpoints הקיימים?
- אילו endpoints קשורים ל־tickets?
- איזו קומפוננטה אחראית על התחברות?
- איך עובד תהליך ההתחברות מבחינת זרימה?
- אילו רכיבים משתתפים בתהליך מסוים?
- אילו אזורים הוגדרו כרגישים מאד?


---

## התאמה לדרישות המטלה

### שלב א' — MVP
הפרויקט כולל:
- טעינת קבצי `.md`
- חלוקה ל־chunks
- יצירת embeddings עם Cohere
- אינדוקס ל־Pinecone באמצעות `VectorStoreIndex`
- Retriever + Response Synthesizer
- ממשק צ'אט עם Gradio

### שלב ב' — Event-Driven Workflow
הפרויקט כולל:
- Workflow מבוסס `Events + Steps`
- ולידציה לקלט
- ניתוב בין `semantic / structured / hybrid`
- שמירת state לשיחה דרך `Context`

### שלב ג' — Data Extraction + Routing
הפרויקט כולל:
- חילוץ מידע מובנה ל־`extracted_items.json`
- סכמה עם כמה סוגי פריטים:
  - `decisions`
  - `rules`
  - `warnings`
  - `changes`
  - `endpoints`
  - `components`
  - `flows`
- תכנון שאלה בעזרת LLM (`planning/planner.py`)
- ניתוב למסלול אחזור מתאים לפי סוג השאלה

---

## מבנה הפרויקט
```
app.py                      ממשק הצ'אט
rag_agent/
  settings.py               כל ההגדרות, הנתיבים והמגבלות
  models.py                 Enums (Route, ItemKind, Intent, ChatAction) ומבני הנתונים
  prompts.py                כל הפרומפטים
  llm.py                    קריאה למודל: ניסיונות חוזרים, מגבלת קצב, JSON
  text_utils.py             פונקציות טקסט קטנות
  conversation.py           הבנת ההודעה בצ'אט: שאלה, המשך או "תודה"
  workflow.py               שלבי ה-Flow בלבד
  answering.py              הרכבת ההודעה למודל וניקוי התשובה
  extraction.py             עיבוד הפריטים המובנים לפי כללים
  planning/
    planner.py              המתכנן: שאלה ← סוג, כוונה, מסלול ומונחי חיפוש
    router.py               נתב גיבוי של LlamaIndex
  retrieval/
    markdown.py             איתור המסמכים וחלוקתם לסעיפים
    lexical.py              חיפוש מילולי (BM25)
    vector_store.py         Pinecone דרך LlamaIndex: שמירה וחיפוש
    structured_store.py     הפריטים המובנים ב-SQLite
    retriever.py            איחוד כל החיפושים
scripts/
  ingest_md.py              שמירת הסעיפים ב-Pinecone
  extract_items.py          חילוץ extracted_items.json
  draw_workflow.py          ציור workflow_diagram.html
evals/                      40 שאלות ומדידת התשובות
tests/                      בדיקות קוד, בלי רשת
extracted_items.json        הפריטים המובנים
glossary.json               מונחים עברית-אנגלית לחיפוש, מותאם לתיעוד הנוכחי
```

כדי לחבר תיעוד של פרויקט אחר: מגדירים את `MD_ROOTS` ב-`.env`, מעדכנים את `glossary.json`, ומריצים את שני הסקריפטים הראשונים. גם השאלות ב-`evals/` צריכות להתאים לתיעוד החדש.

---

## איך להריץ

### 1. יצירת סביבה והתקנת תלויות
נדרש Python 3.11 ומעלה.

```bash
python -m venv .venv
```

ב־Windows:
```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. יצירת קובץ `.env`
יש להגדיר לפחות:

```env
COHERE_API_KEY=...
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=...
```

אופציונלי:

```env
PINECONE_NAMESPACE=...
COHERE_LLM_MODEL=command-a-03-2025
COHERE_EMBED_MODEL=embed-multilingual-v3.0
```

### 3. אינדוקס קבצי ה־Markdown
מריצים פעם ראשונה, או בכל פעם שהתיעוד השתנה ורוצים לעדכן את האינדקס הסמנטי:

```bash
python scripts/ingest_md.py
```

### 4. חילוץ מידע מובנה
מעדכן את `extracted_items.json`:

```bash
python scripts/extract_items.py
```

כדי לרענן רק endpoints ולנקות פריטים שאינם מבוססים על התיעוד, בלי קריאה ל-LLM:

```bash
python scripts/extract_items.py --refresh
```

### 5. הרצת הצ'אט
```bash
python app.py
```

---

## דוגמאות לשאלות

### שאלות Structured
- מהן ההחלטות הטכניות שהתקבלו בפרויקט?
- האם יש במערכת הנחיית RTL?
- מהם ה־endpoints הקיימים במערכת?
- מהם ה־endpoints הקשורים ל־tickets?
- אילו אזורים הוגדרו כרגישים?

### שאלות Hybrid
- איך עובדת ההתחברות מבחינת רכיבים וקומפוננטות?
- איך עובדת ההתחברות מבחינת המשתמש?
- איזה רכיב הוגדר כבעייתי או רגיש במיוחד ולמה?

### שאלות Semantic
- איך בנוי הדשבורד למנהל?
- איך עובד מסך פרטי טיקט?
- איך פועל מנגנון ניהול המשתמשים?

---

## איך ה־Workflow עובד
1. `conversation.py` מזהה אם ההודעה היא שאלה, שאלת המשך או תגובה כמו "תודה". שאלת המשך מנוסחת מחדש כשאלה עצמאית לפי היסטוריית השיחה.
2. `validate` בודק את הקלט.
3. `route` מפעיל את המתכנן (`planning/planner.py`), שמחזיר `intent`, `kind`, מונחי חיפוש ו־`retrieval_mode`. אם לא הוחזר מסלול תקין, הנתב ב־`planning/router.py` מכריע.
4. שליפה לפי המסלול:
   - `structured`: פריטים מובנים + 4 סעיפים מהתיעוד
   - `hybrid`: פריטים מובנים + 8 סעיפים
   - `semantic`: 8 סעיפים בלבד
5. `answer` שולח למודל את הטקסט המקורי, בקריאה אחת, ומוסיף מקורות ברמת הסעיף.
6. אם המודל לא מצא תשובה, `widen_search` מחפש פעם אחת נוספת בהיקף רחב לפני שעונים "מידע זה לא מופיע בתיעוד".

חיפוש הסעיפים משלב את Pinecone עם חיפוש מילולי מקומי (`retrieval/lexical.py`). אם Pinecone לא זמין, החיפוש המקומי ממשיך לעבוד ונרשמת אזהרה בחלון ההרצה.

---

## בדיקות ומדידה
```bash
python -m pytest tests                # בדיקות קוד, בלי מפתחות
python evals/run_eval.py              # האם המידע הדרוש מגיע למודל, בלי מפתחות
python evals/run_eval.py --answers    # תשובות אמיתיות, דורש .env
```

השאלות נמצאות ב־`evals/questions.json`. כשמתגלה שאלה שהסוכן נכשל בה, כדאי להוסיף אותה לשם.

---

## Context ו־State
היסטוריית השיחה מגיעה מ־Gradio ומשמשת את `conversation.py` להבנת שאלות המשך. ה־`Context` של LlamaIndex שומר state בתוך הרצה אחת של ה־workflow.

---

## הערות
- אם עדכנת את קבצי ה־Markdown, רצוי להריץ שוב גם `scripts/ingest_md.py` וגם `scripts/extract_items.py`.
- אם שינית רק את לוגיקת ה־workflow / ניסוח התשובות, לרוב מספיק להריץ מחדש `app.py`.

