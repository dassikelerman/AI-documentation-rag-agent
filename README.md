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
- תכנון שאלה בעזרת LLM (`structured_query.py`)
- ניתוב למסלול אחזור מתאים לפי סוג השאלה

---

## מבנה הקבצים המרכזיים
- `app.py` — ממשק Gradio לצ'אט
- `workflow_rag.py` — ה־Workflow הראשי
- `structured_query.py` — ניתוח השאלה ותכנון structured query
- `structured_store.py` — טעינה ושליפה מהנתונים המובנים
- `extract_structured_llamaindex.py` — חילוץ מידע מקבצי markdown ל־JSON
- `ingest_md.py` — טעינה, chunking, embeddings ואינדוקס ל־Pinecone
- `rag_pipeline.py` — חיבור ל־Pinecone ובניית retriever
- `li_router.py` — רכיב ניתוב כללי בין semantic / structured / hybrid
- `config.py` — הגדרות LlamaIndex / Cohere

---

## איך להריץ

### 1. יצירת סביבה והתקנת תלויות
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
COHERE_LLM_MODEL=command-r-08-2024
COHERE_EMBED_MODEL=embed-multilingual-v3.0
```

### 3. אינדוקס קבצי ה־Markdown
מריצים פעם ראשונה, או בכל פעם שהתיעוד השתנה ורוצים לעדכן את האינדקס הסמנטי:

```bash
python ingest_md.py
```

### 4. חילוץ מידע מובנה
מעדכן את `extracted_items.json`:

```bash
python extract_structured_llamaindex.py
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
1. המשתמש שואל שאלה דרך Gradio.
2. השאלה נכנסת ל־`workflow_rag.py`.
3. בשלב `validate` מתבצעת בדיקת קלט ושמירת state בסיסי.
4. `structured_query.py` מנתח את השאלה ומחזיר plan עם:
   - `intent`
   - `kind`
   - `retrieval_mode`
   - `text_any / text_must`
5. לפי ה־plan המערכת בוחרת מסלול:
   - `structured`
   - `semantic`
   - `hybrid`
6. הנתונים נשלפים מהמסלול המתאים.
7. LLM מסכם ומנסח תשובה סופית יפה וברורה.
8. מוצגים גם מקורות רלוונטיים.

---

## Context ו־State בפרויקט
הפרויקט כבר משתמש ב־`Context` של LlamaIndex בתוך `workflow_rag.py`.

המשמעות היא:
- state של השיחה נשמר בתוך ה־workflow
- אין צורך שה־`app.py` יהיה אחראי על ניהול הזיכרון הלוגי של ה־agent
- `app.py` נשאר thin UI layer בלבד

זה תואם יותר לארכיטקטורה של המטלה: הלוגיקה וה־state נמצאים ב־workflow, לא ב־UI.

---

## הערות
- אם עדכנת את קבצי ה־Markdown, רצוי להריץ שוב גם `ingest_md.py` וגם `extract_structured_llamaindex.py`.
- אם שינית רק את לוגיקת ה־workflow / ניסוח התשובות, לרוב מספיק להריץ מחדש `app.py`.

