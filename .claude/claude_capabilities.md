# תיעוד מלא — Support Desk (React)

> תאריך עדכון: פברואר 2026
> נוצר אוטומטית על-ידי Claude Code לאחר קריאת כל קבצי `src/`

---

## 1. סקירה כללית

פרויקט **Support Desk** הוא מערכת לניהול פניות תמיכה (Ticket Management System) בנויה ב-React + TypeScript.

**Backend**: שרת מקומי בכתובת `http://localhost:4000`
**כניסה ראשית**: `/login` → ניתוב אוטומטי לדשבורד לפי תפקיד

---

## 2. טכנולוגיות (Stack)

| קטגוריה | טכנולוגיה | גרסה |
|---|---|---|
| UI Framework | React | 19.x |
| שפה | TypeScript | ~5.9 |
| Build Tool | Vite | 7.x |
| Routing | react-router-dom | 7.x |
| Server State | @tanstack/react-query | 5.x |
| HTTP Client | axios | 1.x |
| UI Components | @mui/material + @emotion | 7.x |
| Forms | react-hook-form | 7.x |
| Notifications | sweetalert2 | 11.x |
| Icons | lucide-react | 0.56x |

---

## 3. מבנה תיקיות

```
src/
├── main.tsx                    ← נקודת כניסה ראשית
├── App.tsx                     ← הגדרת כל הנתיבים
├── index.css / App.css         ← סטיילים גלובליים
│
├── context/
│   └── AuthContext.tsx         ← ניהול מצב האימות (useReducer)
│
├── types/
│   ├── AuthData.ts             ← AuthFormInputs, User, CreateUser, Role
│   ├── TicketsData.ts          ← Ticket, TicketCreate, TicketUpdate, status, priority
│   └── CommentData.ts          ← Comment, CommentCreate
│
├── services/                   ← שכבת API (axios)
│   ├── authService.ts          ← register, login
│   ├── ticketsService.ts       ← CRUD טיקטים
│   ├── commentsService.ts      ← קריאה/יצירת תגובות
│   ├── usersService.ts         ← getAll, getUserById, createUser
│   ├── statusesService.ts      ← getStatuses, createStatus
│   └── priorityService.ts      ← getPriorities, createPriority
│
├── guards/
│   ├── AuthGuard.tsx           ← מגן: מעביר לא-מחוברים ל-/login
│   └── RoleGuard.tsx           ← מגן: מעביר לא-מורשים ל-/
│
├── components/
│   ├── authForm/
│   │   └── AuthForm.tsx        ← טופס כפול (login / register)
│   ├── layout/
│   │   ├── Layout.tsx          ← מעטפת עם Header + Outlet + Sidebar מותנה
│   │   └── Header.tsx          ← AppBar עם שם משתמש, כפתור דשבורד, כפתור התנתקות
│   └── adminSettings/
│       ├── AdminSidebar.tsx    ← סייד-בר קבוע לתפקיד admin
│       ├── AdminAddStatus.tsx  ← ניהול סטטוסים
│       └── AdminAddPriority.tsx← ניהול עדיפויות
│
└── pages/
    ├── auth/
    │   ├── LoginPage.tsx       ← עמוד התחברות
    │   └── RegisterPage.tsx    ← עמוד הרשמה
    ├── dashboard/
    │   ├── AdminDashboard.tsx  ← דשבורד מנהל (סטטיסטיקות + פניות אחרונות)
    │   ├── AgentDashboard.tsx  ← עוטף TicketsListPage
    │   └── CustomerDashboard.tsx ← ברוך הבא + כפתורים לפניות
    ├── tickets/
    │   ├── TicketsListPage.tsx ← רשימת כל הפניות
    │   ├── TicketDetailPage.tsx← פניה בודדת + צ'אט + עריכה
    │   └── CreateTicketPage.tsx← טופס יצירת פניה חדשה
    ├── users/
    │   ├── UsersListPage.tsx   ← רשימת משתמשים (admin בלבד)
    │   ├── UserDetailPage.tsx  ← פרטי משתמש (admin בלבד)
    │   └── CreateUserPage.tsx  ← יצירת משתמש (admin בלבד)
    └── NotFoundPage.tsx        ← דף 404
```

---

## 4. מבנה הנתיבים (Routing)

```
/                          → redirect ל-/login
/login                     → LoginPage
/register                  → RegisterPage

/dashboard/admin           → AdminDashboard          [AuthGuard + RoleGuard(admin)]
/dashboard/agent           → AgentDashboard           [AuthGuard + RoleGuard(agent)]
/dashboard/customer        → CustomerDashboard        [AuthGuard + RoleGuard(customer)]

/tickets                   → TicketsListPage          [AuthGuard]
/tickets/create            → CreateTicketPage         [AuthGuard]
/tickets/:ticketId         → TicketDetailPage         [AuthGuard]

/dashboard/admin/statuses  → AdminAddStatus           [AuthGuard + RoleGuard(admin)]
/dashboard/admin/priorities→ AdminAddPriority         [AuthGuard + RoleGuard(admin)]
/dashboard/admin/users     → UsersListPage            [AuthGuard + RoleGuard(admin)]
/dashboard/admin/users/:id → UserDetailPage           [AuthGuard + RoleGuard(admin)]
/dashboard/admin/users/create → CreateUserPage        [AuthGuard + RoleGuard(admin)]

*                          → NotFoundPage
```

כל הנתיבים עטופים בנתיב-אב `/` שמרנדר `<Layout>`.

---

## 5. ניהול State (AuthContext)

**קובץ**: `src/context/AuthContext.tsx`

### מבנה ה-State

```ts
interface AuthState {
  isAuthenticated: boolean;
  token: string | null;
  user: User | null;
}
```

### מנגנון

- ממומש עם **`useReducer`** עם שני actions: `LOGIN` ו-`LOGOUT`.
- **אתחול מ-localStorage**: בטעינה ראשונה קורא `token` ו-`user` מ-localStorage (עם הגנה מפני JSON פגום דרך `getSafeUser()`).
- **`login(token, user)`**: שומר ב-localStorage + מפעיל dispatch LOGIN.
- **`logout()`**: מוחק מ-localStorage + מפעיל dispatch LOGOUT + מציג SweetAlert2.
- **`useAuth()`**: hook לגישה מכל מקום (זורק שגיאה אם נקרא מחוץ ל-Provider).

### Provider Wrapping (main.tsx)

```
QueryClientProvider
  └── AuthProvider
        └── BrowserRouter
              └── App
```

---

## 6. Guards (Route Protection)

### AuthGuard (`src/guards/AuthGuard.tsx`)
- בודק `state.isAuthenticated`.
- אם `false` → `<Navigate to="/login" replace />`.
- אחרת → מרנדר `children`.

### RoleGuard (`src/guards/RoleGuard.tsx`)
- מקבל `allowedRoles: Role[]`.
- אם אין `state.user` → `/login`.
- אם `state.user.role` לא ב-`allowedRoles` → `/`.
- אחרת → מרנדר `children`.

---

## 7. שכבת API (Services)

כל הservices משתמשים ב-**axios** עם Bearer token. Pattern קבוע:

```ts
const authHeaders = (token: string) => ({
  headers: { Authorization: `Bearer ${token}` }
});
```

### authService
| פונקציה | Method | Endpoint |
|---|---|---|
| `register(data)` | POST | `/auth/register` |
| `login(data)` | POST | `/auth/login` |

### ticketsService
| פונקציה | Method | Endpoint |
|---|---|---|
| `getAllTickets(token)` | GET | `/tickets` |
| `getTicketById(token, id)` | GET | `/tickets/:id` |
| `createTicket(token, data)` | POST | `/tickets` |
| `deleteTicket(token, id)` | DELETE | `/tickets/:id` |
| `patchTicket(token, id, data)` | PATCH | `/tickets/:id` |

### commentsService
| פונקציה | Method | Endpoint |
|---|---|---|
| `getComment(ticketId, token)` | GET | `/tickets/:id/comments` |
| `createComment(ticketId, token, content)` | POST | `/tickets/:id/comments` |

### usersService
| פונקציה | Method | Endpoint |
|---|---|---|
| `getAll(token)` | GET | `/users` |
| `getUserById(token, id)` | GET | `/users/:id` |
| `createUser(token, data)` | POST | `/users` |

### statusesService
| פונקציה | Method | Endpoint |
|---|---|---|
| `getStatuses(token)` | GET | `/statuses` |
| `createStatus(token, name)` | POST | `/statuses` |

### priorityService
| פונקציה | Method | Endpoint |
|---|---|---|
| `getPriorities(token)` | GET | `/priorities` |
| `createPriority(token, name)` | POST | `/priorities` |

---

## 8. TypeScript Types

### `src/types/AuthData.ts`
```ts
interface AuthFormInputs { name?: string; email: string; password: string; }
type Role = "customer" | "agent" | "admin";
interface User { id?: number; name: string; email: string; role: Role; created_at: string; }
interface CreateUser { name: string; email: string; password: string; role: Role; }
```

### `src/types/TicketsData.ts`
```ts
interface Ticket {
  id: number; subject: string; description: string;
  status_id: number; priority_id: number;
  status_name: string; priority_name: string;
  created_by: number; assigned_to: number;
  created_at: string; updated_at: string;
}
interface TicketCreate { subject: string; description: string; status_id: number; priority_id: number; assigned_to: number; }
interface TicketUpdate { status_id?: number; priority_id?: number; assigned_to?: number; }
interface status { id: number; name: string; }
interface priority { id: number; name: string; }
```

### `src/types/CommentData.ts`
```ts
interface Comment {
  id: number; ticket_id: number; author_id: number; content: string;
  author_name: string; author_email: string; created_at: string;
}
interface CommentCreate { content: string; }
```

---

## 9. קומפוננטות — תיאור מפורט

### Layout (`src/components/layout/Layout.tsx`)
- **מעטפת גלובלית** עם `direction: 'rtl'` (עברית).
- מרנדר `<Header>` בראש.
- אם `role === "admin"` → מרנדר `<AdminSidebar>` בצד ימין (fixed, 260px) + מוסיף `marginRight: 260px` ל-main.
- `<Outlet>` מרנדר את תוכן הנתיב הנוכחי.

### Header (`src/components/layout/Header.tsx`)
- מוצג רק אם יש `user` ב-state.
- מציג: שם המשתמש, Avatar עם ראשית השם.
- כפתור "דשבורד" → ניווט ל-`/dashboard/${user.role}`.
- כפתור "התנתק" → SweetAlert2 לאישור → `logout()` → ניווט ל-`/login`.

### AuthForm (`src/components/authForm/AuthForm.tsx`)
- קומפוננטה **גנרית** לשני מצבים: `"login"` ו-`"register"`.
- ב-register מציגה גם שדה שם.
- משתמש ב-`react-hook-form` + ולידציה `required`.
- קורא ל-`sendData(data)` שמועבר כ-prop.

### AdminSidebar (`src/components/adminSettings/AdminSidebar.tsx`)
- Fixed sidebar, 260px, מימין, מתחת ל-Header (top: 64px).
- שני חלקים: ניווט ראשי + הגדרות.
- `useLocation()` לסימון הנתיב הפעיל (`selected`).
- נתיבים: דשבורד, כל הטיקטים, רשימת משתמשים, יצירת משתמש, ניהול סטטוסים, ניהול עדיפויות.

### AdminAddStatus / AdminAddPriority
- מבנה זהה: `useQuery` לטעינת רשימה + `useMutation` להוספה + `local state` לשדה ה-input.
- `queryClient.invalidateQueries` מעדכן את הרשימה מיידית לאחר הוספה.
- צביעת Chip לפי שם הסטטוס/עדיפות (Hebrew + English).

---

## 10. עמודים — לוגיקה מפורטת

### LoginPage / RegisterPage
- **לא** עטופים ב-AuthGuard (נגישים לכולם).
- לאחר login/register מצליח: קוראים ל-`login(token, user)` מה-context → SweetAlert2 הצלחה → ניווט לדשבורד הרלוונטי לפי `user.role`.
- שגיאה: SweetAlert2 שגיאה.
- RegisterPage מנווט ל-`/login` לאחר הרשמה (במקום ישירות לדשבורד).

### AdminDashboard
- **שני useQuery במקביל**: `getAllTickets` + `usersService.getAll`.
- **חישובי KPI** (מחושבים בזמן render):
  - `openTicketsCount` = סופר טיקטים שאינם 'closed'
  - `closedTicketsCount` = כל שאר הטיקטים
  - `highPriorityCount` = טיקטים פתוחים עם priority 'high'
  - `resolvedRate` = אחוז סגורים מהכל
  - `recentTickets` = 5 הטיקטים האחרונים ממוינים לפי `created_at DESC`
  - `agents` = משתמשים עם `role === 'agent'`
- **`getUserName(userId)`** = מחפש שם מתוך `users` לפי id.
- `getPriorityStyle` / `getStatusStyle` = מחזירים צבעים לפי שם (תמיכה ב-Hebrew + English).
- לחיצה על כרטיס טיקט → ניווט ל-`/tickets/:id`.

### AgentDashboard
- פשוט מאוד: עוטף `<TicketsListPage>` ישירות.

### CustomerDashboard
- Static UI עם שני כרטיסים: "הפניות שלי" (→ `/tickets`) + "פניה חדשה" (→ `/tickets/create`).

### TicketsListPage
- `useQuery` לטיקטים + `useQuery` לשמות משתמשים.
- כפתור "פניה חדשה" מוצג **רק** ל-customers.
- כרטיסים קליקביליים → navigate ל-`/tickets/:id`.
- מצב ריק מוצג עם כפתור "צור פניה ראשונה".

### TicketDetailPage
- **4 useQuery** רצות במקביל: ticket, comments, statuses, priorities.
- **useQuery 5** לagents (רק אם `role === "admin"`, `enabled: role === "admin"`).
- **3 useMutation**:
  - `updateTicketMutation`: עדכון status_id / priority_id (agent + admin).
  - `updateTicketAgent`: עדכון assigned_to (admin בלבד).
  - `addCommentMutation`: הוספת תגובה + מנקה את שדה הטקסט.
  - `deleteTicketMutation`: מחיקת טיקט (admin בלבד) + חזרה ל-`/tickets`.
- **תגובות**: מוצגות כ-chat-style (WhatsApp-like). תגובת המשתמש הנוכחי בצד שמאל, אחרים בצד ימין.
- **isTicketClosed**: אם סגור — מציג Lock וחוסם כתיבת תגובות.
- **Customer**: רואה רק Chip סטטי, לא יכול לשנות status/priority.
- **Agent/Admin**: רואים `<Select>` לשינוי status ו-priority.
- **Admin בלבד**: כפתור מחיקה (disabled אם יש תגובות), Select לשיוך נציג.

### CreateTicketPage
- `react-hook-form` עם ולידציה `required` על subject ו-description.
- לאחר יצירה מוצלחת: ניווט ישירות לעמוד הטיקט החדש (`/tickets/${res.data.id}`).
- שדות שנשלחים: `subject`, `description` בלבד (backend קובע ערכי ברירת מחדל לשאר).

### UsersListPage (admin בלבד)
- Grid עם כרטיסים לכל משתמש: Avatar, שם, Chip תפקיד, אימייל, כפתור "צפה בפרטים".
- ניווט ל-`/dashboard/admin/users/:id` בלחיצה.

### UserDetailPage (admin בלבד)
- קורא `getUserById` לפי `userId` מ-params.
- מציג: Avatar, שם, Chip תפקיד, אימייל, תאריך יצירה.

### CreateUserPage (admin בלבד)
- `react-hook-form` עם 4 שדות: name, email, password, role (Select).
- לאחר יצירה: ניווט ל-`/dashboard/admin/users/${res.data.id}`.

### NotFoundPage
- `direction: 'rtl'`, gradient רקע.
- כפתורי "חזרה לדף הבית" ו"חזרה אחורה".

---

## 11. React Query — queryKeys

| queryKey | נתונים | מי קורא |
|---|---|---|
| `["tickets"]` | רשימת כל הטיקטים | TicketsListPage, AgentDashboard |
| `["admin-tickets"]` | רשימת כל הטיקטים (admin) | AdminDashboard |
| `["ticket", id]` | טיקט בודד | TicketDetailPage |
| `["comments", id]` | תגובות לטיקט | TicketDetailPage |
| `["statuses"]` | רשימת סטטוסים | TicketDetailPage, AdminAddStatus |
| `["priorities"]` | רשימת עדיפויות | TicketDetailPage, AdminAddPriority |
| `["users"]` | כל המשתמשים | AdminDashboard, TicketsListPage |
| `["user"]` | כל המשתמשים (UsersListPage) | UsersListPage |
| `["user", id]` | משתמש בודד | UserDetailPage |
| `["agents"]` | כל המשתמשים (admin only) | TicketDetailPage |

---

## 12. תפקידים (Roles) וגישות

| תפקיד | דשבורד | צפייה בטיקטים | יצירת טיקט | עריכת טיקט | מחיקת טיקט | ניהול משתמשים | ניהול סטטוסים/עדיפויות |
|---|---|---|---|---|---|---|---|
| **customer** | `/dashboard/customer` | כן | כן | לא | לא | לא | לא |
| **agent** | `/dashboard/agent` | כן | לא | כן (status/priority) | לא | לא | לא |
| **admin** | `/dashboard/admin` | כן | לא | כן (הכל + assigned_to) | כן | כן | כן |

---

## 13. UX ועיצוב

- **כיוון**: RTL בכל המערכת (`direction: 'rtl'`).
- **שפת ממשק**: עברית.
- **Notifications**: SweetAlert2 לכל פעולת auth (login, register, logout).
- **Loading states**: `<CircularProgress>` בכל useQuery.
- **Error states**: `<Alert severity="error">` מוצג.
- **Hover animations**: `translateY(-4px)` + shadow על כרטיסים.
- **Priority colors**: אדום (high) / צהוב (medium) / ירוק (low).
- **Status colors**: כחול (open) / צהוב (in_progress) / ירוק (closed).
- **Chat UI**: צ'אט ב-TicketDetailPage עם עיצוב WhatsApp-like, רקע מנוקד.
- **Sticky sidebar**: עמודת הפרטים ב-TicketDetailPage עם `position: sticky, top: 80`.
