"""Anonymous classroom feedback. The student code grants no access to individual responses."""

from contextlib import closing
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3

from backend.services.grade_export import _text as spreadsheet_text


LEVELS = ("理解了", "想再看一个例题", "需要重新讲解")
RATINGS = ("未评价", "回答有帮助", "解释不清楚", "答案可能有误", "引用没有对上")
ACTIONS = ("下节课补讲", "补充例题", "核对答案与引用", "已更新课程资料")
DEFAULT_DB = Path(__file__).resolve().parents[2] / "output" / "course-feedback" / "feedback.sqlite3"
PUBLIC_FIELDS = "code, title, opened, closed, action, announcement"


def location_label(source, page=None):
    if not source:
        return ""
    if source.get("kind") in ("video", "material"):
        location = source.get("time_range") if source["kind"] == "video" else source.get("location")
        if location:
            return f"{str(source.get('title') or '课程资料')[:110]} · {str(location)[:50]}"
        return ""
    page = page or source.get("page")
    return f"教材 PDF 第 {page} 页" if type(page) is int and page > 0 else ""


def _key(token):
    if not isinstance(token, str) or not 20 <= len(token) <= 128:
        raise ValueError("此链接无效，请重新打开。")
    return sha256(token.encode()).hexdigest()


def question_example(question, answer):
    """Only the text explicitly selected for review, in exactly the form shown to the student."""
    def excerpt(value):
        clean = re.sub(r"([?#&](?:amp;)?(?:chat|invite|feedback_manage|pilot_manage)=)[A-Za-z0-9_.-]+", r"\1…", value or "")
        return clean if len(clean) <= 1200 else clean[:1199] + "…"
    return excerpt(question), excerpt(answer)


class ClassroomFeedback:
    def __init__(self, database=None):
        self.database = Path(database or os.getenv("COURSE_FEEDBACK_DATABASE") or DEFAULT_DB)

    def _connect(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            db.executescript("""
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS lessons (
                    code TEXT PRIMARY KEY, owner TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
                    opened TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, closed TEXT, action TEXT, announcement TEXT
                );
                CREATE TABLE IF NOT EXISTS responses (
                    id INTEGER PRIMARY KEY, lesson TEXT NOT NULL REFERENCES lessons(code), receipt TEXT NOT NULL,
                    level TEXT NOT NULL, rating TEXT NOT NULL, location TEXT NOT NULL, note TEXT NOT NULL,
                    reviewed INTEGER NOT NULL DEFAULT 0, UNIQUE(lesson,receipt)
                );
                CREATE TABLE IF NOT EXISTS examples (
                    response_id INTEGER PRIMARY KEY REFERENCES responses(id) ON DELETE CASCADE,
                    question TEXT NOT NULL, answer TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shared_samples (
                    response_id INTEGER PRIMARY KEY REFERENCES responses(id) ON DELETE CASCADE,
                    sample TEXT NOT NULL
                );
            """)
        except sqlite3.Error:
            db.close()
            raise
        return db

    def open(self, title):
        title = title.strip()
        if not title or len(title) > 100:
            raise ValueError("请填写 1 至 100 个字的课堂主题。")
        owner = secrets.token_urlsafe(32)
        with closing(self._connect()) as db, db:
            while True:
                code = "".join(secrets.choice("23456789ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(8))
                if db.execute("INSERT INTO lessons(code,owner,title) VALUES(?,?,?) ON CONFLICT(code) DO NOTHING",
                              (code, _key(owner), title)).rowcount:
                    return code, owner

    def student_view(self, code):
        with closing(self._connect()) as db:
            row = db.execute(f"SELECT {PUBLIC_FIELDS} FROM lessons WHERE code=?", (code,)).fetchone()
            return dict(row) if row else None

    def submit(self, code, receipt, level, rating="未评价", location="", note="", example=None, evaluation=None):
        if level not in LEVELS or rating not in RATINGS or len(note) > 500 or len(location) > 180:
            raise ValueError("请核对反馈选项，补充说明最多 500 字。")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            lesson = db.execute("SELECT closed FROM lessons WHERE code=?", (code,)).fetchone()
            if not lesson or lesson["closed"]:
                raise ValueError("本轮已结束或课堂码无效。")
            person = _key(receipt)
            db.execute("""INSERT INTO responses(lesson,receipt,level,rating,location,note) VALUES(?,?,?,?,?,?)
                ON CONFLICT(lesson,receipt) DO UPDATE SET level=excluded.level, rating=excluded.rating,
                    location=excluded.location, note=excluded.note, reviewed=0
                WHERE level!=excluded.level OR rating!=excluded.rating OR location!=excluded.location OR note!=excluded.note
                """, (code, person, level, rating, location.strip(), note.strip()))
            response_id = db.execute("SELECT id FROM responses WHERE lesson=? AND receipt=?", (code, person)).fetchone()[0]
            if example is not None:
                question, answer = question_example(*example)
                change = db.execute("""INSERT INTO examples(response_id, question, answer) VALUES(?,?,?)
                    ON CONFLICT(response_id) DO UPDATE SET question=excluded.question, answer=excluded.answer
                    WHERE question!=excluded.question OR answer!=excluded.answer""", (response_id, question, answer))
            else:
                change = db.execute("DELETE FROM examples WHERE response_id=?", (response_id,))
            if change.rowcount:
                db.execute("UPDATE responses SET reviewed=0 WHERE id=?", (response_id,))
            # A replacement without the second, independent opt-in withdraws consent.
            if evaluation is None:
                db.execute("DELETE FROM shared_samples WHERE response_id=?", (response_id,))
            elif example:
                db.execute("INSERT OR REPLACE INTO shared_samples VALUES (?,?)",
                           (response_id, json.dumps(evaluation, ensure_ascii=False, allow_nan=False)))
            else:
                raise ValueError("请先确认愿意分享的问答。")

    def evaluation_batch(self, owner):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            row = db.execute("SELECT title,code,closed FROM lessons WHERE owner=?", (_key(owner),)).fetchone()
            if not row or not row["closed"]:
                raise ValueError("请在收集结束后，再导入本轮自愿分享的问答。")
            selected = db.execute("""SELECT sample FROM shared_samples s
                JOIN responses r ON r.id=s.response_id WHERE r.lesson=? ORDER BY r.id""", (row["code"],))
            samples = {}
            for item in selected:
                sample = json.loads(item[0])
                samples.setdefault(sample["id"], sample)
            if not samples:
                raise ValueError("本轮没有学生授权用于评测的问答。")
            title = row["title"].replace("/", "／").replace("\\", "＼")
            return f"{title} · 自愿反馈 {row['code']}", list(samples.values())

    def results(self, owner):
        with closing(self._connect()) as db:
            row = db.execute(f"SELECT {PUBLIC_FIELDS} FROM lessons WHERE owner=?", (_key(owner),)).fetchone()
            if not row:
                raise ValueError("没有找到这节课，请检查教师管理链接。")
            responses = db.execute("SELECT id,level,rating,location,note,reviewed,question,answer,"
                                   "shared_samples.response_id IS NOT NULL AS shared FROM responses "
                                   "LEFT JOIN examples ON examples.response_id=responses.id "
                                   "LEFT JOIN shared_samples ON shared_samples.response_id=responses.id WHERE lesson=? "
                                   "ORDER BY reviewed, id DESC", (row["code"],))
            return dict(row), [dict(entry) for entry in responses]

    def close(self, owner):
        with closing(self._connect()) as db, db:
            db.execute("UPDATE lessons SET closed=coalesce(closed,CURRENT_TIMESTAMP) WHERE owner=?", (_key(owner),))

    def publish(self, owner, action, announcement):
        if action not in ACTIONS or len(announcement) > 500:
            raise ValueError("请选择教学安排，说明最多 500 字。")
        with closing(self._connect()) as db, db:
            if not db.execute("UPDATE lessons SET action=?, announcement=? WHERE owner=?",
                              (action, announcement.strip(), _key(owner))).rowcount:
                raise ValueError("没有找到这节课。")

    def mark(self, owner, entry_id, reviewed):
        with closing(self._connect()) as db, db:
            changed = db.execute("""UPDATE responses SET reviewed=? WHERE id=? AND lesson IN
                (SELECT code FROM lessons WHERE owner=?)""", (int(reviewed), entry_id, _key(owner)))
            if not changed.rowcount:
                raise ValueError("没有找到本轮反馈。")


def feedback_csv(lesson, entries):
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("课堂主题", "理解程度", "助教评价", "资料位置", "匿名意见", "自愿附上的问题", "自愿附上的回答",
                     "教师已阅", "教学调整", "调整说明"))
    for entry in entries:
        writer.writerow([spreadsheet_text(value) for value in (lesson["title"], entry["level"], entry["rating"],
                         entry["location"], entry["note"], entry["question"], entry["answer"], "是" if entry["reviewed"] else "否",
                         lesson["action"], lesson["announcement"])])
    return output.getvalue().encode("utf-8-sig")
