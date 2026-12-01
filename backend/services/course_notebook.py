"""Reading notes belonging to a private course conversation."""

from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from backend.services.course_chat import CourseChatStore
from backend.services.course_sources import course_page_text
from backend.services.course_video import simplified


@dataclass(frozen=True)
class NoteDraft:
    origin: str
    kind: str
    title: str
    excerpt: str
    sources: list
    turn: int | None = None


def source_location(source):
    if source.get("kind") == "material":
        return source["location"]
    if source.get("kind") == "video":
        return f"课堂 · {source.get('time_range', '')}".rstrip(" ·")
    if source.get("page"):
        return f"教材 · PDF 第 {source['page']} 页"
    return simplified(source.get("chapter") or "教材摘录")


def source_note(source, page=None):
    """Take the page/clip the student is actually reading, including its highlight."""
    source = dict(source)
    kind = source.get("kind") if source.get("kind") in {"video", "material"} else "book"
    if kind == "book" and page is not None and page != source.get("page"):
        source = {"page": page, "title": "自动控制原理", "bbox": None}
    excerpt = source.get("excerpt") or ""
    if kind == "book" and not excerpt and source.get("page"):
        excerpt = course_page_text(source["page"])[:1200]
    source["excerpt"] = simplified(excerpt)
    title = simplified(source.get("title") or source.get("chapter") or "自动控制原理")
    # Answer-local labels can change. Notes keep the identity of the source.
    if kind == "material":
        identity = [source["material_id"], source["unit"], source["excerpt"]]
    elif kind == "video":
        identity = [source.get("transcript") or title, source.get("digest"), source.get("start_ms"),
                    source.get("end_ms")]
    else:
        identity = [source.get("page"), source.get("bbox"), source["excerpt"]]
    digest = sha256(json.dumps(identity, ensure_ascii=False).encode("utf-8")).hexdigest()
    # Earlier slide notes share the persisted "book-" namespace with other written sources.
    origin = ("video-" if kind == "video" else "book-") + digest
    return NoteDraft(origin, kind, title, source["excerpt"], [source])


def answer_note(message, turn, question):
    if message.get("error") or not message.get("content") or type(turn) is not int or turn < 0:
        raise ValueError("这条回答还不能保存。")
    title = " ".join((question or "助教回答").split())[:120]
    return NoteDraft(f"answer-{turn}", "answer", title or "助教回答", simplified(message["content"]),
                     list(message.get("sources") or []), turn)


class CourseNotebook(CourseChatStore):
    def _connect(self):
        db = super()._connect()
        try:
            db.execute(
                "CREATE TABLE IF NOT EXISTS course_notes ("
                "id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE, "
                "origin TEXT NOT NULL, snapshot TEXT NOT NULL, title TEXT NOT NULL, "
                "comment TEXT NOT NULL DEFAULT '', UNIQUE(chat_id, origin))"
            )
        except Exception:
            db.close()
            raise
        return db

    def save(self, token, draft):
        """Return True for a new note. Repeated clicks preserve subsequent edits."""
        key = self._key(token)
        with closing(self._connect()) as db, db:
            if key is None or not db.execute("SELECT 1 FROM chats WHERE id = ?", (key,)).fetchone():
                raise KeyError("请重新打开这条对话。")
            cursor = db.execute(
                "INSERT INTO course_notes(chat_id,origin,snapshot,title) VALUES(?,?,?,?) "
                "ON CONFLICT(chat_id,origin) DO NOTHING",
                (key, draft.origin, json.dumps(asdict(draft), ensure_ascii=False), draft.title),
            )
            return cursor.rowcount == 1

    def notes(self, token):
        key = self._key(token)
        if key is None or not self.database.exists():
            return []
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id,snapshot,title,comment FROM course_notes WHERE chat_id=? ORDER BY id DESC", (key,)
            )
            return [{**json.loads(snapshot), "id": note_id, "title": title, "comment": comment}
                    for note_id, snapshot, title, comment in rows]

    def update(self, token, note_id, title, comment):
        if not title.strip():
            raise ValueError("请给笔记起个名字。")
        with closing(self._connect()) as db, db:
            result = db.execute("UPDATE course_notes SET title=?,comment=? WHERE id=? AND chat_id=?",
                                (title.strip(), comment.strip(), note_id, self._key(token)))
            return bool(result.rowcount)

    def remove(self, token, note_id):
        with closing(self._connect()) as db, db:
            result = db.execute("DELETE FROM course_notes WHERE id=? AND chat_id=?", (note_id, self._key(token)))
            return bool(result.rowcount)


def export_markdown(notes):
    lines = ["# 自动控制原理 · 学习笔记"]
    for note in notes:
        lines.extend(["", f"## {note['title']}"])
        if note["comment"]:
            lines.extend(["", note["comment"]])
        if note["excerpt"]:
            lines.extend(["", *[f"> {line}" for line in note["excerpt"].splitlines()]])
        for source in note["sources"]:
            label = f"[{source['id']}] " if source.get("id") else ""
            title = simplified(source.get("title") or source.get("chapter") or "自动控制原理")
            lines.append(f"\n- {label}{title} · {source_location(source)}")
    return "\n".join(lines) + "\n"
