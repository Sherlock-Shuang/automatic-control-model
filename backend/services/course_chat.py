"""Local course conversations. Each unlisted link opens exactly one conversation."""

from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3


DEFAULT_DATABASE = Path(__file__).resolve().parents[2] / "output" / "course-chat" / "history.sqlite3"
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


class CourseChatStore:
    def __init__(self, database=None):
        self.database = Path(database if database is not None else os.getenv("COURSE_CHAT_DATABASE") or DEFAULT_DATABASE)

    def _connect(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database, timeout=10)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS turns ("
                "sequence INTEGER PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id), "
                "question TEXT NOT NULL, answer TEXT NOT NULL)"
            )
            connection.execute("CREATE INDEX IF NOT EXISTS turn_order ON turns(chat_id, sequence)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS turn_images ("
                "turn_id INTEGER PRIMARY KEY REFERENCES turns(sequence) ON DELETE CASCADE, "
                "name TEXT NOT NULL, data BLOB NOT NULL, transcript TEXT NOT NULL)"
            )
        except sqlite3.Error:
            connection.close()
            raise
        return connection

    @staticmethod
    def _key(token):
        if isinstance(token, str) and _TOKEN.fullmatch(token):
            return sha256(token.encode("ascii")).hexdigest()
        return None

    def create_chat(self):
        token = secrets.token_urlsafe(32)
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO chats(id) VALUES (?)", (self._key(token),))
        return token

    def fork_chat(self, token, through_turn):
        """Copy the first through_turn question/answer pairs into a private new chat."""
        parent_key = self._key(token)
        if parent_key is None or not self.database.is_file():
            raise KeyError("未找到原对话")
        if type(through_turn) is not int or not 1 <= through_turn <= 2**63 - 1:
            raise ValueError("请选择一条已保存的回答")
        branch_token = secrets.token_urlsafe(32)
        branch_key = self._key(branch_token)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM chats WHERE id = ?", (parent_key,)).fetchone():
                raise KeyError("未找到原对话")
            db.execute("INSERT INTO chats(id) VALUES (?)", (branch_key,))
            copied = 0
            prefix = db.execute(
                "SELECT sequence, question, answer FROM turns WHERE chat_id = ? ORDER BY sequence LIMIT ?",
                (parent_key, through_turn),
            )
            for original_id, question, answer in prefix:
                cursor = db.execute("INSERT INTO turns(chat_id, question, answer) VALUES (?, ?, ?)",
                                    (branch_key, question, answer))
                db.execute(
                    "INSERT INTO turn_images(turn_id, name, data, transcript) "
                    "SELECT ?, name, data, transcript FROM turn_images WHERE turn_id = ?",
                    (cursor.lastrowid, original_id),
                )
                copied += 1
            if copied != through_turn:
                raise ValueError("这条回答尚未保存")
        return branch_token

    def selected_text(self, token, turn):
        """Read one saved turn without fetching images, transcripts or other messages."""
        key = self._key(token)
        if key is None or type(turn) is not int or not 1 <= turn <= 2**31-1 or not self.database.is_file():
            return None
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT question, answer FROM turns WHERE chat_id=? ORDER BY sequence LIMIT 1 OFFSET ?",
                (key, turn-1),
            ).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def load_chat(self, token):
        """Return messages in turn order, or None when the link is unknown."""
        key = self._key(token)
        if key is None or not self.database.is_file():
            return None
        with closing(self._connect()) as db:
            if not db.execute("SELECT 1 FROM chats WHERE id = ?", (key,)).fetchone():
                return None
            messages = []
            for question, answer, name, data, transcript in db.execute(
                "SELECT question, answer, name, data, transcript FROM turns "
                "LEFT JOIN turn_images ON turn_id = sequence WHERE chat_id = ? ORDER BY sequence", (key,)
            ):
                message = {"role": "user", "content": question}
                if data is not None:
                    message["image"] = {"name": name, "data": data, "transcript": transcript}
                messages.append(message)
                messages.append(json.loads(answer))
            return messages

    def append_turn(self, token, question, assistant_message):
        self.append_turns(token, [(question, assistant_message)])

    def append_turns(self, token, turns):
        """Commit ordered (question, answer) pairs together, including buffered turns."""
        key = self._key(token)
        if key is None:
            raise KeyError("无效的对话链接")
        rows = []
        for question, assistant_message in turns:
            image = None
            if isinstance(question, dict):
                image = question.get("image")
                question = question.get("content")
            if not isinstance(question, str) or not question.strip():
                raise ValueError("问题不能为空")
            if not isinstance(assistant_message, dict) or not isinstance(assistant_message.get("content"), str):
                raise ValueError("回答必须为文本")
            answer = json.dumps({**assistant_message, "role": "assistant"}, ensure_ascii=False, allow_nan=False)
            rows.append((question.strip(), answer, image))
        with closing(self._connect()) as db, db:
            if not db.execute("SELECT 1 FROM chats WHERE id = ?", (key,)).fetchone():
                raise KeyError("未找到对应对话")
            for question, answer, image in rows:
                cursor = db.execute("INSERT INTO turns(chat_id, question, answer) VALUES (?, ?, ?)",
                                    (key, question, answer))
                if image is not None:
                    db.execute("INSERT INTO turn_images(turn_id, name, data, transcript) VALUES (?, ?, ?, ?)",
                               (cursor.lastrowid, image["name"], image["data"], image.get("transcript", "")))


def _recent_turns(messages, limit):
    """Read complete successful turns backwards, tolerating a pending user input."""
    found = 0
    for index in range(len(messages) - 1, 0, -1):
        answer, ask = messages[index], messages[index - 1]
        if (answer.get("role") == "assistant" and ask.get("role") == "user"
                and not answer.get("error") and answer.get("content") and ask.get("content")):
            question = ask["content"]
            transcript = (ask.get("image") or {}).get("transcript")
            if transcript:
                question = question[:280] + "\n题图识别：" + transcript[:650]
            yield question, answer["content"]
            found += 1
            if found == limit:
                break


def recent_history(messages):
    """Provide bounded discussion context separately from retrieved textbook evidence."""
    turns = list(_recent_turns(messages, limit=4))
    return "\n\n".join(
        f"学生：{ask[:320]}\n助教：{answer[:750]}" for ask, answer in reversed(turns)
    )


_FOLLOW_UP = re.compile(
    r"^(?:那[么如果要怎为是再]|那[，,]|它|这(?:个|里|项|些|种|一步|句话|条|是|时|样|两|张图|幅图|道题)|"
    r"(?:图中|图里|题图|刚才的图|上图|上面的图)|"
    r"上述|上面|刚才|前面|其中|前者|后者|为什么[呢吗呀？?。！!]*$|为何[？?。]*$|"
    r"(?:请)?(?:再|继续|举(?:个|一)|换(?:个|一)|详细(?:说|解释)|展开|具体(?:说|点))|"
    r"第[一二三四五六七八九十\d]+(?:步|项|条|个)|(?:能不能|能否|可以|能)(?:再)?(?:举|给)(?:一?个)?例|"
    r"怎么(?:推导|得到|算出来)[的呢？?]*$)"
    r"|(?:这里|上一步|上一问|上一个问题|刚才(?:说|提到)|这个(?:结论|公式|判据|例子)|又会怎样|呢[？?]?$)"
)


def retrieval_query(question, messages):
    """Resolve elliptical follow-ups with earlier local turns, without another model call."""
    question = question.strip()
    if not _FOLLOW_UP.search(question):
        return question
    turns = list(_recent_turns(messages, limit=4))
    if not turns:
        return question
    previous, answer = turns[0]
    topic = next((ask for ask, _ in turns if not _FOLLOW_UP.search(ask)), previous)
    return "\n".join(dict.fromkeys((question, topic[:220], previous[:220], answer[:180])))
