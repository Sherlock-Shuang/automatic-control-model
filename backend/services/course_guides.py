"""Teacher-authored explanations, separate from student conversations and evaluation records."""
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4


DEFAULT_DB = Path(__file__).resolve().parents[2] / "output" / "course-guides" / "approved.sqlite3"


def _path():
    return Path(os.getenv("COURSE_GUIDES_DATABASE") or DEFAULT_DB)


def question_key(text):
    # In a formula, case, signs, units and adjacent numbers may all be meaningful.
    text = text.strip().removeprefix("请问").strip().rstrip("？?。").strip()
    return re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)


def evidence_id(topic, source):
    if not source or source.get("page") != topic["page"]:
        return ""
    body = [topic["id"], topic["ask"], topic["title"], topic["page"], topic["anchor"], source["excerpt"]]
    return sha256(json.dumps(body, ensure_ascii=False).encode()).hexdigest()


def _connect():
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=5)
    db.execute("""CREATE TABLE IF NOT EXISTS guides (
        topic TEXT PRIMARY KEY, version TEXT NOT NULL, evidence TEXT NOT NULL,
        answer TEXT NOT NULL, aliases TEXT NOT NULL)""")
    return db


def _rows(db):
    return {topic: {"version": version, "evidence": evidence, "answer": answer, "aliases": json.loads(aliases)}
            for topic, version, evidence, answer, aliases in db.execute(
                "SELECT topic,version,evidence,answer,aliases FROM guides")}


def records():
    if not _path().is_file():
        return {}
    with closing(_connect()) as db:
        return _rows(db)


def available():
    """An unavailable supplement must not take the whole course offline."""
    try:
        return records()
    except (OSError, sqlite3.Error, ValueError):
        return {}


def _check_form(text):
    if re.search(r"\[[SVP]\d+\]|https?://|(?:invite|pilot_manage|feedback_manage|chat)="
                 r"|[A-Za-z0-9_-]{40,}|[\w.+-]+@[\w.-]+\.[a-z]+|(?<!\d)1[3-9]\d{9}(?!\d)", text, re.I):
        raise ValueError("请去掉来源编号、网址、凭证和个人信息。教材出处会自动附上。")


def publish(catalog, topic, source, version, evidence, answer, aliases):
    if not evidence or evidence != evidence_id(topic, source):
        raise ValueError("教材依据已变或无法核对。请重新打开知识点，核对原文再发布。")
    answer = answer.strip()
    aliases = [q.strip() for q in aliases if q.strip()]
    keys = [question_key(q) for q in aliases]
    if len(answer) < 5 or len(answer) > 1800 or len(keys) > 4 or any(not 4 <= len(k) <= 140 for k in keys):
        raise ValueError("讲解需要 5 至 1800 字。相同问法最多 4 条，每条 4 至 140 字。")
    for part in (answer, *aliases):
        _check_form(part)
    if any("\n" in q or "\r" in q for q in aliases):
        raise ValueError("请把每个问法单独写成一行。")
    topic_id = topic["id"]
    with closing(_connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        entries = _rows(db)
        if entries.get(topic_id, {}).get("version", "") != version:
            raise ValueError("这条讲解已更新。请重新读取，核对后再保存。")
        reserved = {question_key(t["ask"]) for t in catalog.values()}
        reserved.update(question_key(q) for key, row in entries.items() if key != topic_id for q in row["aliases"])
        if len(set(keys)) != len(keys) or reserved.intersection(keys):
            raise ValueError("有问法重复，或与已有问题相同。保留其他问法即可。")
        db.execute("""INSERT OR REPLACE INTO guides(topic,version,evidence,answer,aliases)
                      VALUES(?,?,?,?,?)""", (topic_id, uuid4().hex, evidence, answer, json.dumps(aliases)))


def withdraw(topic_id, version):
    with closing(_connect()) as db, db:
        result = db.execute("DELETE FROM guides WHERE topic=? AND version=?", (topic_id, version))
        if result.rowcount != 1:
            raise ValueError("这条讲解已更新或已撤下。请重新读取后核对。")
