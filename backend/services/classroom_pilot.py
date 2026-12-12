"""Anonymous pre/practice/post trials with role-separated, capability-scoped views."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time

from backend.services import pilot_analysis as analysis


DEFAULT_DB = Path(__file__).resolve().parents[2] / "output" / "course-pilot" / "trial.sqlite3"
STEPS = tuple(analysis.STAGES)
ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
DEFAULT = dict(title="二阶系统的阶跃响应", material="《自动控制原理》教材 PDF 第 68–70 页", version="",
               **analysis.DEFAULT_PAIRS)
SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
    code TEXT PRIMARY KEY, owner TEXT NOT NULL UNIQUE, info TEXT NOT NULL, stage TEXT NOT NULL,
    times TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '', withdrawn INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS people (
    code TEXT NOT NULL REFERENCES trials(code) ON DELETE CASCADE, token TEXT NOT NULL, sid TEXT NOT NULL,
    arm TEXT, practiced INTEGER, PRIMARY KEY(code,token), UNIQUE(code,sid)
);
CREATE TABLE IF NOT EXISTS papers (
    code TEXT NOT NULL, token TEXT NOT NULL, stage TEXT NOT NULL,
    blind TEXT NOT NULL UNIQUE, answers TEXT NOT NULL, scores TEXT, version INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(code,token,stage), FOREIGN KEY (code,token) REFERENCES people(code,token) ON DELETE CASCADE
);
"""


class Problem(ValueError):
    def __init__(self, message, status=409):
        self.status = status
        super().__init__(message)


def _key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,96}", value):
        raise Problem("请在原浏览器重新打开试点。", 403)
    return sha256(value.encode("ascii")).hexdigest()


def _encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def check_pairs(info):
    seen = {(p["z"], p["w"]) for p in analysis.PRACTICE}
    for stage in ("pre", "post"):
        pair = info[stage]
        for p in pair:
            point = (p["z"], p["w"])
            if point in seen:
                raise Problem("前测、练习、后测请使用不同的参数组合。", 422)
            seen.add(point)
        a, b = map(analysis.measures, pair)
        if abs(a[0] - b[0]) < 0.5 or abs(a[1] - b[1]) < 0.02:
            raise Problem(f"{analysis.STAGES[stage]}中两组参数太接近，无法清楚比较超调量和峰值时间。", 422)


def template(info):
    check_pairs(info)
    return dict(info=info, model=analysis.MODEL, prompts=analysis.PROMPTS, rubric=analysis.RUBRIC,
                practice=analysis.PRACTICE, dimensions=analysis.DIMENSIONS,
                references={k: analysis.reference(info[k]) for k in ("pre", "post")})


def _teacher(db, code, owner):
    row = db.execute("SELECT * FROM trials WHERE code=? AND owner=?", (code, _key(owner))).fetchone()
    if not row:
        raise Problem("未找到试点，请检查教师管理链接。", 404)
    return row


def _student(db, code, token, *, required=True):
    trial = db.execute("SELECT code, stage, info, times FROM trials WHERE code=?", (code,)).fetchone()
    if not trial:
        raise Problem("未找到课堂试点，请核对试点码。", 404)
    person = db.execute("SELECT * FROM people WHERE code=? AND token=?", (code, _key(token))).fetchone() if token else None
    if required and not person:
        raise Problem("未找到这台设备的试点记录，请用报名时的浏览器打开。", 403)
    return trial, person


def _results(db, code):
    rows = db.execute("""SELECT p.sid, p.arm, p.practiced, a.scores AS pre, b.scores AS post
        FROM people AS p
        LEFT JOIN papers AS a ON a.code=p.code AND a.token=p.token AND a.stage='pre'
        LEFT JOIN papers AS b ON b.code=p.code AND b.token=p.token AND b.stage='post'
        WHERE p.code=? ORDER BY p.sid""", (code,))
    return [dict(sid=row["sid"], group=row["arm"], practiced=row["practiced"] is not None,
                 pre=json.loads(row["pre"]) if row["pre"] else None, post=json.loads(row["post"]) if row["post"] else None)
            for row in rows]


def _dashboard(db, trial):
    code = trial["code"]
    counts = db.execute("""SELECT COUNT(*) AS registered, COUNT(practiced) AS practice
                           FROM people WHERE code=?""", (code,)).fetchone()
    status = db.execute("""SELECT COUNT(*) AS submitted, COUNT(scores) AS graded,
                           COALESCE(SUM(version),0) AS revisions,
                           COUNT(CASE WHEN stage='pre' THEN 1 END) AS pre,
                           COUNT(CASE WHEN stage='post' THEN 1 END) AS post FROM papers WHERE code=?""",
                        (code,)).fetchone()
    data = dict(code=code, stage=trial["stage"], times=json.loads(trial["times"]), notes=trial["notes"],
                withdrawn=trial["withdrawn"], counts={**dict(counts), **dict(status)}, server_time=int(time.time()),
                **template(json.loads(trial["info"])))
    if trial["stage"] == "done":
        data["results"] = analysis.paired_summary(_results(db, code))
    return data


def _student_view(db, trial, person):
    info, stage = json.loads(trial["info"]), trial["stage"]
    view = dict(title=info["title"], material=info["material"], code=trial["code"], stage=stage,
                since=json.loads(trial["times"])[stage], server_time=int(time.time()), joined=bool(person))
    if not person:
        return view
    view.update(sid=person["sid"], submitted=False)
    if stage in ("pre", "post"):
        submitted = db.execute("SELECT 1 FROM papers WHERE code=? AND token=? AND stage=?",
                               (person["code"], person["token"], stage)).fetchone()
        view.update(submitted=bool(submitted))
        if not submitted:
            view.update(pair=info[stage], model=analysis.MODEL, prompts=analysis.PROMPTS)
    elif stage == "practice":
        view.update(pair=analysis.PRACTICE, model=analysis.MODEL, interactive=person["arm"] == "实验",
                    submitted=person["practiced"] is not None)
    elif stage == "done":
        view.update(dimensions=analysis.DIMENSIONS, model=analysis.MODEL, prompts=analysis.PROMPTS, papers={})
        rows = db.execute("SELECT stage,answers,scores FROM papers WHERE code=? AND token=?",
                          (person["code"], person["token"]))
        for p in rows:
            pair = info[p["stage"]]
            view["papers"][p["stage"]] = dict(pair=pair, answers=json.loads(p["answers"]),
                                               scores=json.loads(p["scores"]), reference=analysis.reference(pair))
    return view


class Pilot:
    def __init__(self, database=None):
        self.path = Path(database or os.getenv("COURSE_PILOT_DATABASE") or DEFAULT_DB)

    @contextmanager
    def connect(self, *, write=False):
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.path, timeout=12)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                db.executescript(SCHEMA)
                db.execute("PRAGMA user_version=1")
            # Read stage, membership and submission counts from a single snapshot.
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def create(self, owner, info):
        key = _key(owner)
        check_pairs(info)
        with self.connect(write=True) as db:
            row = db.execute("SELECT * FROM trials WHERE owner=?", (key,)).fetchone()
            if row:
                if json.loads(row["info"]) != info:
                    raise Problem("本次试点已创建，刷新后可查看。")
                return _dashboard(db, row)
            while True:
                code = "P-" + "".join(secrets.choice(ALPHABET) for _ in range(8))
                if db.execute("INSERT OR IGNORE INTO trials(code,owner,info,stage,times) VALUES(?,?,?,'pre',?)",
                              (code, key, _encode(info), _encode({"pre": int(time.time())}))).rowcount:
                    return _dashboard(db, _teacher(db, code, owner))

    def dashboard(self, code, owner):
        with self.connect() as db:
            return _dashboard(db, _teacher(db, code, owner))

    def view(self, code, token):
        with self.connect() as db:
            return _student_view(db, *_student(db, code, token, required=False))

    def join(self, code, token):
        with self.connect(write=True) as db:
            key = _key(token)
            trial, person = _student(db, code, token, required=False)
            if not person:
                if trial["stage"] != "pre":
                    raise Problem("前测已经结束，请使用原浏览器查看进度。")
                taken = {r[0] for r in db.execute("SELECT sid FROM people WHERE code=?", (code,))}
                if len(taken) >= 500:
                    raise Problem("本次课堂试点已满。")
                while (sid := f"P{secrets.randbelow(900000)+100000}") in taken:
                    pass
                db.execute("INSERT INTO people(code,token,sid) VALUES(?,?,?)", (code, key, sid))
                trial, person = _student(db, code, token)
            return _student_view(db, trial, person)

    def withdraw(self, code, token):
        with self.connect(write=True) as db:
            trial, person = _student(db, code, token)
            if trial["stage"] in ("review", "done"):
                raise Problem("阅卷已开始，试点名单已经锁定。")
            db.execute("DELETE FROM people WHERE code=? AND token=?", (code, person["token"]))
            db.execute("UPDATE trials SET withdrawn=withdrawn+1 WHERE code=?", (code,))
            return {"withdrawn": True}

    def submit(self, code, token, stage, answers):
        with self.connect(write=True) as db:
            trial, person = _student(db, code, token)
            if stage != trial["stage"]:
                raise Problem("老师已切换阶段，本次作答没有提交。请刷新进度。")
            if stage == "practice":
                if answers:
                    raise Problem("练习阶段只记录完成情况。", 422)
                db.execute("UPDATE people SET practiced=COALESCE(practiced,?) WHERE code=? AND token=?",
                           (int(time.time()), code, person["token"]))
            elif stage in ("pre", "post"):
                if len(answers) != 3 or not any(item.strip() for item in answers):
                    raise Problem("请至少回答一道题。未提交的整份试卷将记作缺测。", 422)
                packed = _encode([s.strip() for s in answers])
                existing = db.execute("SELECT answers FROM papers WHERE code=? AND token=? AND stage=?",
                                      (code, person["token"], stage)).fetchone()
                if existing and packed != existing["answers"]:
                    raise Problem("这份答卷已提交，不能覆盖。请刷新进度。")
                if not existing:
                    db.execute("INSERT INTO papers(code,token,stage,blind,answers) VALUES(?,?,?,?,?)",
                               (code, person["token"], stage, secrets.token_hex(12), packed))
            else:
                raise Problem("当前不能提交答卷。")
            return _student_view(db, *_student(db, code, token))

    def advance(self, code, owner, current, notes, expected):
        with self.connect(write=True) as db:
            trial = _teacher(db, code, owner)
            if current != trial["stage"] or current == "done":
                raise Problem("当前进度已变化，请先刷新。")
            progress = _dashboard(db, trial)["counts"]
            if progress != expected:
                raise Problem("刚收到新的课堂记录，请刷新后再确认。")
            if current == "pre":
                if not progress["registered"]:
                    raise Problem("还没有学生参加，请先分享试点码。")
                members = list(db.execute("SELECT token FROM people WHERE code=? ORDER BY sid", (code,)))
                groups = analysis.assigned_groups(len(members))
                db.executemany("UPDATE people SET arm=? WHERE code=? AND token=?",
                               [(group, code, member["token"]) for member, group in zip(members, groups)])
            if current == "review" and progress["submitted"] != progress["graded"]:
                raise Problem("请先完成全部已交答卷的评分。")
            stage = STEPS[STEPS.index(current)+1]
            now = int(time.time())
            db.execute("UPDATE trials SET stage=?,times=?,notes=? WHERE code=?",
                       (stage, _encode({**json.loads(trial["times"]), stage: now}), notes.strip(), code))
            return _dashboard(db, _teacher(db, code, owner))

    def papers(self, code, owner):
        with self.connect() as db:
            trial = _teacher(db, code, owner)
            if trial["stage"] not in ("review", "done"):
                raise Problem("后测结束后方可阅卷。")
            # Ordering by independent random paper ids mixes both tests and does not reveal pairs.
            entries = db.execute("SELECT blind,stage,answers,scores,version FROM papers WHERE code=? ORDER BY blind",
                                 (code,))
            return [dict(id=row["blind"], stage=row["stage"], answers=json.loads(row["answers"]),
                         scores=json.loads(row["scores"]) if row["scores"] else None, version=row["version"])
                    for row in entries]

    def mark(self, code, owner, blind, scores, version):
        with self.connect(write=True) as db:
            if _teacher(db, code, owner)["stage"] != "review":
                raise Problem("当前阶段不能更改分数。")
            if len(scores) != 3 or any(type(s) is not int or s not in (0, 1, 2) for s in scores):
                raise Problem("请按三个维度分别给 0、1 或 2 分。", 422)
            count = db.execute("UPDATE papers SET scores=?,version=version+1 WHERE code=? AND blind=? AND version=?",
                               (_encode(scores), code, blind, version)).rowcount
            if not count:
                raise Problem("评分已更新，请先刷新答卷再复核。")
            return dict(id=blind, scores=scores, version=version+1)

    def export(self, code, owner, kind):
        with self.connect() as db:
            trial = _teacher(db, code, owner)
            if trial["stage"] != "done":
                raise Problem("请先确认并结束阅卷。")
            if kind == "report":
                return analysis.report(_dashboard(db, trial))
            rows = _results(db, code)
            return analysis.csv_export(rows) if kind == "csv" else analysis.detail_export(rows)

    def remove(self, code, owner):
        with self.connect(write=True) as db:
            _teacher(db, code, owner)
            db.execute("DELETE FROM trials WHERE code=?", (code,))
            return {"removed": True}
