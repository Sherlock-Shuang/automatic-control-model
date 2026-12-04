"""Durable classroom uploads and fenced processing on the private grading volume."""

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, StrictBool, field_validator, model_validator

from backend.models.schemas import TaskCreateRequest
from backend.services import grading_requests, report_store
from backend.services.grading import MAX_FILE_BYTES, grade_submission
from backend.services.pdf_utils import extract_student_id_from_filename


class GradingBatchError(ValueError):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


class BatchFile(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0, le=MAX_FILE_BYTES, strict=True)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("name")
    @classmethod
    def accepted_name(cls, name):
        if (any(ord(c) < 32 for c in name) or "/" in name or "\\" in name
                or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png", ".pdf"}):
            raise ValueError("请选择文件名完整的 JPG、PNG 或 PDF 答卷。")
        return name


class BatchManifest(BaseModel):
    files: list[BatchFile] = Field(min_length=1, max_length=1000)
    regrade: StrictBool = False

    @model_validator(mode="after")
    def distinct_files(self):
        if len({(f.name, f.sha256) for f in self.files}) != len(self.files):
            raise ValueError("同一批次中重复选择了相同的答卷。")
        return self


_SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY, task_id TEXT NOT NULL, snapshot TEXT NOT NULL,
    manifest_hash TEXT NOT NULL, created_at TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0, activated INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS batch_tasks ON batches(task_id,created_at);
CREATE TABLE IF NOT EXISTS items (
    batch_id TEXT NOT NULL, position INTEGER NOT NULL, name TEXT NOT NULL,
    size INTEGER NOT NULL, sha256 TEXT NOT NULL, operation TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'missing', error TEXT, report_id TEXT,
    lease TEXT, lease_until REAL, PRIMARY KEY(batch_id,position)
);
CREATE INDEX IF NOT EXISTS batch_operations ON items(operation,state,lease_until);
CREATE TABLE IF NOT EXISTS inputs (
    batch_id TEXT NOT NULL, position INTEGER NOT NULL, data BLOB NOT NULL,
    PRIMARY KEY(batch_id,position)
);
"""
LEASE_SECONDS = 90


def _path():
    return Path(report_store.REPORTS_DIR) / "class-batches" / "queue.sqlite3"


def has_pending_work():
    """Keep an activated batch awake between consecutive durable queue deliveries."""
    path = _path()
    try:
        path.stat()
    except FileNotFoundError:
        return False
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)
    try:
        return db.execute("SELECT 1 FROM items WHERE state IN ('queued','running') LIMIT 1").fetchone() is not None
    finally:
        db.close()


@contextmanager
def _connection(*, write=False):
    path = _path()
    path.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='inputs'").fetchone():
            db.executescript("BEGIN IMMEDIATE;" + _SCHEMA + "COMMIT;")
        if db.execute("PRAGMA user_version").fetchone()[0] == 0:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                db.execute("ALTER TABLE batches ADD COLUMN accepted_at REAL")
                db.execute("ALTER TABLE items ADD COLUMN disposition TEXT")
                db.execute("ALTER TABLE items ADD COLUMN finished_at REAL")
                db.execute("ALTER TABLE items ADD COLUMN prior_report_id TEXT")
                db.execute("CREATE INDEX item_paper ON items(sha256,name,state)")
                db.execute("PRAGMA user_version=1")
            db.commit()
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db
        db.commit()
    finally:
        db.close()


def _lookup(db, task_id, batch_id):
    row = db.execute("SELECT * FROM batches WHERE id=? AND task_id=?", (batch_id, task_id)).fetchone()
    if row is None:
        raise GradingBatchError(404, "未找到这项作业的批改批次。")
    return row


def _summary(db, batch):
    counts = {row[0]: row[1] for row in db.execute(
        "SELECT state, COUNT(*) FROM items WHERE batch_id=? GROUP BY state", (batch["id"],))}
    total = sum(counts.values())
    queued, running, done, failed = (counts.get(s, 0) for s in ("queued","running","done","failed"))
    if not batch["activated"]:
        state = "uploading"
    elif not (queued or running):
        state = "completed"
    elif running or done or failed:
        state = "running"
    else:
        state = "queued"
    stats = db.execute("""
        SELECT MIN(CASE WHEN state='done' THEN finished_at END) AS first_report_at,
               MAX(finished_at) AS last_result_at,
               COUNT(CASE WHEN state='done' AND disposition='new' THEN 1 END) AS graded,
               COUNT(CASE WHEN state='done' AND disposition='reused' THEN 1 END) AS reused,
               COUNT(CASE WHEN state='done' AND disposition='regraded' THEN 1 END) AS regraded
        FROM items WHERE batch_id=?
    """, (batch["id"],)).fetchone()
    return {"id": batch["id"], "task_id": batch["task_id"], "generation": batch["generation"],
            "created_at": batch["created_at"], "state": state, "total": total,
            "accepted_at": batch["accepted_at"], **dict(stats),
            "uploaded": total - counts.get("missing", 0), "queued": queued, "running": running,
            "done": done, "failed": failed}


def _detail(db, batch):
    rows = db.execute('SELECT position AS "index",name,size,sha256,state,error,report_id,'
                      'disposition,finished_at,prior_report_id FROM items '
                      'WHERE batch_id=? ORDER BY position', (batch["id"],))
    return {**_summary(db, batch), "items": [dict(row) for row in rows]}


def list_batches(task_id):
    with _connection() as db:
        rows = db.execute("SELECT * FROM batches WHERE task_id=? ORDER BY created_at DESC", (task_id,))
        return {"batches": [_summary(db, row) for row in rows]}


def get_batch(task_id, batch_id):
    with _connection() as db:
        return _detail(db, _lookup(db, task_id, batch_id))


def pending_files(task_id):
    if not _path().is_file():
        return 0
    with _connection() as db:
        return db.execute("SELECT COUNT(*) FROM items i JOIN batches b ON b.id=i.batch_id "
                          "WHERE b.task_id=? AND i.state IN ('running','queued')", (task_id,)).fetchone()[0]


def _operation(task_id, file, batch_id, regrade):
    # Match the per-file Idempotency-Key used by the earlier browser-based queue.
    identity = [task_id, file.name, file.sha256]
    if regrade:
        identity.append(batch_id)
    return sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def create(task, batch_id, manifest):
    batch_id = str(UUID(str(batch_id)))
    signature = sha256(manifest.model_dump_json().encode()).hexdigest()
    with _connection(write=True) as db:
        batch = db.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
        if batch is not None:
            if batch["task_id"] != task.task_id or batch["manifest_hash"] != signature:
                raise GradingBatchError(409, "该批次编号已用于另一份作业或文件清单。")
        else:
            snapshot = task.model_dump_json(exclude={"save_receipts", "originals"})
            db.execute("INSERT INTO batches(id,task_id,snapshot,manifest_hash,created_at) VALUES (?,?,?,?,?)",
                       (batch_id, task.task_id, snapshot, signature, datetime.now(timezone.utc).isoformat()))
            db.executemany("INSERT INTO items(batch_id,position,name,size,sha256,operation) VALUES (?,?,?,?,?,?)",
                           [(batch_id, i, f.name, f.size, f.sha256, _operation(task.task_id, f, batch_id, manifest.regrade))
                            for i, f in enumerate(manifest.files)])
            batch = _lookup(db, task.task_id, batch_id)
        return _detail(db, batch)


def upload(task_id, batch_id, index, filename, data):
    digest = sha256(data).hexdigest()
    with _connection(write=True) as db:
        batch = _lookup(db, task_id, batch_id)
        row = db.execute("SELECT * FROM items WHERE batch_id=? AND position=?", (batch_id, index)).fetchone()
        if not row:
            raise GradingBatchError(404, "文件序号不在这批答卷中。")
        if (row["name"], row["size"], row["sha256"]) != (filename, len(data), digest):
            raise GradingBatchError(409, "文件名或内容与本批清单不一致，请重新选择原文件。")
        if row["state"] == "missing":
            db.execute("INSERT INTO inputs VALUES (?,?,?)", (batch_id, index, data))
            db.execute("UPDATE items SET state='uploaded' WHERE batch_id=? AND position=?", (batch_id, index))
        return _summary(db, batch)


def _dispatch(db, task_id, batch_id, action, expected_generation, *, activate):
    if (action not in {"submit", "retry"} or type(expected_generation) is not int or expected_generation < 0
            or (action == "submit" and expected_generation != 0)):
        raise GradingBatchError(422, "无效的后台批改请求。")
    batch = _lookup(db, task_id, batch_id)
    progress = _summary(db, batch)
    current = progress["generation"]
    target = 0 if action == "submit" else expected_generation + 1
    if expected_generation > current:
        raise GradingBatchError(409, "请刷新批次进度后重试。")
    finished = progress["state"] == "completed"
    if target < current:
        return {"generation": target, "finished": True}
    if target == current and batch["activated"]:
        return {"generation": target, "finished": finished}
    if action == "submit":
        if progress["uploaded"] != progress["total"]:
            raise GradingBatchError(409, "还有答卷未传完，请先补齐上传。")
    elif not finished or not progress["failed"]:
        raise GradingBatchError(409, "本批中没有可以重新批改的失败答卷。")
    if activate:
        previous = "uploaded" if action == "submit" else "failed"
        db.execute("UPDATE batches SET generation=?,activated=1,accepted_at=COALESCE(accepted_at,?) WHERE id=?",
                   (target, time.time(), batch_id))
        db.execute("UPDATE items SET state='queued',error=NULL WHERE batch_id=? AND state=?", (batch_id, previous))
    return {"generation": target, "finished": False}


def validate_dispatch(task_id, batch_id, action, expected_generation):
    """Read-only preflight. Only the durable message consumer may activate items."""
    with _connection() as db:
        return _dispatch(db, task_id, batch_id, action, expected_generation, activate=False)


def prepare_dispatch(task_id, batch_id, action, expected_generation):
    with _connection(write=True) as db:
        return _dispatch(db, task_id, batch_id, action, expected_generation, activate=True)


def _claim(batch_id, generation):
    now = time.time()
    with _connection(write=True) as db:
        batch = db.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
        if batch is None or not batch["activated"] or batch["generation"] != generation:
            return None
        # Process one paper per batch at a time. The operation lock also covers a repeated
        # paper shared by two classroom batches. A dead worker's lease is reclaimable.
        if db.execute("SELECT 1 FROM items WHERE batch_id=? AND state='running' AND lease_until>?",
                      (batch_id, now)).fetchone():
            return None
        item = db.execute("""
            SELECT * FROM items AS i
             WHERE i.batch_id=? AND (i.state='queued' OR (i.state='running' AND i.lease_until<=?))
               AND NOT EXISTS (SELECT 1 FROM items busy WHERE busy.operation=i.operation
                               AND busy.state='running' AND busy.lease_until>?)
             ORDER BY position LIMIT 1
        """, (batch_id, now, now)).fetchone()
        if item is None:
            return None
        lease = str(uuid4())
        db.execute("UPDATE items SET state='running',lease=?,lease_until=? WHERE batch_id=? AND position=?",
                   (lease, now + LEASE_SECONDS, batch_id, item["position"]))
        return {**dict(item), "lease": lease, "task": json.loads(batch["snapshot"])}


def _renew(item):
    with _connection(write=True) as db:
        return db.execute("UPDATE items SET lease_until=? WHERE batch_id=? AND position=? AND lease=?",
                          (time.time()+LEASE_SECONDS, item["batch_id"], item["position"], item["lease"])).rowcount > 0


async def _heartbeat(item):
    while True:
        await asyncio.sleep(LEASE_SECONDS / 3)
        if not await asyncio.to_thread(_renew, item):
            return


def _source(item):
    with _connection() as db:
        row = db.execute("SELECT data FROM inputs WHERE batch_id=? AND position=?",
                         (item["batch_id"], item["position"])).fetchone()
        if row is None or sha256(row["data"]).hexdigest() != item["sha256"]:
            raise ValueError("答卷内容校验失败，请检查持久盘。")
        return row["data"]


def _record_model_run(item, task_id):
    """Persist attribution before grading, including a crash between report and queue commits."""
    with _connection(write=True) as db:
        prior = db.execute("""
            SELECT i.report_id FROM items i JOIN batches b ON b.id=i.batch_id
            WHERE b.task_id=? AND i.sha256=? AND i.name=? AND i.state='done' AND i.report_id IS NOT NULL
            ORDER BY i.finished_at DESC, b.created_at DESC LIMIT 1
        """, (task_id, item["sha256"], item["name"])).fetchone()
        db.execute("UPDATE items SET disposition=?,prior_report_id=? WHERE batch_id=? AND position=? AND lease=?",
                   ("regraded" if prior else "new", prior[0] if prior else None,
                    item["batch_id"], item["position"], item["lease"]))


def _finish(item, report_id, error):
    with _connection(write=True) as db:
        changed = db.execute("UPDATE items SET state=?,report_id=?,error=?,lease=NULL,lease_until=NULL,finished_at=?,"
                             "disposition=COALESCE(disposition,?) "
                             "WHERE batch_id=? AND position=? AND lease=?",
                             ("failed" if error else "done", report_id, error, time.time(), None if error else "reused",
                              item["batch_id"], item["position"], item["lease"])).rowcount
        if changed and not error:
            # The committed report owns the verified original from here on.
            db.execute("DELETE FROM inputs WHERE batch_id=? AND position=?", (item["batch_id"], item["position"]))


def _worker_progress(batch_id, generation):
    with _connection() as db:
        row = db.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
        if row is None or row["generation"] != generation or not row["activated"]:
            return {"pending": False, "retry_after": 0, "state": "inactive", "done": 0, "failed": 0}
        summary = _summary(db, row)
        pending = summary["queued"] + summary["running"] > 0
        return {"pending": pending, "retry_after": 5 if summary["running"] else 0,
                **{key: summary[key] for key in ("state", "done", "failed")}}


async def run_one(batch_id, generation):
    """One delivery handles at most one file; another delivery can resume expired work."""
    item = await asyncio.to_thread(_claim, batch_id, generation)
    if item:
        heartbeat = asyncio.create_task(_heartbeat(item))
        report_id = None
        try:
            task = TaskCreateRequest.model_validate(item["task"])
            payload = ["grade_homework_batch", task.task_id, None, [[item["name"], item["sha256"]]]]
            request = await asyncio.to_thread(grading_requests.reserve, item["operation"], payload, lambda: item["task"])
            report_id = request.report_id(0)
            async with grading_requests.serialize(request):
                data = await asyncio.to_thread(_source, item)
                async def grade(*args):
                    await asyncio.to_thread(_record_model_run, item, task.task_id)
                    return await grade_submission(*args)
                report = await grading_requests.grade_file(
                    TaskCreateRequest.model_validate(request.task), data, item["name"],
                    extract_student_id_from_filename(item["name"]), request, 0, grade)
        except Exception:
            await asyncio.to_thread(_finish, item, report_id, "本份答卷批改或保存失败，请检查后重试。")
        else:
            await asyncio.to_thread(_finish, item, report.report_id, None)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
    progress = await asyncio.to_thread(_worker_progress, batch_id, generation)
    if not item and progress["pending"]:
        progress["retry_after"] = 5
    return progress


def task_failures(task_id):
    if not _path().exists():
        return []
    with _connection() as db:
        rows = db.execute("SELECT DISTINCT name,error,operation,report_id FROM items i JOIN batches b ON b.id=i.batch_id "
                          "WHERE b.task_id=? AND i.state='failed' "
                          "AND NOT EXISTS (SELECT 1 FROM items ok WHERE ok.operation=i.operation AND ok.state='done')",
                          (task_id,))
        return [{"filename": row["name"], "student_id": extract_student_id_from_filename(row["name"]),
                 "report_id": row["report_id"], "error": row["error"]} for row in rows]
