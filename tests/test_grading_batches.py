import asyncio
import csv
import sqlite3
from hashlib import sha256
from io import StringIO
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import homework
from backend.models.schemas import GradingReportResponse, SavedTask
from backend.services import grading_batches as batches, report_store


@pytest.fixture
def sample(tmp_path, monkeypatch):
    task = SavedTask(task_id="hw", title="控制系统", question_text="求极点。", standard_answer="-1",
                     rubric=[{"step_id": 1, "description": "正确极点", "points": 10}])
    monkeypatch.setattr(homework, "tasks_db", {task.task_id: task})
    monkeypatch.setattr(report_store, "REPORTS_DIR", tmp_path / "reports")
    files = [("2345678 甲.png", b"sample one"), ("作业.pdf", b"sample two")]
    manifest = {"files": [{"name": name, "size": len(data), "sha256": sha256(data).hexdigest()}
                          for name, data in files]}
    app = FastAPI()
    app.include_router(homework.router, prefix="/teacher/grading")
    batch = str(uuid4())
    with TestClient(app) as client:
        yield client, task, batch, f"/teacher/grading/tasks/hw/batches/{batch}", files, manifest


def upload_all(sample):
    client, task, batch, url, files, manifest = sample
    assert client.put(url, json=manifest).is_success
    for pos, (name, data) in enumerate(files):
        assert client.put(f"{url}/files/{pos}", files={"file": (name, data)}).is_success


async def success(task, data, name, student_id):
    return GradingReportResponse(task_id=task.task_id, filename=name, student_id=student_id,
                                 max_score=10, total_score=8, status="graded",
                                 overall_feedback="极点正确。", question_text=task.question_text,
                                 standard_answer=task.standard_answer, rubric=task.rubric)


def test_legacy_batch_opens_without_fabricating_timing_or_attribution(sample):
    _, task, batch, _, _, _ = sample
    path = batches._path()
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as db:
        db.executescript(batches._SCHEMA)
        db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?,?)",
                   (batch, task.task_id, "{}", "legacy", "2026-01-01", 0, 1))
        db.execute("INSERT INTO items(batch_id,position,name,size,sha256,operation,state) "
                   "VALUES (?,?,?,?,?,?,?)", (batch, 0, "试卷.png", 3, "a"*64, "legacy", "done"))
    loaded = batches.get_batch(task.task_id, batch)
    assert loaded["done"] == 1 and loaded["state"] == "completed"
    assert loaded["first_report_at"] is None and loaded["items"][0]["disposition"] is None
    assert batches.get_batch(task.task_id, batch) == loaded


def test_upload_and_dispatch_are_separate_and_replayable(sample, monkeypatch):
    client, task, batch, url, files, manifest = sample
    assert not batches.has_pending_work()
    assert client.get(url.rsplit("/", 1)[0]).json() == {"batches": []}
    draft = client.put(url, json=manifest).json()
    assert draft["total"] == 2 and draft["state"] == "uploading"
    assert draft["items"][0]["sha256"] == manifest["files"][0]["sha256"]
    assert client.put(url, json=manifest).json() == draft
    assert client.put(url, json={**manifest, "regrade": True}).status_code == 409
    assert client.put(url, json={"files": manifest["files"]*2}).status_code == 422
    assert client.get(url.replace("/hw/", "/unknown/")).status_code == 404
    assert client.post(url+"/submit").status_code == 404
    assert client.post(url+"/retry").status_code == 404
    name, data = files[0]
    assert client.put(url+"/files/0", files={"file": (name, b"wrong")}).status_code == 409
    assert client.put(url+"/files/0", files={"file": (name, data)}).json()["uploaded"] == 1
    assert client.put(url+"/files/0", files={"file": (name, data)}).json()["uploaded"] == 1
    with pytest.raises(batches.GradingBatchError, match="未传完"):
        batches.validate_dispatch("hw", batch, "submit", 0)
    upload_all(sample)
    assert not batches.has_pending_work()
    expected = {"generation": 0, "finished": False}
    assert batches.validate_dispatch("hw", batch, "submit", 0) == expected
    assert asyncio.run(batches.run_one(batch, 0))["pending"] is False
    assert batches.prepare_dispatch("hw", batch, "submit", 0) == expected
    assert batches.has_pending_work()
    task.question_text = "新一版题目"
    calls = []
    async def grade(snapshot, *args):
        calls.append(snapshot.question_text)
        return await success(snapshot, *args)
    monkeypatch.setattr(batches, "grade_submission", grade)
    assert asyncio.run(batches.run_one(batch, 0))["done"] == 1
    assert batches.has_pending_work()
    assert batches.prepare_dispatch("hw", batch, "submit", 0) == expected
    assert asyncio.run(batches.run_one(batch, 0))["state"] == "completed"
    assert not batches.has_pending_work()
    assert batches.prepare_dispatch("hw", batch, "submit", 0)["finished"]
    assert calls == ["求极点。", "求极点。"]
    detail = client.get(url).json()
    for item in detail["items"]:
        assert report_store.get_source(item["report_id"])[0].read_bytes() == files[item["index"]][1]
    rows = list(csv.reader(StringIO(client.get("/teacher/grading/tasks/hw/grades.csv").content.decode("utf-8-sig"))))
    assert len(rows) == 3 and all(r[5] == "8.0" for r in rows[1:])
    assert client.put(url+"/files/0", files={"file": files[0]}).json()["state"] == "completed"


def test_crash_recovers_existing_report_then_retries_failed_items_only(sample, monkeypatch):
    client, task, batch, url, files, _ = sample
    upload_all(sample)
    batches.prepare_dispatch("hw", batch, "submit", 0)
    calls = []
    async def grade(task, data, name, student):
        calls.append(name)
        if name == files[1][0] and calls.count(name) == 1:
            raise RuntimeError("unknown upstream error")
        return await success(task, data, name, student)
    monkeypatch.setattr(batches, "grade_submission", grade)
    def crash_before_receipt(*args):
        raise SystemExit("simulated worker exit after report commit")
    with monkeypatch.context() as patch:
        patch.setattr(batches, "_finish", crash_before_receipt)
        with pytest.raises(SystemExit):
            asyncio.run(batches.run_one(batch, 0))
    # Another delivery must wait for the old lease. Once expired it reuses the saved report.
    assert asyncio.run(batches.run_one(batch, 0))["retry_after"] > 0
    with batches._connection(write=True) as db:
        db.execute("UPDATE items SET lease_until=? WHERE state='running'", (time.time()-1,))
    assert asyncio.run(batches.run_one(batch, 0))["done"] == 1
    terminal = asyncio.run(batches.run_one(batch, 0))
    assert terminal["failed"] == 1 and not terminal["pending"]
    assert batches.prepare_dispatch("hw", batch, "submit", 0)["finished"]
    assert len(report_store.task_grade_rows("hw")[1]) == 1
    before = client.get(url).json()["items"][0]["report_id"]
    review = {"reviewer": "教师", "reason": "已核对", "scores": [{"step_id": 1, "points_awarded": 9}]}
    assert client.post("/teacher/grading/reports/"+before+"/review", json=review).is_success
    assert batches.prepare_dispatch("hw", batch, "retry", 0) == {"generation": 1, "finished": False}
    assert batches.prepare_dispatch("hw", batch, "retry", 0) == {"generation": 1, "finished": False}
    assert batches.prepare_dispatch("hw", batch, "submit", 0) == {"generation": 0, "finished": True}
    assert not asyncio.run(batches.run_one(batch, 0))["pending"]
    with pytest.raises(batches.GradingBatchError):
        batches.prepare_dispatch("hw", batch, "retry", 2)
    assert asyncio.run(batches.run_one(batch, 1))["done"] == 2
    assert calls == [files[0][0], files[1][0], files[1][0]]
    assert batches.prepare_dispatch("hw", batch, "retry", 0)["finished"]
    reports, failures = report_store.task_grade_rows("hw")
    assert not failures and len(reports) == 2
    reviewed = report_store.get_report(before)
    assert reviewed.total_score == 9 and reviewed.status == "reviewed"


def test_two_batches_share_a_file_across_workers_and_legacy_browser(sample, monkeypatch):
    client, task, first, _, files, spec = sample
    name, data = files[0]
    second = str(uuid4())
    manifest = batches.BatchManifest.model_validate({"files": spec["files"][:1]})
    for batch in (first, second):
        batches.create(task, batch, manifest)
        batches.upload("hw", batch, 0, name, data)
        batches.prepare_dispatch("hw", batch, "submit", 0)
    calls = []
    async def both():
        started, release = asyncio.Event(), asyncio.Event()
        async def grade(*args):
            calls.append(1)
            started.set()
            await release.wait()
            return await success(*args)
        monkeypatch.setattr(batches, "grade_submission", grade)
        a = asyncio.create_task(batches.run_one(first, 0))
        await asyncio.wait_for(started.wait(), 5)
        b = await batches.run_one(second, 0)
        assert b["pending"] and b["retry_after"] > 0
        release.set()
        assert (await a)["done"] == 1
        assert (await batches.run_one(second, 0))["done"] == 1
    asyncio.run(both())
    report_id = batches.get_batch("hw", first)["items"][0]["report_id"]
    history = batches.get_batch("hw", second)
    assert history["items"][0]["report_id"] == report_id and len(calls) == 1
    assert history["reused"] == 1 and history["items"][0]["disposition"] == "reused"
    original = batches.get_batch("hw", first)
    assert original["graded"] == 1
    assert 0 < original["accepted_at"] <= original["first_report_at"] == original["last_result_at"]
    key = batches._operation("hw", manifest.files[0], first, False)
    replay = client.post("/teacher/grading/grade_homework_batch", data={"task_id":"hw"},
                         files={"files":(name,data)}, headers={"Idempotency-Key":key})
    assert replay.json()["results"][0]["report_id"] == report_id
    review = {"reviewer": "教师", "reason": "已核对", "scores": [{"step_id": 1, "points_awarded": 9}]}
    assert client.post("/teacher/grading/reports/"+report_id+"/review", json=review).is_success
    redo = str(uuid4())
    batches.create(task, redo, manifest.model_copy(update={"regrade":True}))
    batches.upload("hw", redo, 0, name, data)
    batches.prepare_dispatch("hw", redo, "submit", 0)
    csv_url = "/teacher/grading/tasks/hw/grades.csv"
    assert client.get(csv_url).headers["X-Course-Grade-Pending"] == "1"
    monkeypatch.setattr(batches, "grade_submission", success)
    asyncio.run(batches.run_one(redo, 0))
    result = batches.get_batch("hw", redo)
    assert result["regraded"] == 1 and result["items"][0]["prior_report_id"] == report_id
    assert result["items"][0]["report_id"] != report_id
    snapshot = client.get(csv_url)
    assert snapshot.headers["X-Course-Grade-Pending"] == "0"
    assert snapshot.headers["X-Course-Grade-Reports"] == "1"
    rows = list(csv.reader(StringIO(snapshot.content.decode("utf-8-sig"))))
    assert len(rows) == 2 and rows[1][6] == "9.0" and rows[1][8] == report_id


def test_new_python_process_reads_staged_papers_without_web_client(sample):
    client, _, batch, url, _, _ = sample
    upload_all(sample)
    batches.prepare_dispatch("hw", batch, "submit", 0)
    # The new process receives just the message identifiers and the volume location.
    code = """
import asyncio, sys
from pathlib import Path
from backend.services import grading_batches as queue, report_store
from backend.models.schemas import GradingReportResponse
report_store.REPORTS_DIR = Path(sys.argv[1])
async def model(task, data, name, student):
    assert data in (b"sample one", b"sample two") and task.standard_answer == "-1"
    return GradingReportResponse(task_id=task.task_id, filename=name, student_id=student,
                                 max_score=10, total_score=8, status="graded", overall_feedback="OK")
queue.grade_submission = model
while asyncio.run(queue.run_one(sys.argv[2], 0))["pending"]:
    pass
"""
    run = subprocess.run([sys.executable, "-c", code, str(report_store.REPORTS_DIR), batch],
                         cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=60)
    assert run.returncode == 0, run.stderr.decode(errors="replace")
    assert client.get(url).json()["done"] == 2
    assert len(report_store.task_grade_rows("hw")[0]) == 2
