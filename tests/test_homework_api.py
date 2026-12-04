"""API contract tests; all writes are isolated in tmp_path."""

from copy import deepcopy
import hashlib
import json
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path
import subprocess
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.api import homework
from backend.models.schemas import GradingReportResponse
from backend.services import report_store


@pytest.fixture
def task_payload():
    return {
        "task_id": "api-stability",
        "title": "离散系统稳定性",
        "question_text": "求 z²-0.5z+0.06=0 的根并判断离散系统稳定性。",
        "standard_answer": "根为 0.2、0.3，系统稳定。",
        "rubric": [
            {"step_id": 1, "description": "求根", "points": 4},
            {"step_id": 2, "description": "稳定性依据", "points": 6},
        ],
    }


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(homework, "tasks_db", {})
    monkeypatch.setattr(homework, "TASKS_FILE", tmp_path / "tasks.json")
    monkeypatch.setattr(report_store, "REPORTS_DIR", tmp_path / "reports")
    app = FastAPI()
    app.include_router(homework.router, prefix="/api")
    with TestClient(app) as isolated_client:
        yield isolated_client


@pytest.fixture
def fake_grade(monkeypatch):
    async def grade_submission(task, file_bytes, filename, student_id, *args, **kwargs):
        pending = filename.startswith("pending")
        report = GradingReportResponse(
            task_id=task.task_id,
            student_id=student_id,
            filename=filename,
            status="needs_review" if pending else "graded",
            total_score=None if pending else 8,
            max_score=10,
            overall_feedback="请由教师复核。",
            warnings=["图像不清楚"] if pending else [],
            review_reasons=["关键公式无法辨认"] if pending else [],
            question_text=task.question_text,
            standard_answer=task.standard_answer,
            rubric=task.rubric,
            extracted_steps=[
                {"step_id": 1, "content": "z1=0.2, z2=0.3", "page_number": 1},
                {"step_id": 2, "content": "系统稳定", "page_number": 1},
            ],
            details=[] if pending else [
                {
                    "step_id": 1, "is_correct": True, "points_awarded": 4,
                    "student_step_ids": [1], "student_step_description": "求根正确",
                    "feedback": "正确",
                },
                {
                    "step_id": 2, "is_correct": False, "points_awarded": 4,
                    "student_step_ids": [2], "student_step_description": "缺少单位圆依据",
                    "feedback": "需给出单位圆判据。",
                },
            ],
        )
        report.ai_total_score = report.total_score
        report.ai_details = deepcopy(report.details)
        return report

    monkeypatch.setattr(homework, "grade_submission", grade_submission)


def create_task(client, payload):
    response = client.post("/api/upload_task", json=payload)
    assert response.status_code == 200, response.text


def test_original_preview_matches_first_ocr_page(client):
    from backend.services.grading import _prepare_pages
    from test_pdf_utils import make_pdf
    pdf = make_pdf(pages=2)
    reply = client.post("/api/assignment/preview", files={"file": ("原题.pdf", pdf, "application/pdf")})
    assert reply.status_code == 200
    assert reply.headers["content-type"] == "image/jpeg"
    assert reply.content == _prepare_pages(pdf, "原题.pdf")[0]
    assert client.post("/api/assignment/preview", files={"file": ("broken.pdf", b"invalid")}).status_code == 422


def keyed_batch(client, task_id, key, uploads):
    return client.post("/api/grade_homework_batch", data={"task_id": task_id},
                       files=[("files", (name, data, "application/octet-stream")) for name, data in uploads],
                       headers={"Idempotency-Key": key})


def test_concurrent_keyed_grades_share_model_and_replay_review(client, task_payload, fake_grade, monkeypatch):
    create_task(client, task_payload)
    task_id = task_payload["task_id"]
    uploads = [("pending.png", b"draft"), ("another.png", b"answer")]
    model = homework.grade_submission
    reserved = homework.grading_requests.reserve
    entered, retry_reserved, release = Event(), Event(), Event()
    calls = []

    def reserve_again(*args):
        result = reserved(*args)
        if entered.is_set():
            retry_reserved.set()
        return result

    async def counted(task, data, filename, student_id):
        calls.append(filename)
        entered.set()
        await asyncio.to_thread(release.wait, 10)
        return await model(task, data, filename, student_id)

    monkeypatch.setattr(homework.grading_requests, "reserve", reserve_again)
    monkeypatch.setattr(homework, "grade_submission", counted)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(keyed_batch, client, task_id, "one-batch", uploads)
        try:
            assert entered.wait(10)
            second = pool.submit(keyed_batch, client, task_id, "one-batch", uploads)
            assert retry_reserved.wait(10)
            assert keyed_batch(client, task_id, "one-batch", uploads[::-1]).status_code == 409
        finally:
            release.set()
        a, b = first.result(), second.result()
    assert a.status_code == b.status_code == 200
    assert a.json() == b.json() and calls == ["pending.png", "another.png"]
    pending, graded = a.json()["results"]
    assert pending["status"] == "needs_review" and graded["status"] == "graded"
    review = {"reviewer": "教师", "reason": "已核对手写答卷",
              "scores": [{"step_id": 1, "points_awarded": 3}, {"step_id": 2, "points_awarded": 6}]}
    for report in (pending, graded):
        assert client.post(f"/api/reports/{report['report_id']}/review", json=review).status_code == 200
    replay = keyed_batch(client, task_id, "one-batch", uploads).json()
    assert replay["summary"]["graded_students"] == 2
    assert all(r["total_score"] == 9 and len(r["review_history"]) == 1 for r in replay["results"])
    assert len(client.get("/api/reports").json()["reports"]) == len(calls) == 2
    for changed in ([("pending.png", b"changed"), uploads[1]], [("renamed.png", b"draft"), uploads[1]]):
        assert keyed_batch(client, task_id, "one-batch", changed).status_code == 409


def test_keyed_batch_recovers_partial_commit_in_fresh_process(client, task_payload, fake_grade, monkeypatch, tmp_path):
    create_task(client, task_payload)
    task_id = task_payload["task_id"]
    save = report_store.save_report
    uploads = [("a.png", b"A"), ("b.png", b"B"), ("bad.txt", b"invalid")]

    def fail_after_original(report):
        if report.filename == "b.png":
            raise OSError("interrupted after saving original, before report commit")
        save(report)

    monkeypatch.setattr(report_store, "save_report", fail_after_original)
    interrupted = keyed_batch(client, task_id, "restart-test", uploads)
    assert interrupted.status_code == 503 and interrupted.headers["Retry-After"] == "1"
    assert interrupted.json()["summary"]["failed_students"] == 2
    assert len(client.get("/api/reports").json()["reports"]) == 1
    # Only durable volume contents cross the process boundary; the model is disabled.
    code = """
from pathlib import Path
import json
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.api import homework
from backend.services import report_store
async def disabled(*args):
    raise AssertionError("model must not run on committed or staged output")
homework.grade_submission = disabled
report_store.REPORTS_DIR = Path("reports")
app = FastAPI()
app.include_router(homework.router)
with TestClient(app) as client:
    for _ in range(2):
        res = client.post("/grade_homework_batch", data={"task_id": "api-stability"},
                          files=[("files", ("a.png", b"A")), ("files", ("b.png", b"B")), ("files", ("bad.txt", b"invalid"))],
                          headers={"Idempotency-Key": "restart-test"})
        assert res.status_code == 200, res.text
        assert res.json()["summary"]["failed_students"] == 1
        assert client.get("/tasks/api-stability/grades.csv").content.decode("utf-8-sig").count("bad.txt") == 1
    print(json.dumps([r["report_id"] for r in res.json()["results"]]))
"""
    environment = dict(os.environ, HOMEWORK_TASKS_PATH=str(tmp_path / "tasks.json"),
                       PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHONIOENCODING="utf-8")
    child = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment,
                           capture_output=True, encoding="utf-8", check=True, timeout=90)
    ids = json.loads(child.stdout.strip().splitlines()[-1])
    assert ids[0] == interrupted.json()["results"][0]["report_id"]
    assert len(set(ids)) == 2
    csv_response = client.get(f"/api/tasks/{task_id}/grades.csv").content.decode("utf-8-sig")
    assert all(csv_response.count(name) == 1 for name, _ in uploads)


def test_keyed_single_replays_stream_and_conflicts_before_stream(client, task_payload, fake_grade):
    create_task(client, task_payload)
    def post(student_id, key="single"):
        return client.post("/api/grade_homework", data={"task_id": task_payload["task_id"], "student_id": student_id},
                           files={"image": ("one.png", b"answer")}, headers={"Idempotency-Key": key})
    first, second = post("test"), post("test")
    assert first.status_code == second.status_code == 200
    assert first.text == second.text and "RESULT:" in first.text
    assert post("another").status_code == 409
    assert keyed_batch(client, task_payload["task_id"], "single", [("one.png", b"answer")]).status_code == 409
    assert post("test", "second-submission").status_code == 200
    assert len(client.get("/api/reports").json()["reports"]) == 2


def test_keyed_single_file_batch_retries_failed_model_with_original_rubric(client, task_payload, fake_grade, monkeypatch):
    create_task(client, task_payload)
    original = homework.grade_submission
    seen = []
    async def flaky(task, *args):
        seen.append(task.rubric[0].points)
        if len(seen) == 1:
            raise RuntimeError("interrupted before producing a report")
        return await original(task, *args)
    monkeypatch.setattr(homework, "grade_submission", flaky)
    def retry():
        return keyed_batch(client, task_payload["task_id"], "one-file", [("quiz.png", b"answer")])
    assert retry().status_code == 503
    updated = deepcopy(task_payload)
    updated["rubric"][0]["points"] = 8
    create_task(client, updated)
    finished = retry()
    assert finished.status_code == 200 and finished.json()["summary"]["graded_students"] == 1
    assert retry().json() == finished.json() and seen == [4, 4]
    csv = client.get(f"/api/tasks/{task_payload['task_id']}/grades.csv").content.decode("utf-8-sig")
    assert csv.count("quiz.png") == 1 and "处理失败" not in csv


@pytest.mark.parametrize("with_files", [False, True])
def test_retried_task_upload_preserves_later_teacher_edits(client, task_payload, monkeypatch, with_files):
    from test_pdf_utils import make_pdf
    pdf = make_pdf(pages=1)
    def save(payload, raw=pdf):
        headers = {"Idempotency-Key": "new-task"}
        if with_files:
            return client.post("/api/upload_task_with_files", data={"task_json": json.dumps(payload)},
                               files={"question": ("first.pdf", raw)}, headers=headers)
        return client.post("/api/upload_task", json=payload, headers=headers)
    first = save(task_payload)
    assert first.status_code == 200
    updated = dict(task_payload, title="教师后来修改的标题")
    create_task(client, updated)
    monkeypatch.setattr(homework, "tasks_db", homework.load_tasks())
    replay = save(task_payload)
    assert replay.status_code == 200 and replay.json() == first.json()
    assert save(updated).status_code == 409
    if with_files:
        assert save(task_payload, raw=b"changed original").status_code == 409
    detail = client.get(f"/api/tasks/{task_payload['task_id']}").json()
    assert detail["title"] == updated["title"] and "save_receipts" not in detail


def create_report(client, task_payload, filename="synthetic.png", file_bytes=b"synthetic image"):
    create_task(client, task_payload)
    response = client.post(
        "/api/grade_homework",
        data={"task_id": task_payload["task_id"], "student_id": "synthetic-student"},
        files={"image": (filename, file_bytes, "image/png")},
    )
    assert response.status_code == 200, response.text
    results = [line.removeprefix("RESULT:").strip() for line in response.text.splitlines() if line.startswith("RESULT:")]
    assert len(results) == 1, response.text
    return json.loads(results[0])


def test_create_list_and_read_task_roundtrip(client, task_payload, tmp_path):
    create_task(client, task_payload)
    listing = client.get("/api/tasks")
    assert listing.status_code == 200
    assert any(item["task_id"] == task_payload["task_id"] for item in listing.json()["tasks"])
    detail = client.get(f"/api/tasks/{task_payload['task_id']}")
    assert detail.status_code == 200
    assert detail.json()["question_text"] == task_payload["question_text"]
    assert detail.json()["rubric"] == task_payload["rubric"]
    saved = json.loads((tmp_path / "tasks.json").read_text(encoding="utf-8"))
    assert saved[task_payload["task_id"]]["question_text"] == task_payload["question_text"]


def test_class_summary_counts_only_teacher_confirmed_scores(client, task_payload, fake_grade):
    url = f"/api/tasks/{task_payload['task_id']}/teaching-summary"
    assert client.get(url).status_code == 404
    first = create_report(client, task_payload)
    second = create_report(client, task_payload, "pending.png")
    create_report(client, task_payload, "unreviewed.png")
    create_report(client, {**task_payload, "task_id": "another-class"})
    assert client.get(url).json() == {"reports": 3, "reviewed": 0, "criteria": []}
    for report, points in [(first, (0, 6)), (second, (4, 6))]:
        review = {"reviewer": "测试教师", "reason": "对照原作业核分",
                  "scores": [{"step_id": i, "points_awarded": score} for i, score in enumerate(points, 1)]}
        assert client.post(f"/api/reports/{report['report_id']}/review", json=review).status_code == 200
    summary = client.get(url).json()
    assert (summary["reports"], summary["reviewed"]) == (3, 2)
    assert [(item["criterion"], item["count"], item["lost"], item["average"]) for item in summary["criteria"]] == [
        ("求根", 2, 1, 2.0), ("稳定性依据", 2, 0, 6.0)]


def test_missing_configured_task_file_does_not_load_root_examples(monkeypatch, tmp_path, task_payload):
    (tmp_path / "tasks.json").write_text(
        json.dumps({task_payload["task_id"]: task_payload}), encoding="utf-8",
    )
    monkeypatch.setattr(homework, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(homework, "TASKS_FILE", tmp_path / "output" / "tasks.json")
    assert homework.load_tasks() == {}


def test_confirmed_originals_survive_reload_edits_and_failed_replacements(client, task_payload, monkeypatch):
    from io import BytesIO
    from PIL import Image
    from test_pdf_utils import make_pdf
    pdf = make_pdf(pages=2)
    png = BytesIO()
    Image.new("RGB", (30, 20), "white").save(png, format="PNG")
    current = "/api/tasks/api-stability/originals/"
    create_task(client, task_payload)
    assert client.get(current + "question").status_code == 404
    files = {"question": ("原题.pdf", pdf, "application/pdf"),
             "answer": ("标答.png", png.getvalue(), "image/png")}
    response = client.post("/api/upload_task_with_files", data={"task_json": json.dumps(task_payload)}, files=files)
    assert response.status_code == 200, response.text
    assert response.json()["originals"] == {"question": "原题.pdf", "answer": "标答.png"}
    monkeypatch.setattr(homework, "tasks_db", homework.load_tasks())
    assert client.get("/api/tasks").json()["tasks"][0]["originals"] == response.json()["originals"]
    task_payload["title"] = "修订标题"
    create_task(client, task_payload)
    task_payload["title"] = "不应保存的标题"
    failed = client.post("/api/upload_task_with_files", data={"task_json": json.dumps(task_payload)},
                         files={"question": ("broken.pdf", b"invalid", "application/pdf")})
    assert failed.status_code == 422
    assert client.get("/api/tasks/api-stability").json()["title"] == "修订标题"
    for kind, (_, raw, mime) in files.items():
        original = client.get(current + kind)
        assert original.status_code == 200 and original.content == raw
        assert original.headers["content-type"] == mime
        assert original.headers["content-disposition"].startswith("inline")
    task_payload["task_id"] = "different-task"
    create_task(client, task_payload)
    assert client.get("/api/tasks/different-task/originals/answer").status_code == 404


def test_explicit_task_file_can_be_loaded(monkeypatch, tmp_path, task_payload):
    path = tmp_path / "teacher-tasks.json"
    path.write_text(json.dumps({task_payload["task_id"]: task_payload}), encoding="utf-8")
    monkeypatch.setattr(homework, "TASKS_FILE", path)
    assert homework.load_tasks()[task_payload["task_id"]].question_text == task_payload["question_text"]


@pytest.mark.parametrize("configured", ["", "output/custom-tasks.json"])
def test_task_path_environment_is_resolved_from_project_root(configured, tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, HOMEWORK_TASKS_PATH=configured, PYTHONPATH=str(project_root), PYTHONIOENCODING="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", "from backend.api.homework import TASKS_FILE; print(TASKS_FILE)"],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", check=True,
    )
    assert Path(result.stdout.strip()) == project_root / (configured or "output/tasks.json")


@pytest.mark.parametrize("question", [None, "", "   "])
def test_new_tasks_require_actual_question_text(client, task_payload, question):
    if question is None:
        task_payload.pop("question_text")
    else:
        task_payload["question_text"] = question
    response = client.post("/api/upload_task", json=task_payload)
    assert response.status_code == 422
    assert client.get("/api/tasks").json()["tasks"] == []


def test_report_is_persisted_and_can_be_read(client, task_payload, fake_grade, tmp_path):
    report = create_report(client, task_payload)
    assert report["report_id"]
    fetched = client.get(f"/api/reports/{report['report_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["total_score"] == 8
    assert fetched.json()["status"] == "graded"
    assert fetched.json()["rubric"] == task_payload["rubric"]
    listing = client.get("/api/reports")
    assert listing.status_code == 200
    assert any(item["report_id"] == report["report_id"] for item in listing.json()["reports"])
    assert list((tmp_path / "reports").glob("*.json"))


def test_original_submission_download_preserves_exact_bytes_and_digest(client, task_payload, fake_grade):
    original_bytes = b"synthetic-original-image\x00\x01\xff\r\n"
    report = create_report(client, task_payload, "original-work.png", original_bytes)
    assert report["filename"] == "original-work.png"
    assert report["source_available"] is True
    assert report["source_sha256"] == hashlib.sha256(original_bytes).hexdigest()
    response = client.get(f"/api/reports/{report['report_id']}/source")
    assert response.status_code == 200
    assert response.content == original_bytes
    assert "original-work.png" in response.headers["content-disposition"]


def test_corrupted_original_submission_is_not_served(client, task_payload, fake_grade, tmp_path):
    report = create_report(client, task_payload)
    source = tmp_path / "reports" / report["report_id"] / "source.png"
    source.write_bytes(b"modified after grading")
    response = client.get(f"/api/reports/{report['report_id']}/source")
    assert response.status_code == 404
    stored = client.get(f"/api/reports/{report['report_id']}").json()
    assert stored["source_sha256"] == report["source_sha256"]
    assert stored["total_score"] == 8


def test_manual_review_saves_score_and_audit_history(client, task_payload, fake_grade):
    report = create_report(client, task_payload)
    report_url = f"/api/reports/{report['report_id']}"
    review = {
        "reviewer": "测试教师",
        "reason": "核对原卷后确认第二项依据完整。",
        "scores": [
            {"step_id": 1, "points_awarded": 4, "feedback": "求根正确"},
            {"step_id": 2, "points_awarded": 6, "feedback": "已包含单位圆依据"},
        ],
    }
    response = client.post(f"{report_url}/review", json=review)
    assert response.status_code == 200, response.text
    stored = client.get(report_url).json()
    assert stored["status"] == "reviewed"
    assert stored["total_score"] == 10
    assert stored["review_history"][-1]["reviewer"] == review["reviewer"]
    assert stored["review_history"][-1]["reason"] == review["reason"]
    assert len(stored["review_history"]) == 1
    assert stored["review_history"][0]["previous_score"] == 8
    assert stored["review_history"][0]["previous_status"] == "graded"
    assert stored["ai_total_score"] == 8
    assert sum(item["points_awarded"] for item in stored["ai_details"]) == 8

    review["reason"] = "再次核对，第二项应得5分。"
    review["scores"][1]["points_awarded"] = 5
    response = client.post(f"{report_url}/review", json=review)
    assert response.status_code == 200, response.text
    stored = client.get(report_url).json()
    assert stored["total_score"] == 9
    assert len(stored["review_history"]) == 2
    assert stored["review_history"][0]["reason"] != stored["review_history"][1]["reason"]
    assert stored["review_history"][1]["previous_score"] == 10
    assert stored["ai_total_score"] == 8


@pytest.mark.parametrize("invalid", ["missing_item", "duplicate_item", "negative", "over_max", "blank_reason", "blank_reviewer"])
def test_invalid_manual_review_does_not_change_report(client, task_payload, fake_grade, invalid):
    report = create_report(client, task_payload)
    report_url = f"/api/reports/{report['report_id']}"
    before = client.get(report_url).json()
    review = {
        "reviewer": "测试教师",
        "reason": "人工核对",
        "scores": [{"step_id": 1, "points_awarded": 4}, {"step_id": 2, "points_awarded": 6}],
    }
    if invalid == "missing_item":
        review["scores"].pop()
    elif invalid == "duplicate_item":
        review["scores"][1]["step_id"] = 1
    elif invalid == "negative":
        review["scores"][0]["points_awarded"] = -1
    elif invalid == "over_max":
        review["scores"][0]["points_awarded"] = 4.1
    elif invalid == "blank_reason":
        review["reason"] = "  "
    else:
        review["reviewer"] = "  "
    response = client.post(f"{report_url}/review", json=review)
    assert response.status_code == 422, response.text
    assert client.get(report_url).json() == before


def test_review_uses_saved_rubric_after_task_changes(client, task_payload, fake_grade):
    report = create_report(client, task_payload)
    updated = deepcopy(task_payload)
    updated["rubric"][0]["points"] = 40
    create_task(client, updated)
    response = client.post(
        f"/api/reports/{report['report_id']}/review",
        json={"reviewer": "测试教师", "reason": "按原评分细则核对", "scores": [
            {"step_id": 1, "points_awarded": 40}, {"step_id": 2, "points_awarded": 6},
        ]},
    )
    assert response.status_code == 422
    assert client.get(f"/api/reports/{report['report_id']}").json()["total_score"] == 8


def test_teacher_can_resolve_a_report_with_no_ai_score(client, task_payload, fake_grade):
    report = create_report(client, task_payload, filename="pending.png")
    assert report["total_score"] is None
    response = client.post(
        f"/api/reports/{report['report_id']}/review",
        json={"reviewer": "测试教师", "reason": "根据清晰原卷人工评分", "scores": [
            {"step_id": 1, "points_awarded": 3}, {"step_id": 2, "points_awarded": 4},
        ]},
    )
    assert response.status_code == 200, response.text
    stored = client.get(f"/api/reports/{report['report_id']}").json()
    assert stored["status"] == "reviewed"
    assert stored["total_score"] == 7
    assert stored["ai_total_score"] is None
    assert stored["review_history"][0]["previous_status"] == "needs_review"


@pytest.mark.parametrize("filenames,expected_average,graded", [
    (["graded.png", "pending.png"], 8, 1),
    (["pending-a.png", "pending-b.png"], None, 0),
])
def test_batch_average_excludes_ungraded_work(client, task_payload, fake_grade, filenames, expected_average, graded):
    create_task(client, task_payload)
    response = client.post(
        "/api/grade_homework_batch",
        data={"task_id": task_payload["task_id"]},
        files=[("files", (filename, b"synthetic image", "image/png")) for filename in filenames],
    )
    assert response.status_code == 200, response.text
    summary = response.json()["summary"]
    assert summary["average_score"] == expected_average
    assert summary["graded_students"] == graded
    assert summary["total_students"] == len(filenames)
    if not graded:
        assert summary["max_score"] is None
        assert summary["min_score"] is None


def test_backend_import_does_not_require_model_credentials(tmp_path):
    env = {key: value for key, value in os.environ.items() if key not in {"DASHSCOPE_API_KEY", "OPENAI_API_KEY"}}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    code = (
        "import dotenv; dotenv.load_dotenv = lambda *a, **k: False; "
        "from backend.main import app; assert app is not None"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env,
        text=True, capture_output=True, timeout=45,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("filename,expected", [
    ("U202115226-答卷.png", "U202115226"), ("扫描件.pdf", None),
    ("U202115226-U202115228.pdf", None),
])
def test_single_submission_without_student_field(client, task_payload, fake_grade, filename, expected):
    create_task(client, task_payload)
    response = client.post("/api/grade_homework", data={"task_id": task_payload["task_id"]},
                           files={"image": (filename, b"synthetic answer", "image/png")})
    assert response.status_code == 200
    result = next(line[7:] for line in response.text.splitlines() if line.startswith("RESULT:"))
    assert json.loads(result)["student_id"] == expected


def test_reference_ocr_is_editable_and_does_not_create_task(client, monkeypatch):
    from backend.services import grading
    from test_pdf_utils import make_pdf
    from unittest.mock import AsyncMock

    transcribe = AsyncMock(side_effect=[r"第一步 $G(s)=1/s$", "第二步 [无法辨认]"])
    monkeypatch.setattr(grading, "transcribe_reference_page_async", transcribe)
    response = client.post("/api/standard_answer/transcribe",
                           files={"file": ("answer.pdf", make_pdf(pages=2), "application/pdf")})
    assert response.status_code == 200, response.text
    assert response.json() == {"draft": "第一步 $G(s)=1/s$\n\n第二步 [无法辨认]", "page_count": 2}
    assert transcribe.await_count == 2
    assert client.get("/api/tasks").json() == {"tasks": []}


def test_bad_reference_or_model_failure_has_no_partial_draft(client, monkeypatch):
    from backend.services import grading
    from test_pdf_utils import make_pdf
    from unittest.mock import AsyncMock

    transcribe = AsyncMock(side_effect=["page 1", RuntimeError("private raw response")])
    monkeypatch.setattr(grading, "transcribe_reference_page_async", transcribe)
    bad = client.post("/api/standard_answer/transcribe", files={"file": ("broken.png", b"bad", "image/png")})
    assert bad.status_code == 422
    transcribe.assert_not_awaited()
    failed = client.post("/api/standard_answer/transcribe",
                         files={"file": ("answer.pdf", make_pdf(pages=2), "application/pdf")})
    assert failed.status_code == 502
    assert "第 2 页" in failed.json()["detail"]
    assert "private" not in failed.text
    assert "draft" not in failed.json()


def test_original_assignment_import_uses_question_prompt_and_keeps_all_pages(client, monkeypatch):
    from backend.services import grading
    from test_pdf_utils import make_pdf
    from unittest.mock import AsyncMock

    transcribe = AsyncMock(side_effect=["题一：给定单位反馈系统", "求出闭环极点。"])
    monkeypatch.setattr(grading, "transcribe_reference_page_async", transcribe)
    response = client.post("/api/assignment/transcribe", files={"file": ("question.pdf", make_pdf(pages=2), "application/pdf")})
    assert response.status_code == 200
    assert response.json() == {"draft": "题一：给定单位反馈系统\n\n求出闭环极点。", "page_count": 2}
    assert len(transcribe.await_args_list) == 2
    assert all(call.kwargs == {"question": True} for call in transcribe.await_args_list)
    assert client.get("/api/tasks").json() == {"tasks": []}


def test_production_entry_authenticates_all_grading_routes_before_processing(monkeypatch):
    from backend.main import app as service

    monkeypatch.setenv("HOMEWORK_API_TOKEN", "synthetic-grading-secret")
    with TestClient(service) as hosted:
        assert hosted.get("/healthz").status_code == 200
        for route in homework.router.routes:
            path = "/api" + route.path.replace("{task_id}", "fixture").replace("{report_id}", "fixture").replace("{kind}", "answer")
            method = sorted(route.methods)[0]
            for authorization in (None, "Basic c3R1ZGVudA==", "Bearer incorrect"):
                headers = {"Authorization": authorization} if authorization else {}
                response = hosted.request(method, path, headers=headers)
                assert response.status_code == 401, path
                assert response.headers["www-authenticate"] == "Bearer"
        # Unknown IDs can't reveal records, but are routed past authentication.
        response = hosted.get("/api/tasks/unknown-smoke-id",
                              headers={"Authorization": "bearer synthetic-grading-secret"})
        assert response.status_code == 404
        monkeypatch.delenv("HOMEWORK_API_TOKEN")
        assert hosted.get("/api/tasks/unknown-smoke-id").status_code == 404
