import csv
from io import StringIO

from backend.services.grade_export import grade_csv
from test_homework_api import client, create_task, fake_grade, task_payload


def rows(data):
    assert data.startswith(b"\xef\xbb\xbf")
    return list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))


def test_task_export_includes_latest_review_and_failed_files(client, task_payload, fake_grade):
    task_id = task_payload["task_id"]
    create_task(client, task_payload)
    create_task(client, {**task_payload, "task_id": "different-task"})
    batch = client.post("/api/grade_homework_batch", data={"task_id": task_id}, files=[
        ("files", (filename, b"synthetic image", "application/octet-stream"))
        for filename in ["U202100001-作答.png", "pending.pdf", "坏文件.txt"]
    ]).json()
    before = rows(grade_csv(batch["results"], batch["summary"]["errors"], task_title=task_payload["title"]))
    assert [row["状态"] for row in before] == ["已有建议分", "待复核", "处理失败"]
    first_id = batch["results"][0]["report_id"]
    response = client.post(f"/api/reports/{first_id}/review", json={
        "reviewer": "测试", "reason": "复核", "scores": [
            {"step_id": 1, "points_awarded": 0}, {"step_id": 2, "points_awarded": 0}],
    })
    assert response.status_code == 200
    exported = client.get(f"/api/tasks/{task_id}/grades.csv")
    assert exported.status_code == 200
    assert exported.headers["content-type"].startswith("text/csv")
    assert exported.headers["content-disposition"].startswith("attachment;")
    records = {row["答卷文件名"]: row for row in rows(exported.content)}
    assert len(records) == 3
    reviewed = records["U202100001-作答.png"]
    assert reviewed["学号"] == "U202100001"
    assert reviewed["状态"] == "教师已复核"
    assert float(reviewed["教师确认分"]) == 0
    assert float(reviewed["AI建议分"]) == 8
    assert records["pending.pdf"]["教师确认分"] == records["pending.pdf"]["AI建议分"] == ""
    assert records["坏文件.txt"]["状态"] == "处理失败"
    assert records["坏文件.txt"]["教师确认分"] == records["坏文件.txt"]["AI建议分"] == ""
    assert rows(client.get("/api/tasks/different-task/grades.csv").content) == []
    assert client.get("/api/tasks/missing/grades.csv").status_code == 404


def test_csv_escapes_formulas_quotes_text_and_uses_legacy_first_review():
    data = grade_csv([{
        "filename": " \"答卷,一\".pdf", "student_id": "=1+2", "status": "reviewed",
        "review_history": [{"previous_score": 0, "previous_status": "graded"},
                           {"previous_score": 6, "previous_status": "reviewed"}],
        "total_score": 9, "max_score": 10,
    }], task_title="@测试")
    row, = rows(data)
    assert row["答卷文件名"] == ' "答卷,一".pdf'
    assert row["学号"] == "'=1+2"
    assert row["作业名称"] == "'@测试"
    assert row["AI建议分"] == "0"
    assert row["教师确认分"] == "9"
