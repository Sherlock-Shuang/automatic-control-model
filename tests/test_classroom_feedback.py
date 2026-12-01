from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from backend.services.classroom_feedback import ACTIONS, LEVELS, RATINGS, ClassroomFeedback, feedback_csv, location_label


def test_round_isolation_and_student_visibility(tmp_path):
    store = ClassroomFeedback(tmp_path / "feedback.db")
    first, owner = store.open("闭环控制")
    other, other_owner = store.open("时域分析")
    person = "student1" * 4
    store.submit(first, person, LEVELS[1], RATINGS[2], "教材 PDF 第 11 页", "=私人留言")
    lesson, entries = store.results(owner)
    assert len(entries) == 1
    assert entries[0]["note"] == "=私人留言"
    assert "'=私人留言" in feedback_csv(lesson, entries).decode("utf-8-sig")
    assert store.results(other_owner)[1] == []
    assert owner not in str(store.student_view(first)) and "私人留言" not in str(store.student_view(first))
    with pytest.raises(ValueError):
        store.results(first)
    with pytest.raises(ValueError):
        store.mark(other_owner, entries[0]["id"], True)
    store.mark(owner, entries[0]["id"], True)
    store.submit(first, person, LEVELS[1], RATINGS[2], "教材 PDF 第 11 页", "=私人留言")
    assert store.results(owner)[1][0]["reviewed"] == 1
    store.submit(first, person, LEVELS[0])
    assert len(store.results(owner)[1]) == 1
    assert store.results(owner)[1][0]["reviewed"] == 0
    store.publish(owner, ACTIONS[0], "补讲正反馈")
    store.close(owner)
    assert store.student_view(first)["announcement"] == "补讲正反馈"
    assert store.student_view(other)["announcement"] is None
    with pytest.raises(ValueError):
        store.submit(first, person, LEVELS[0])


def test_separate_student_process_updates_only_its_own_feedback(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.course_library_gate import app
    from frontend.classroom_feedback import _HostedStudentFeedback
    from backend.services import remote_library

    monkeypatch.setenv("COURSE_FEEDBACK_DATABASE", str(tmp_path / "teacher" / "feedback.db"))
    monkeypatch.setenv("COURSE_LIBRARY_TOKEN", "fixture-library-token")
    teacher = ClassroomFeedback()
    code, owner = teacher.open("单位负反馈")
    client = TestClient(app)
    headers = {"Authorization": "Bearer fixture-library-token"}

    def transport(method, path, **kwargs):
        response = client.request(method, path, headers=headers, **kwargs)
        response.raise_for_status()
        return response.json()

    monkeypatch.setattr(remote_library, "request_json", transport)
    student = _HostedStudentFeedback()
    assert client.get("/feedback/" + code).status_code == 401
    assert student.student_view(code)["title"] == "单位负反馈"
    student.submit(code, "student-private-receipt", LEVELS[1], RATINGS[1], "", "再看一道例题", None)
    student.submit(code, "student-private-receipt", LEVELS[0], RATINGS[1], "", "已听懂", None)
    _, entries = teacher.results(owner)
    assert len(entries) == 1 and entries[0]["note"] == "已听懂"
    public = student.student_view(code)
    assert "note" not in public and "owner" not in public
    assert client.get("/feedback/" + code + "/results", headers=headers).status_code == 404
    teacher.close(owner)
    assert student.student_view(code)["closed"]


def test_concurrent_responses_and_safe_locations(tmp_path):
    store = ClassroomFeedback(tmp_path / "feedback.db")
    code, owner = store.open("反馈")
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda i: store.submit(code, str(i % 4) * 24, LEVELS[1]), range(12)))
    assert len(store.results(owner)[1]) == 4
    assert location_label({"page": 6, "excerpt": "不公开"}, 7) == "教材 PDF 第 7 页"
    assert location_label({"kind": "material", "title": "第一讲", "location": "第 3 张幻灯片"}) == "第一讲 · 第 3 张幻灯片"
    assert location_label({"kind": "video", "title": "第 2 讲", "time_range": "01:00–01:15"}) == "第 2 讲 · 01:00–01:15"


def test_voluntary_example_can_be_withdrawn(tmp_path):
    store = ClassroomFeedback(tmp_path / "feedback.db")
    code, owner = store.open("系统稳定性")
    token = "student_test_receipt" * 2
    example = ("请讲这一步", "参见 /?chat=private_secret")
    store.submit(code, token, LEVELS[1], example=example)
    lesson, rows = store.results(owner)
    assert rows[0]["question"] == example[0] and "private_secret" not in rows[0]["answer"]
    assert "question" not in store.student_view(code)
    store.submit(code, token, LEVELS[1])
    assert store.results(owner)[1][0]["question"] is None


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def test_teacher_refresh_restores_only_the_current_verified_round(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_FEEDBACK_DATABASE", str(tmp_path / "teacher.db"))
    teacher = AppTest.from_string("from frontend.classroom_feedback import render_teacher_feedback\nrender_teacher_feedback()")
    teacher.run()
    click(teacher, "开始收集")
    first = teacher.query_params["feedback_manage"][0]
    first_code = teacher.code[0].value
    store = ClassroomFeedback()
    store.submit(first_code, "synthetic-receipt" * 2, LEVELS[1], note="第一轮的反馈")
    teacher.query_params.clear()
    click(teacher, "刷新反馈")
    assert any(row.value == "第一轮的反馈" for row in teacher.text)
    assert teacher.query_params["feedback_manage"] == [first]

    second_code, second_owner = store.open("另一节课")
    teacher.query_params["feedback_manage"] = [second_owner]
    teacher.run()
    assert teacher.code[0].value == second_code and all(row.value != "第一轮的反馈" for row in teacher.text)
    teacher.query_params["feedback_manage"] = ["invalid-link"]
    teacher.run()
    assert teacher.warning and not teacher.code
    teacher.query_params.clear()
    teacher.run()
    assert not teacher.code


def test_real_student_navigation_teacher_collects_and_closes(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_FEEDBACK_DATABASE", str(tmp_path / "feedback.db"))
    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(tmp_path / "chat.db"))
    monkeypatch.setenv("COURSE_ENTRY_ORIGIN", "https://course.example")
    root = Path(__file__).resolve().parents[1]
    teacher = AppTest.from_file(str(root / "frontend/app.py"), default_timeout=25)
    teacher.run()
    teacher.radio(key="teacher_workspace").set_value("课堂反馈").run()
    click(teacher, "开始收集")
    code = teacher.code[0].value
    assert teacher.code[1].value == "https://course.example/teacher?feedback_manage=" + teacher.query_params["feedback_manage"][0]
    student = AppTest.from_file(str(root / "app.py"), default_timeout=25)
    student.run()
    student.button(key="nav_feedback").click().run()
    student.text_input(key="feedback_join").input(code)
    click(student, "进入课堂")
    assert not any("feedback_manage=" in item.value for item in student.code)
    student.radio[0].set_value(LEVELS[1])
    student.text_area[0].input("希望练习一个反例")
    click(student, "匿名提交")
    click(teacher, "刷新反馈")
    assert any("希望练习一个反例" in line.value for line in teacher.text)
    click(teacher, "标为已阅")
    teacher.text_input[-1].input("下次课一起看反馈框图。")
    click(teacher, "发布给本轮学生")
    click(teacher, "结束收集")
    click(student, "刷新教学安排")
    assert any("下次课一起看反馈框图" in item.value for item in student.text)
    assert not student.radio
