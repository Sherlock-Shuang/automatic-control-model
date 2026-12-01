"""Offline UI regressions: synthetic reports only, no backend or model calls."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
import pytest
import requests
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "frontend" / "app.py"


@pytest.fixture
def network(monkeypatch):
    monkeypatch.setenv("HOMEWORK_API_BASE_URL", "http://localhost:8000")
    monkeypatch.delenv("HOMEWORK_API_TOKEN", raising=False)
    request = Mock(side_effect=AssertionError("Unexpected HTTP request"))
    monkeypatch.setattr(requests, "request", request)
    return request


@pytest.fixture
def report():
    return {
        "report_id": "synthetic-report", "task_id": "synthetic-task", "student_id": "synthetic",
        "status": "needs_review", "total_score": None, "max_score": 10.0,
        "question_text": "Synthetic question", "standard_answer": "Synthetic answer",
        "filename": "synthetic.png", "source_available": True,
        "rubric": [{"step_id": 1, "description": "Criterion", "points": 10.0}],
        "details": [{
            "step_id": 1, "points_awarded": 5.0, "student_step_ids": [1],
            "student_step_description": "<script>alert(1)</script> $s^2$", "feedback": "Check extraction",
            "rag_knowledge": "$T(s)$", "rag_sources": [{
                "source_id": "synthetic-source", "title": "Synthetic source", "page": "12",
                "excerpt": "Synthetic excerpt", "image_path": "output/synthetic.png",
            }],
        }],
        "extracted_steps": [{"step_id": 1, "content": "Synthetic $s^2$", "page_number": 2}],
        "review_reasons": ["Synthetic uncertainty"], "warnings": [], "overall_feedback": "Check",
        "review_history": [],
    }


def run_app(app=None):
    app = app or AppTest.from_file(str(APP_PATH), default_timeout=45)
    app.run()
    assert not app.exception, [error.message for error in app.exception]
    return app


def respond(request, data):
    request.side_effect = None
    request.return_value = Mock(ok=True, json=Mock(return_value=data))


def button_with_label(app, label):
    return next(button for button in app.button if button.label == label)


def manual_editor(app):
    button_with_label(app, "手动录入").click()
    return run_app(app)


def ready_assignment(app):
    app.session_state["task_list"] = [{"task_id": "synthetic-task", "title": "Synthetic", "ready_for_grading": True}]
    run_app(app)
    app.selectbox(key="active_task_id").select("synthetic-task")
    return run_app(app)


def test_initial_page_is_offline_and_requires_no_text(network):
    app = run_app()
    assert not app.tabs
    assert any(box.label == "准备本次作业" and box.proto.expanded for box in app.expander)
    upload_labels = [item.proto.label for item in app.get("file_uploader")]
    assert "上传本次作业原题" in upload_labels and "上传标准答案" in upload_labels
    assert "批量上传学生答卷" not in upload_labels
    assert not app.text_area and not app.text_input
    assert app.button(key="prepare_assignment").disabled
    network.assert_not_called()


def test_backend_address_uses_environment_without_duplicate_slashes(network, monkeypatch):
    monkeypatch.setenv("HOMEWORK_API_BASE_URL", " http://127.0.0.1:9000/// ")
    app = run_app()
    respond(network, {"tasks": []})
    app.button(key="refresh_tasks").click()
    run_app(app)
    assert network.call_args.args == ("GET", "http://127.0.0.1:9000/api/tasks")


def test_root_dotenv_loaded_without_overriding_environment(network, monkeypatch):
    load = Mock()
    monkeypatch.setattr("dotenv.load_dotenv", load)
    run_app()
    load.assert_called_once_with(APP_PATH.parents[1] / ".env")


def test_review_needed_never_displays_zero_or_counts_as_graded(network, report):
    app = ready_assignment(run_app())
    app.session_state["single_report"] = report
    app.session_state["batch_result"] = {
        "summary": {"total_students": 1, "failed_students": 0, "errors": []}, "results": [report],
    }
    run_app(app)
    assert any("未出分" in warning.value for warning in app.warning)
    assert not app.success
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["平均分"] == metrics["最高分"] == metrics["最低分"] == "未出分"
    assert metrics["待复核份数"] == "1"
    assert metrics["已出建议分 / 已复核"] == "0"
    untrusted = [item for item in app.markdown if "alert(1)" in item.value]
    assert untrusted and all(not item.proto.allow_html for item in untrusted)
    assert any("第 2 页" in item.value for item in app.caption)
    assert any("Synthetic source" in item.value for item in app.caption)
    run_app(app)
    assert app.session_state["single_report"]["report_id"] == report["report_id"]
    network.assert_not_called()


def test_teacher_review_updates_single_report_and_batch_statistics(network, report):
    app = ready_assignment(run_app())
    app.session_state["single_report"] = report
    app.session_state["batch_result"] = {
        "summary": {"total_students": 1, "failed_students": 0, "errors": []}, "results": [report],
    }
    run_app(app)
    app.text_input(key="single_synthetic-report_reviewer").input("Synthetic teacher")
    app.text_area(key="single_synthetic-report_review_reason").input("Checked the synthetic original")
    app.number_input(key="single_synthetic-report_points_1").set_value(8.0)
    updated = deepcopy(report)
    updated.update(status="reviewed", total_score=8.0)
    updated["ai_total_score"] = 5.0
    updated["ai_details"] = deepcopy(report["details"])
    updated["details"][0]["points_awarded"] = 8.0
    updated["details"][0]["rag_knowledge"] = None
    updated["details"][0]["rag_sources"] = []
    updated["review_history"] = [{
        "reviewer": "Synthetic teacher", "reason": "Checked the synthetic original",
        "reviewed_at": "2026-10-01T00:00:00+00:00",
        "scores": [{"step_id": 1, "points_awarded": 8.0, "feedback": "Confirmed"}],
    }]
    respond(network, updated)
    button_with_label(app.tabs[2], "确认复核并保存成绩").click()
    run_app(app)
    assert network.call_args.args == ("POST", "http://localhost:8000/api/reports/synthetic-report/review")
    assert network.call_args.kwargs["json"]["scores"][0]["points_awarded"] == 8.0
    assert network.call_args.kwargs["timeout"] == (5, 30)
    assert any("教师已复核" in item.value for item in app.success)
    assert any("08:00（北京时间）" in item.value for item in app.caption)
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["平均分"] == "8" and metrics["待复核份数"] == "0"
    app.toggle(key="single_synthetic-report_ai_audit").set_value(True)
    app.toggle(key="batch_0_synthetic-report_ai_audit").set_value(True)
    run_app(app)
    assert any("原始 AI 建议分：5" in item.value for item in app.info)
    assert any("Synthetic source" in item.value for item in app.caption)
    assert all(not item.proto.allow_html for item in app.markdown if "alert(1)" in item.value)


def test_load_legacy_task_and_save_with_independent_question(network):
    app = run_app()
    respond(network, {"tasks": [{"task_id": "legacy", "title": "Legacy", "ready_for_grading": False}]})
    app.button(key="refresh_tasks").click()
    run_app(app)
    app.selectbox(key="active_task_id").select("legacy")
    run_app(app)
    assert any("缺少完整条件" in warning.value for warning in app.warning)
    respond(network, {
        "task_id": "legacy", "title": "Legacy", "standard_answer": "Synthetic answer",
        "rubric": [{"step_id": 1, "description": "Criterion", "points": 10.0}],
    })
    app.button(key="load_task").click()
    run_app(app)
    assert app.text_area(key="editor_question").value == ""
    app.text_area(key="editor_question").input("Complete synthetic question")
    respond(network, {"message": "Saved"})
    button_with_label(app, "确认作业，进入批改").click()
    run_app(app)
    assert network.call_args.kwargs["json"]["question_text"] == "Complete synthetic question"
    assert app.selectbox(key="active_task_id").value == "legacy"
    assert not button_with_label(app, "开始单份批改").disabled
    assert not button_with_label(app, "开始批量批改").disabled
    assert network.call_args.kwargs["timeout"] == (5, 30)


def test_history_and_original_load_only_when_requested(network, report):
    app = run_app()
    app.button(key="browse_reports").click()
    run_app(app)
    respond(network, {"reports": [report]})
    app.button(key="refresh_reports").click()
    run_app(app)
    count = network.call_count
    run_app(app)
    assert network.call_count == count
    respond(network, report)
    app.button(key="load_report").click()
    run_app(app)
    assert "synthetic-report" not in app.session_state["source_files"]
    image_data = BytesIO()
    Image.new("RGB", (16, 16), "white").save(image_data, format="PNG")
    network.return_value = Mock(ok=True, headers={"Content-Type": "image/png"}, content=image_data.getvalue())
    app.button(key="history_synthetic-report_load_source").click()
    run_app(app)
    assert network.call_args.args == ("GET", "http://localhost:8000/api/reports/synthetic-report/source")
    assert app.session_state["source_files"]["synthetic-report"]["data"] == image_data.getvalue()
    count = network.call_count
    run_app(app)
    assert network.call_count == count


def test_queue_filters_pending_and_previews_one_pdf_page(network, report):
    import fitz

    completed = dict(report, report_id="completed", status="reviewed", total_score=7)
    app = run_app()
    app.button(key="browse_reports").click()
    run_app(app)
    respond(network, {"reports": [completed, report]})
    app.button(key="refresh_reports").click()
    run_app(app)
    assert app.selectbox(key="history_choice").value == "synthetic-report"
    app.radio(key="history_status").set_value("待人工处理")
    run_app(app)
    assert len(app.selectbox(key="history_choice").options) == 1
    respond(network, dict(report, filename="sample.pdf"))
    app.button(key="load_report").click()
    run_app(app)
    with fitz.open() as doc:
        doc.new_page()
        doc.new_page()
        pdf = doc.tobytes()
    network.return_value = Mock(ok=True, headers={"Content-Type": "application/pdf"}, content=pdf)
    app.button(key="history_synthetic-report_load_source").click()
    run_app(app)
    pages = app.selectbox(key="history_synthetic-report_source_page")
    assert pages.options == ["1", "2"]
    count = network.call_count
    pages.select(2)
    run_app(app)
    assert app.selectbox(key="history_synthetic-report_source_page").value == 2
    assert network.call_count == count
    app.radio(key="history_status").set_value("已复核")
    run_app(app)
    assert app.selectbox(key="history_choice").value == "completed"
    assert not app.selectbox(key="active_task_id").options
    assert not any("识别原文" == item.value.strip("# ") for item in app.markdown)


def test_rubric_add_remove_preserves_draft_and_saves_visible_rows(network):
    app = manual_editor(run_app())
    app.session_state["editor_rubric"] = json.dumps([
        {"step_id": index, "description": f"Criterion {index}", "points": 1.0}
        for index in (1, 2, 3)
    ])
    run_app(app)
    app.text_input(key="editor_title").input("Synthetic task")
    app.text_area(key="editor_answer").input("Synthetic answer")
    app.text_area(key="editor_question").input("Edited complete question")
    app.text_area(key="rubric_0_0_description").input("Edited first criterion")
    app.number_input(key="rubric_0_0_points").set_value(3.0)
    button_with_label(app, "＋ 新增评分点").click()
    run_app(app)
    assert app.text_area(key="editor_question").value == "Edited complete question"
    assert app.text_area(key="rubric_1_0_description").value == "Edited first criterion"
    assert app.number_input(key="rubric_1_0_points").value == 3.0
    app.text_area(key="rubric_1_3_description").input("New criterion")
    app.number_input(key="rubric_1_3_points").set_value(2.0)
    app.checkbox(key="rubric_1_1_remove").check()
    button_with_label(app, "删除选中评分点").click()
    run_app(app)
    assert app.text_area(key="rubric_2_2_description").value == "New criterion"
    network.assert_not_called()
    respond(network, {"message": "Saved"})
    button_with_label(app, "确认作业，进入批改").click()
    run_app(app)
    payload = network.call_args.kwargs["json"]
    assert payload["question_text"] == "Edited complete question"
    assert [item["step_id"] for item in payload["rubric"]] == [1, 3, 4]
    assert payload["rubric"][0]["points"] == 3.0
    assert payload["rubric"][-1] == {"step_id": 4, "description": "New criterion", "points": 2.0}


def test_blank_new_rubric_row_requires_completion_before_saving(network):
    app = manual_editor(run_app())
    app.text_input(key="editor_title").input("Synthetic task")
    app.text_area(key="editor_question").input("Complete synthetic question")
    app.text_area(key="editor_answer").input("Synthetic answer")
    app.text_area(key="rubric_0_0_description").input("Criterion")
    app.number_input(key="rubric_0_0_points").set_value(1.0)
    button_with_label(app, "＋ 新增评分点").click()
    run_app(app)
    button_with_label(app, "确认作业，进入批改").click()
    run_app(app)
    assert any("每个评分点" in item.value for item in app.error)
    network.assert_not_called()


def test_new_assignment_retries_with_same_id_and_is_selected_after_save(network):
    app = manual_editor(run_app())
    app.text_input(key="editor_title").input("New assignment")
    app.text_area(key="editor_question").input("Question")
    app.text_area(key="editor_answer").input("Answer")
    app.text_area(key="rubric_0_0_description").input("Criterion")
    app.number_input(key="rubric_0_0_points").set_value(1.0)
    request = network
    request.side_effect = requests.Timeout("timeout")
    button_with_label(app, "确认作业，进入批改").click()
    run_app(app)
    first_id = request.call_args.kwargs["json"]["task_id"]
    respond(request, {"message": "Saved"})
    button_with_label(app, "确认作业，进入批改").click()
    run_app(app)
    assert request.call_args.kwargs["json"]["task_id"] == first_id
    assert app.selectbox(key="active_task_id").value == first_id
    assert app.selectbox(key="active_task_id").options == ["New assignment"]


def test_auto_prepare_review_edit_and_attach_materials(network, monkeypatch):
    import frontend.assignment_setup as setup
    monkeypatch.setenv("HOMEWORK_DOWNLOAD_BASE_URL", "https://classroom.example.edu/teacher/download")
    materials = {"question": ("测试题.pdf", b"first", "application/pdf"),
                 "answer": ("标答.pdf", b"second", "application/pdf")}
    monkeypatch.setattr(setup, "assignment_uploads", lambda version: dict(materials))
    app = run_app()
    request = network
    def model(method, url, **kwargs):
        if url.endswith("rubric-draft"):
            return Mock(ok=True, json=lambda: {"rubric": [{"step_id": 1, "description": "建模", "points": 5}],
                                               "note": "沿用原题分值"})
        return Mock(ok=True, json=lambda: {"draft": "题干" if "/assignment/" in url else "原答案"})
    request.side_effect = model
    app.button(key="prepare_assignment").click()
    run_app(app)
    assert not app.text_area and not app.text_input
    assert any("5 分" in x.value for x in app.caption)
    assert all(call.args[1].endswith(("/transcribe", "/rubric-draft")) for call in request.call_args_list)
    button_with_label(app, "查看并修改").click()
    run_app(app)
    assert app.text_input(key="editor_title").value == "测试题"
    assert app.text_area(key="editor_question").value == "题干"
    app.text_area(key="editor_answer").input("手工修订")
    button_with_label(app, "收起编辑").click()
    run_app(app)
    assert not app.text_area and app.session_state["editor_answer"] == "手工修订"
    run_app(app)
    assert app.session_state["editor_answer"] == "手工修订"
    respond(request, {"originals": {key: item[0] for key, item in materials.items()}})
    button_with_label(app, "确认作业，进入批改").click()
    run_app(app)
    assert request.call_args.args[1].endswith("/upload_task_with_files")
    assert request.call_args.kwargs["files"] == materials
    assert json.loads(request.call_args.kwargs["data"]["task_json"])["standard_answer"] == "手工修订"
    assert any(link.proto.label == "查看标答原件 · 标答.pdf" for link in app.get("link_button"))
    assert all(link.proto.url.startswith("https://classroom.example.edu/teacher/download/tasks/")
               for link in app.get("link_button") if "原件" in link.proto.label or "CSV" in link.proto.label)


def test_prepare_reuses_successful_ocr_and_never_saves_stale_files(network, monkeypatch):
    import frontend.assignment_setup as setup
    question = ("作业.pdf", b"first", "application/pdf")
    materials = {"question": question, "answer": ("标答.pdf", b"original", "application/pdf")}
    monkeypatch.setattr(setup, "assignment_uploads", lambda version: dict(materials))
    request = network
    def transcription(text):
        return Mock(ok=True, json=lambda: {"draft": text})
    proposal = Mock(ok=True, json=lambda: {"rubric": [{"step_id": 1, "description": "结果", "points": 10}], "note": ""})
    request.side_effect = [transcription("原题"), requests.Timeout(), transcription("标答"), proposal,
                        transcription("替换后的标答"), proposal]
    app = run_app()
    app.button(key="prepare_assignment").click()
    run_app(app)
    assert app.error and request.call_count == 2
    app.button(key="prepare_assignment").click()
    run_app(app)
    assert request.call_count == 4
    assert button_with_label(app, "确认作业，进入批改")
    materials["answer"] = ("标答.pdf", b"corrected", "application/pdf")
    run_app(app)
    assert not any(b.label == "确认作业，进入批改" for b in app.button)
    app.button(key="prepare_assignment").click()
    run_app(app)
    assert request.call_count == 6
    assert request.call_args.kwargs["json"] == {"question_text": "原题", "standard_answer": "替换后的标答"}
    assert all(call.args[1].endswith(("/transcribe", "/rubric-draft")) for call in request.call_args_list)
    respond(request, {})
    button_with_label(app, "确认作业，进入批改").click()
    run_app(app)
    assert json.loads(request.call_args.kwargs["data"]["task_json"])["standard_answer"] == "替换后的标答"


def test_authenticated_grade_download_uses_server_transport(network, monkeypatch):
    monkeypatch.setenv("HOMEWORK_API_TOKEN", "test-service-token")
    monkeypatch.setenv("HOMEWORK_API_BASE_URL", "https://grading.example.edu")
    monkeypatch.setenv("HOMEWORK_DOWNLOAD_BASE_URL", "https://other.example.edu/files")
    app = ready_assignment(run_app())
    path = "/tasks/synthetic-task/grades.csv"
    resp = requests.Response()
    resp.status_code = 200
    resp._content = b"score\r\n10\r\n"
    resp._content_consumed = True
    resp.headers["Content-Type"] = "text/csv"
    network.side_effect = None
    network.return_value = resp
    app.button(key="prepare_file_" + path).click()
    run_app(app)
    assert network.call_args.args == ("GET", "https://grading.example.edu/api" + path)
    assert network.call_args.kwargs["headers"] == {"Authorization": "Bearer test-service-token"}
    assert network.call_args.kwargs["allow_redirects"] is False
    assert any(item.proto.label == "下载文件" for item in app.get("download_button"))
    assert not any("other.example.edu" in item.proto.url for item in app.get("link_button"))


def test_grade_transport_never_redirects_uploads_or_uses_a_client_supplied_origin(network, monkeypatch):
    from frontend.homework_client import homework_request

    monkeypatch.setenv("HOMEWORK_API_TOKEN", "test-service-token")
    for path in ("https://other.example.edu/operation", "//other.example.edu/operation"):
        with pytest.raises(ValueError):
            homework_request("POST", path)
    monkeypatch.setenv("HOMEWORK_API_BASE_URL", "http://other.example.edu")
    with pytest.raises(ValueError, match="HTTPS"):
        homework_request("POST", "/grade_homework")
    network.assert_not_called()
    monkeypatch.setenv("HOMEWORK_API_BASE_URL", "http://grading.railway.internal:8000")
    network.side_effect = None
    network.return_value = Mock(status_code=307, headers={"Location": "https://other.example.edu"})
    with pytest.raises(ValueError, match="重定向"):
        homework_request("POST", "/grade_homework", files={"image": ("x.png", b"fixture")}, stream=True)
    assert network.call_count == 1
    assert network.call_args.kwargs["allow_redirects"] is False
