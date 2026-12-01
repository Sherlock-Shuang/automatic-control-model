"""Verify first-token rendering, grounded retrieval and interrupted replies offline."""
import json
import re
from types import SimpleNamespace

import pytest
from streamlit.delta_generator import DeltaGenerator

from backend.services import course_sources
from backend.services.course_video import save_transcript
from test_chat_ui import offline_models, run_app


def install_book():
    rows = [
        {"type": "text", "page_idx": 2, "text": "采样周期是相邻两个采样时刻之间的时间间隔，可以用定时器设置。"},
        {"type": "text", "page_idx": 3, "text": "采样频率是采样周期的倒数，表示每秒钟进行采样的次数。"},
    ]
    course_sources.CONTENT_LIST.write_text(json.dumps(rows), encoding="utf-8")


def test_first_visible_text_precedes_second_chunk_and_skips_redundant_index(offline_models, monkeypatch):
    install_book()
    save_transcript("课堂.vtt", "WEBVTT\n\n00:10.000 --> 00:20.000\n用计时器解释采样周期。".encode())
    paints = []
    markdown = DeltaGenerator.markdown

    def observe(self, body, *args, **kwargs):
        paints.append(body)
        return markdown(self, body, *args, **kwargs)

    def stream(payload):
        assert "[S1]" in payload["context"] and "[V1]" in payload["context"]
        yield SimpleNamespace(content=[{"type": "reasoning", "text": "内部草稿"}])
        yield SimpleNamespace(content=[{"type": "text", "text": "第一段"}])
        assert "第一段" in paints  # before the provider produces its next token
        yield SimpleNamespace(content="继续回答 [S1]。")
        yield SimpleNamespace(content="")

    monkeypatch.setattr(DeltaGenerator, "markdown", observe)
    offline_models.stream.side_effect = stream
    app = run_app()
    app.chat_input[0].set_value("什么是采样周期？")
    run_app(app)
    assert len(app.session_state["messages"]) == 2
    assert app.session_state["messages"][-1]["content"] == "第一段继续回答 [S1]。"
    assert not any("内部草稿" in value for value in paints)
    offline_models.get_vectorstore.assert_not_called()


def test_interrupted_stream_shows_incomplete_answer_and_retry(offline_models):
    install_book()
    def stream(_payload):
        yield SimpleNamespace(content="已经传回的一段")
        raise ConnectionError("synthetic network error")

    offline_models.stream.side_effect = stream
    app = run_app()
    app.chat_input[0].set_value("什么是采样周期？")
    run_app(app)
    answer = app.session_state["messages"][-1]
    assert answer["content"] == "已经传回的一段"
    assert answer["error"] and not answer.get("extractive")
    assert app.button(key="retry_course_1").label == "重新尝试这个问题"


@pytest.mark.parametrize("local", [False, True])
def test_explicit_followup_uses_current_reader_page(offline_models, monkeypatch, local):
    install_book()
    if local:
        monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    app = run_app()
    app.session_state["course_reader"] = {"id": "S1", "page": 3, "excerpt": "旧页摘录", "title": "测试教材"}
    app.session_state["course_reader_page"] = 4
    app.session_state["course_pending_question"] = "这页主要讲什么？"
    run_app(app)
    answer = app.session_state["messages"][-1]
    assert answer["sources"][0]["page"] == 4 and "采样频率" in answer["sources"][0]["excerpt"]
    assert answer["sources"][0]["bbox"] is None
    if local:
        assert "采样频率" in answer["content"]
    else:
        payload = offline_models.stream.call_args.args[0]
        assert "[S1] 学生当前打开的教材 PDF 第 4 页" in payload["context"]
    offline_models.get_vectorstore.assert_not_called()


@pytest.mark.parametrize("mode", ["model", "local", "fallback"])
def test_answer_uses_one_cross_source_order_for_prompt_export_and_excerpts(offline_models, monkeypatch, mode):
    from backend.services import course_video, material_retrieval
    from backend.services.course_chat import CourseChatStore

    books = [{"id": f"S{i}", "page": i, "excerpt": text} for i, text in enumerate(
        ["均匀采样。", "线性系统。", "拉氏变换。"], 1)]
    video = {"kind": "video", "id": "V1", "title": "例题", "excerpt": "增益交叉频率处如何读出相位裕度。",
             "time_range": "00:10–00:20", "start_ms": 10000, "end_ms": 20000}
    slide = {"kind": "material", "title": "讲义", "unit": 2, "material_id": "bode",
             "excerpt": "表中填写相位裕度。", "location": "讲义第 2 段"}
    monkeypatch.setattr(course_sources, "search_book_passages", lambda _: books)
    monkeypatch.setattr(course_video, "retrieve_video_sources", lambda _: [video])
    monkeypatch.setattr(material_retrieval, "search_materials", lambda *args, **kwargs: [slide])
    if mode == "local":
        monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    if mode == "fallback":
        offline_models.stream.side_effect = RuntimeError("synthetic provider failure")
    app = run_app()
    app.chat_input[0].set_value("增益交叉频率的相位裕度")
    run_app(app)
    answer = app.session_state["messages"][-1]
    ids = [s["id"] for s in answer["sources"]]
    assert ids == ["V1", "P1", "S1", "S2", "S3"]
    saved = CourseChatStore().load_chat(app.session_state["course_loaded"])[-1]
    assert [s["id"] for s in saved["sources"]] == ids
    assert answer["measurement"]["mode"] == mode
    if mode == "local":
        offline_models.stream.assert_not_called()
    else:
        assert re.findall(r"^\[(.*?)\]", offline_models.stream.call_args.args[0]["context"], re.M) == ids
    if mode != "model":
        assert re.findall(r"\[([SVP]\d+)\]", answer["content"]) == ids[:3]
    offline_models.get_vectorstore.assert_not_called()


def test_attached_slide_precedes_keyword_matches_in_textbook_and_prompt(offline_models, monkeypatch):
    slide = {"kind": "material", "material_id": "rules", "unit": 2, "id": "P7", "title": "答题要求",
             "location": "讲义第 2 段", "excerpt": "请写出中间步骤。"}
    book = {"id": "S1", "page": 10, "excerpt": "单位阶跃响应的计算方法。"}
    monkeypatch.setattr(course_sources, "search_book_passages", lambda _: [book])
    app = run_app()
    app.session_state["course_pending_question"] = "如何计算单位阶跃响应？"
    app.session_state["course_pending_source"] = slide
    run_app(app)
    answer = app.session_state["messages"][-1]
    assert [(s["id"], s["excerpt"]) for s in answer["sources"]] == [("P1", slide["excerpt"]), ("S1", book["excerpt"])]
    assert offline_models.stream.call_args.args[0]["context"].startswith("[P1] 学生提问时引用的课件")
    offline_models.get_vectorstore.assert_not_called()
