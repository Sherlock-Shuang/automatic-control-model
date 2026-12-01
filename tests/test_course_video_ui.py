"""Student app regression for reopening a timestamp even with a missing textbook index."""

import json
import re
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from streamlit.testing.v1 import AppTest
import pytest

from backend.services.course_video import save_transcript
from test_chat_ui import APP_PATH, offline_models, run_app


@pytest.mark.parametrize("local", [True, False], ids=["local", "model-unavailable"])
def test_fresh_question_links_the_book_and_simplified_subtitle(offline_models, monkeypatch, local):
    from backend.services import course_sources
    if local:
        monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    offline_models.stream.side_effect = RuntimeError("model unavailable")
    rows = [{"type": "text", "page_idx": 4, "bbox": [50, 51, 85, 100],
             "text": "采样周期是相邻两次采样之间的时间间隔，它决定了离散信号的时间尺度。"}]
    course_sources.CONTENT_LIST.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    save_transcript("課程.vtt", "WEBVTT\n\n00:10.000 --> 00:18.000\n採樣週期是一個時間間隔，這裏用定時器取樣。".encode())
    app = run_app()
    app.chat_input[0].set_value("什么是采样周期？")
    run_app(app)
    answer = app.session_state["messages"][-1]
    assert answer["extractive"] and "相邻两次采样" in answer["content"]
    assert "[S1]" in answer["content"] and "[V1]" in answer["content"]
    assert app.button(key="source_1_S1").label == "教材 · PDF 第 5 页"
    assert app.button(key="source_1_V1").label == "课堂 · 00:10–00:18"
    app.button(key="source_1_S1").click()
    run_app(app)
    assert app.session_state["course_reader"]["bbox"] == [50, 51, 85, 100]
    app.button(key="source_1_V1").click()
    run_app(app)
    assert any("采样周期是一个时间间隔" in m.value for m in app.markdown)
    assert any("课程 · 00:10–00:18" in c.value for c in app.caption)
    assert not any("時間" in m.value for m in app.markdown)
    if local:
        offline_models.stream.assert_not_called()
    else:
        offline_models.stream.assert_called_once()


def test_saved_traditional_subtitle_displays_in_simplified(offline_models):
    from backend.services.course_chat import CourseChatStore
    store = CourseChatStore()
    token = store.create_chat()
    store.append_turn(token, "分类", {"content": "我們討論系統的分類 [V1]", "sources": [{
        "kind": "video", "id": "V1", "excerpt": "我們討論系統的分類", "title": "課堂",
        "start_ms": 0, "end_ms": 25000, "time_range": "00:00–00:25",
    }]})
    app = AppTest.from_file(str(APP_PATH))
    app.query_params.update({"chat": [token], "turn": ["1"], "source": ["V1"]})
    run_app(app)
    assert any("课堂 · 00:00–00:25" in item.value for item in app.caption)
    assert any("我们讨论系统的分类" in item.value for item in app.markdown)
    assert not any("討論" in item.value for item in app.markdown)


def test_unrelated_stability_subtitle_cannot_replace_archived_review_times(offline_models):
    save_transcript("劳斯表_mp4_script.md", "`[视频时间 00:03-00:08]` 劳斯稳定判据可以判断稳定性。".encode())
    app = run_app()
    app.chat_input[0].set_value("奈奎斯特稳定判据的时间戳在哪里？")
    run_app(app)
    answer = app.session_state["messages"][-1]
    assert answer["show_review_times"] and not answer["sources"]
    offline_models.get_llm.assert_not_called()


def test_classroom_without_private_review_index_does_not_show_a_missing_reference(offline_models, monkeypatch, tmp_path):
    monkeypatch.setenv("COURSE_REVIEW_INDEX", str(tmp_path / "no-review.json"))
    app = run_app()
    app.chat_input[0].set_value("奈奎斯特稳定判据的时间戳在哪里？")
    run_app(app)
    answer = app.session_state["messages"][-1]
    assert not answer.get("show_review_times") and not answer["sources"]
    assert not any("复习录像" in item.label for item in app.expander)
    offline_models.get_llm.assert_not_called()


def test_subtitle_only_answer_and_deep_link(offline_models):
    save_transcript("临时演示_劳斯判据.vtt",
                    "WEBVTT\n\n00:08:14.250 --> 00:08:21.125\n劳斯表第一列的符号变化提供信息。".encode())
    offline_models.stream.side_effect = lambda _: iter([SimpleNamespace(content="老师在这里讲了劳斯表 [V1]。")])
    app = run_app()
    app.chat_input[0].set_value("课程视频里什么时候讲劳斯表？")
    run_app(app)
    assert not app.error
    offline_models.get_vectorstore.assert_called_once()
    offline_models.stream.assert_called_once()
    context = offline_models.stream.call_args.args[0]["context"]
    assert "视频《临时演示_劳斯判据》 08:14.25–08:21.125" in context
    assert "[V1]" in context and "第一列的符号变化" in context
    content = next(item.value for item in app.markdown if "[〔V1〕](" in item.value)
    href = re.search(r"\[〔V1〕\]\(([^)]+)\)", content).group(1)

    app.button(key="source_1_V1").click()
    run_app(app)
    assert app.session_state["course_reader"]["start_ms"] == 494250
    assert any("临时演示_劳斯判据 · 08:14.25–08:21.125" in item.value for item in app.caption)

    reopened = AppTest.from_file(str(APP_PATH), default_timeout=15)
    reopened.query_params.update(parse_qs(urlsplit(href).query))
    run_app(reopened)
    assert reopened.session_state["course_reader"]["end_ms"] == 501125
    assert any("尚未关联这段视频" in item.value for item in reopened.caption)
    assert len(reopened.session_state["messages"]) == 2
    offline_models.stream.assert_called_once()
