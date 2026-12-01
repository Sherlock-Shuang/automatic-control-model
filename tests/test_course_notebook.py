from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.services import course_notebook as notes
from backend.services.course_chat import CourseChatStore


def test_bookmark_keeps_displayed_page_and_does_not_inherit_previous_highlight(monkeypatch):
    monkeypatch.setattr(notes, "course_page_text", lambda page: f"书页正文 {page}")
    hit = {"id": "S1", "page": 12, "title": "稳定性", "bbox": [1, 2, 3, 4], "excerpt": "被引用的例题"}
    original = notes.source_note(hit, 12)
    following = notes.source_note(hit, 13)
    assert original.sources[0] == hit
    assert following.sources == [{"page": 13, "title": "自动控制原理", "bbox": None, "excerpt": "书页正文 13"}]
    assert original.origin != following.origin
    assert notes.source_note({**hit, "id": "S4"}, 12).origin == original.origin


def test_answer_and_clip_keep_all_references_and_export_locations(tmp_path):
    store = notes.CourseNotebook(tmp_path / "chat.sqlite3")
    token = store.create_chat()
    book = {"id": "S1", "page": 12, "excerpt": "书中定义"}
    clip = {"id": "V1", "kind": "video", "start_ms": 12500, "end_ms": 32700, "digest": "abc",
            "title": "控制系统分类", "excerpt": "课堂里的例题", "time_range": "00:12–00:32", "transcript": "一.srt"}
    answer = {"content": "见定义 [S1] 和课堂例题 [V1]。", "sources": [book, clip]}
    snapshot = notes.answer_note(answer, 1, "怎么分类？")
    assert store.save(token, snapshot)
    assert store.save(token, notes.source_note(clip))
    saved = notes.CourseNotebook(store.database).notes(token)
    assert saved[0]["sources"] == [clip] and saved[1]["turn"] == 1
    assert saved[1]["sources"] == [book, clip]
    export = notes.export_markdown(saved)
    for item in ["见定义 [S1]", "PDF 第 12 页", "00:12–00:32", "控制系统分类", "怎么分类？"]:
        assert item in export
    assert token not in export


def test_private_note_edits_deletes_and_parallel_duplicate_clicks(tmp_path):
    chat = CourseChatStore(tmp_path / "history.sqlite3")
    token, other = chat.create_chat(), chat.create_chat()
    store = notes.CourseNotebook(chat.database)
    source = notes.source_note({"page": 17, "excerpt": "原文"})
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(lambda _: store.save(token, source), range(6))) == 1
    note = store.notes(token)[0]
    assert not store.notes(other)
    assert not store.update(other, note["id"], "越权编辑", "")
    assert not store.remove(other, note["id"])
    with pytest.raises(KeyError):
        store.save("a" * 43, source)
    with pytest.raises(ValueError):
        store.update(token, note["id"], " ", "想法")
    assert store.update(token, note["id"], "根轨迹", "复习一下这个例题")
    assert not store.save(token, source)
    note = store.notes(token)[0]
    assert (note["title"], note["comment"], note["excerpt"]) == ("根轨迹", "复习一下这个例题", "原文")
    assert "复习一下这个例题" in notes.export_markdown([note])
    assert store.remove(token, note["id"]) and not store.notes(token)


def test_failed_answer_cannot_be_saved():
    with pytest.raises(ValueError):
        notes.answer_note({"error": True, "content": "重试"}, 1, "问题")


def test_reader_note_can_be_edited_reopened_and_deleted_in_the_ui(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(tmp_path / "example.sqlite3"))
    app = AppTest.from_string("""
import streamlit as st
from frontend.course_notebook import render_notebook, render_source_save
src = {"page": 18, "excerpt": "反馈的定义"}
def open_source(source):
    st.session_state.opened = source
render_source_save(src, 18)
render_notebook(open_source)
""").run()
    assert not app.exception
    app.button(key="notebook_save_source").click().run()
    assert not app.exception
    token = app.session_state["course_loaded"]
    entry = notes.CourseNotebook().notes(token)[0]
    key = f"notebook_{entry['id']}"
    assert app.query_params["chat"] == [token]
    app.text_input(key=key + "_title").set_value("负反馈")
    app.text_area(key=key + "_comment").set_value("例题怎么用？")
    next(button for button in app.button if button.label == "保存修改").click().run()
    assert not app.exception
    assert notes.CourseNotebook().notes(token)[0]["comment"] == "例题怎么用？"
    app.button(key=key + "_open_0").click().run()
    assert app.session_state["opened"]["page"] == 18
    app.button(key=key + "_remove").click().run()
    assert not app.exception and not notes.CourseNotebook().notes(token)


def test_notebook_filter_only_lists_conversations_already_opened_in_this_session(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(tmp_path / "private.sqlite3"))
    store = notes.CourseNotebook()
    first, recent, stranger = (store.create_chat() for _ in range(3))
    for token, title in [(first, "第一问"), (recent, "复习题"), (stranger, "另一个浏览器的题")]:
        store.save(token, notes.answer_note({"content": title}, 1, title))
    app = AppTest.from_string("""
import streamlit as st
from frontend.course_notebook import render_notebook
render_notebook(lambda source: None)
""")
    app.session_state["course_loaded"] = first
    app.session_state["course_recent"] = {recent: "复习中的对话"}
    app.run()
    assert len(app.expander) == 2
    app.selectbox(key="notebook_filter").set_value(recent).run()
    assert not app.exception
    assert len(app.expander) == 1 and "复习题" in app.expander[0].label
