import json
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

from backend.services import course_sources


def test_text_reader_quotes_correct_duplicate_and_keeps_whole_latex(tmp_path, monkeypatch):
    content = tmp_path / "layout.json"
    monkeypatch.setattr(course_sources, "CONTENT_LIST", content)
    paragraph = "对时间求导。" * 285
    equation = "$$\nG(s) = \\frac{1}{s + 1}\n$$"
    content.write_text(json.dumps([
        {"page_idx": 3, "type": "text", "text": paragraph, "bbox": [10, 10, 500, 60]},
        {"page_idx": 3, "type": "equation", "text": equation, "bbox": [10, 90, 400, 120]},
        {"page_idx": 3, "type": "text", "text": paragraph, "bbox": [10, 150, 500, 300]},
        {"page_idx": 3, "type": "image", "image_caption": ["图 2.1"]},
    ]), encoding="utf8")
    app = AppTest.from_string(
        "import streamlit as st\nfrom frontend.reading_passages import render_text_page\n"
        "def quote(p):\n    st.session_state['quoted'] = p\nrender_text_page(4, quote)\n"
    ).run(timeout=15)
    assert not app.exception
    assert app.button(key="reader_quote_passage").disabled
    assert app.button(key="reader_note_passage").disabled
    assert any(paragraph in m.value and equation in m.value for m in app.markdown)
    assert len(app.selectbox[0].options) == 4
    app.selectbox[0].set_value(1).run()
    app.button(key="reader_quote_passage").click().run()
    assert app.session_state["quoted"] == {"page": 4, "id": "S1", "title": "自动控制原理",
                                            "excerpt": equation, "bbox": [10, 90, 400, 120]}
    app.selectbox[0].set_value(2).run()
    app.button(key="reader_quote_passage").click().run()
    assert app.session_state["quoted"]["excerpt"] == paragraph
    assert app.session_state["quoted"]["bbox"] == [10, 150, 500, 300]
    assert course_sources.course_page_passages(5) == []


def test_legacy_plaintext_preserves_multiline_math_without_guessing_coordinates(monkeypatch):
    equation = "$$\na = b\n + c\n$$"
    bracketed = "\\[\nx + y\n\\]"
    monkeypatch.setattr(course_sources, "_current_pages", lambda: [
        SimpleNamespace(number=2, reading_text=f"前一段\n{equation}\n{bracketed}\n后一段")])
    blocks = course_sources.course_page_passages(2)
    assert [b["excerpt"] for b in blocks] == ["前一段", equation, bracketed, "后一段"]
    assert all(b["bbox"] is None for b in blocks)


def test_question_from_reader_keeps_chosen_passage_as_first_evidence(tmp_path, monkeypatch):
    import fitz
    from backend.services.course_notebook import CourseNotebook
    from test_chat_ui import APP_PATH, run_app

    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(tmp_path / "history.db"))
    monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path / "no-captions"))
    pdf = tmp_path / "textbook.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.save(pdf)
    monkeypatch.setattr(course_sources, "ORIGINAL_PDF", pdf)
    layout = tmp_path / "content.json"
    monkeypatch.setattr(course_sources, "CONTENT_LIST", layout)
    equation = "$$\nY(s)=G(s)U(s)\n$$"
    bounds = [25, 210, 600, 260]
    layout.write_text(json.dumps([
        {"type": "text", "text": "原先提问的段落", "page_idx": 0},
        {"type": "equation", "text": equation, "page_idx": 0, "bbox": bounds},
    ]), encoding="utf8")
    store = CourseNotebook()
    token = store.create_chat()
    store.append_turn(token, "上次的问题", {"content": "见 [S1]。", "sources": [
        {"id": "S1", "page": 1, "title": "自动控制原理", "excerpt": "原先提问的段落"}]})
    app = AppTest.from_file(str(APP_PATH), default_timeout=15)
    app.query_params.update({"chat": [token], "turn": ["1"], "source": ["S1"]})
    run_app(app)
    app.radio(key="reader_view").set_value("文本阅读").run()
    app.selectbox(key="reader_text_passage_1").set_value(1).run()
    assert app.button(key="reader_quote_passage").label == "引用公式"
    app.button(key="reader_note_passage").click().run()
    saved, = store.notes(token)
    assert saved["excerpt"] == equation
    assert saved["sources"][0]["page"] == 1 and saved["sources"][0]["bbox"] == bounds
    app.button(key="reader_quote_passage").click().run()
    assert app.session_state["course_draft_source"]["bbox"] == bounds
    app.chat_input[0].set_value("给个具体例子。")
    run_app(app)
    evidence = store.load_chat(token)[-1]["sources"][0]
    assert evidence["id"] == "S1" and evidence["page"] == 1
    assert evidence["excerpt"] == equation and evidence["bbox"] == bounds
