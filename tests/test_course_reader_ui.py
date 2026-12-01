"""Browse a real three-page PDF through a saved conversation's citation."""

from unittest.mock import patch

import fitz
from streamlit.testing.v1 import AppTest

from backend.services import course_chat, course_sources
from test_chat_ui import APP_PATH, offline_models, run_app


def test_open_materials_keep_page_while_switching_to_a_clip(offline_models, monkeypatch):
    monkeypatch.setattr(course_sources, "course_pdf_length", lambda: 20)
    store = course_chat.CourseChatStore()
    token = store.create_chat()
    book = {"id": "S1", "page": 8, "excerpt": "采样"}
    clip = {"id": "V1", "kind": "video", "title": "采样原理", "excerpt": "课堂例题",
            "start_ms": 6000, "end_ms": 9000, "time_range": "00:06–00:09"}
    store.append_turn(token, "采样", {"content": "采样 [S1] [V1]", "sources": [book, clip]})
    app = AppTest.from_file(str(APP_PATH), default_timeout=15)
    app.query_params.update({"chat": [token], "turn": ["1"], "source": ["S1"]})
    with patch.object(course_sources, "read_course_page", return_value=(None, 20)):
        run_app(app)
        app.button(key="reader_next").click()
        run_app(app)
        app.button(key="source_1_V1").click()
        run_app(app)
        app.selectbox(key="reader_material_tab").set_value("book")
        run_app(app)
        assert app.session_state["course_reader_page"] == 9
        app.button(key="nav_library").click()
        run_app(app)
        app.button(key="nav_chat").click()
        run_app(app)
        assert app.selectbox(key="reader_material_tab").value == "book"
        assert app.session_state["course_reader_page"] == 9


def test_browse_adjacent_pages_and_restore_origin(offline_models, tmp_path, monkeypatch):
    path = tmp_path / "教材.pdf"
    with fitz.open() as pdf:
        for i in range(3):
            pdf.new_page().insert_text((60, 60), f"Page {i + 1}")
        pdf.save(path)
    monkeypatch.setattr(course_sources, "ORIGINAL_PDF", path)
    source = {"id": "S1", "page": 2, "bbox": [20, 30, 160, 220], "excerpt": "引用的段落"}
    other = {"id": "S2", "page": 1, "excerpt": "另一个出处"}
    store = course_chat.CourseChatStore()
    token = store.create_chat()
    store.append_turn(token, "闭环控制是什么？", {"content": "参见教材 [S1]", "sources": [source, other]})
    app = AppTest.from_file(str(APP_PATH), default_timeout=15)
    app.query_params.update({"chat": [token], "turn": ["1"], "source": ["S1"]})

    def turn(key):
        app.button(key=key).click()
        run_app(app)

    with patch.object(course_sources, "read_course_page", wraps=course_sources.read_course_page) as read:
        run_app(app)
        read.assert_called_with(2, source["bbox"])
        assert app.button(key="reader_back").disabled
        turn("reader_next")
        read.assert_called_with(3, None)
        assert app.button(key="reader_next").disabled
        assert not any(m.value == source["excerpt"] for m in app.markdown)
        turn("reader_back")
        read.assert_called_with(2, source["bbox"])
        turn("reader_prev")
        read.assert_called_with(1, None)
        assert app.button(key="reader_prev").disabled
        turn("source_1_S2")
        assert app.session_state["course_reader_page"] == 1
        assert app.button(key="reader_back").disabled
        turn("close_reader")
        assert "course_reader_page" not in app.session_state
        turn("source_1_S1")
        read.assert_called_with(2, source["bbox"])
        app.sidebar.button[0].click()
        run_app(app)
        assert "course_reader" not in app.session_state
        assert "course_reader_page" not in app.session_state
