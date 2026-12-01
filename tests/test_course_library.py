"""Material browsing must open the printed source page or the original recording cue."""

import json

import fitz
import pytest
from streamlit.testing.v1 import AppTest

from backend.services import course_sources, course_video


@pytest.fixture
def materials(tmp_path, monkeypatch):
    layout = tmp_path / "pages.json"
    pdf = tmp_path / "book.pdf"
    with fitz.open() as doc:
        for _ in range(5):
            doc.new_page()
        doc.save(pdf)
    rows = [
        {"text": "2控制系统数学模型12", "type": "text", "text_level": 1, "page_idx": 0},
        {"text": "2控制系统数学模型", "type": "text", "text_level": 1, "page_idx": 2},
        {"text": "2.1传递函数", "type": "text", "text_level": 1, "page_idx": 3,
         "bbox": [10, 20, 700, 130]},
        {"image_caption": ["图 2.1　结构图"], "type": "image", "page_idx": 3},
        {"text": "1", "type": "page_number", "page_idx": 3},
    ]
    layout.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(course_sources, "CONTENT_LIST", layout)
    monkeypatch.setattr(course_sources, "ORIGINAL_PDF", pdf)
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path / "clips"))
    filename = "第三讲_mp4_script.md"
    course_video.save_transcript(filename, ("`[视频时间 00:03-00:08]` 傳遞函數\n"
                                           "`[视频时间 00:08-00:10]` 應用舉例").encode())
    return filename


def test_outline_finds_section_in_body_and_search_includes_figure_captions(materials):
    chapter, = course_sources.course_outline()
    section, = chapter["sections"]
    assert chapter["page"] == 3 and section["page"] == 4
    assert course_sources.course_pdf_length() == 5
    assert course_sources.search_course_pages("传递函数")[0]["bbox"] == section["bbox"]
    figure, = course_sources.search_course_pages("结构图")
    assert figure["page"] == 4 and figure["bbox"] is None


def test_transcript_without_media_preserves_exact_time_and_identity(materials):
    recording, = course_video.course_recordings()
    source = recording.source(recording.cues[0])
    assert source["excerpt"] == "传递函数" and source["time_range"] == "00:03–00:08"
    assert source["transcript"] == materials and len(source["digest"]) == 64
    assert course_video.resolve_video_file(source) is None
    before, after = course_video.adjacent_video_sources(source)
    assert before is None and after["excerpt"] == "应用举例"
    assert course_video.adjacent_video_sources(after)[0]["time_range"] == "00:03–00:08"
    assert course_video.adjacent_video_sources({**source, "digest": "old"}) == (None, None)


def test_search_open_and_browse_without_llm(materials):
    def app():
        import streamlit as st
        from frontend.course_library import render_course_library
        render_course_library(lambda source: st.session_state.update(opened=source))

    browser = AppTest.from_function(app).run()
    assert not browser.exception
    browser.button(key="library_section_0").click().run()
    assert browser.session_state["opened"]["page"] == 4
    browser.text_input(key="library_query").set_value("传递函数").run()
    assert "书中第 1 页" in browser.button(key="library_match_0").label
    browser.radio(key="library_scope").set_value("课堂转写").run()
    browser.button(key="library_match_0").click().run()
    assert browser.session_state["opened"]["transcript"] == materials
    assert browser.session_state["opened"]["start_ms"] == 3000
    browser.text_input(key="library_query").set_value("").run()
    browser.button(key="library_cue_1").click().run()
    assert browser.session_state["opened"]["end_ms"] == 10000
