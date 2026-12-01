import json

from backend.services import course_sources
from backend.services.reading_context import reading_source


def test_followup_uses_the_page_on_screen_and_preserves_formula_spacing(tmp_path, monkeypatch):
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps([
        {"page_idx": 1, "type": "text", "text": "图中 G(s) 为对象。"},
        {"page_idx": 1, "type": "image", "image_caption": ["图 1 温度反馈"]},
        {"page_idx": 1, "type": "header", "text": "章节页眉"},
    ]), encoding="utf-8")
    monkeypatch.setattr(course_sources, "CONTENT_LIST", layout)
    origin = {"id": "S3", "page": 1, "bbox": [0, 0, 100, 100], "excerpt": "原引用段落"}
    selected = reading_source("这页主要讲什么？", origin, 2)
    assert selected["id"] == "S1" and selected["page"] == 2 and selected["bbox"] is None
    assert selected["excerpt"] == "图中 G(s) 为对象。\n图 1 温度反馈"
    assert reading_source("这一段什么意思？", origin, 1)["excerpt"] == "原引用段落"
    missing = reading_source("这页呢？", origin, 5)
    assert (missing["page"], missing["excerpt"]) == (5, "")
    assert reading_source("怎么判断稳定性？", origin, 2) is None


def test_followup_about_subtitles_preserves_original_clip_and_avoids_a_page_reference():
    clip = {"id": "V3", "kind": "video", "excerpt": "閉環控制", "start_ms": 8000, "end_ms": 10000}
    assert reading_source("这段课讲了什么？", clip, None) == {**clip, "id": "V1", "excerpt": "闭环控制"}
    assert reading_source("这页讲什么？", clip, None) is None
    assert reading_source("这段课讲了什么？", None, None) is None
