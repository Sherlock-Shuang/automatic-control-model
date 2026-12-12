import json
from types import SimpleNamespace

import fitz

from backend.services import course_sources


def test_conversational_question_recovers_original_list_without_citing_outline(tmp_path, monkeypatch):
    source = "测量信号经过滤波后进入控制器，测量噪声在高频段得到衰减。"
    listing = tmp_path / "lessons.json"
    rows = [
        {"type": "text", "text_level": 1, "page_idx": 0, "text": "知识要点"},
        {"type": "text", "page_idx": 0, "text": "高频噪声，测量噪声，信号滤波，控制器中的反馈信号。"},
        {"type": "list", "page_idx": 1, "list_items": [source, "重复测量时应保持采样周期一致。"],
         "bbox": [12, 25, 940, 123]},
    ]
    listing.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(course_sources, "CONTENT_LIST", listing)
    result = course_sources.search_book_passages("测量噪声在高频段为何衰减？")
    assert [r["page"] for r in result] == [2]
    assert source in result[0]["excerpt"] and result[0]["bbox"] == rows[2]["bbox"]
    assert not course_sources.search_book_passages("披萨烘烤需要多少时间才能上桌？")


def test_page_excerpt_uses_a_unique_match_and_carries_its_block_bounds(tmp_path, monkeypatch):
    repeated = "如果两个系统有相同的特征方程则需要进一步检查。"
    unique = "在连续时间系统中所有闭环极点实部都为负时系统渐近稳定。"
    missing = "这句话仅仅是测试用的相似描述，不能对应任何教材页。"
    rows = [
        {"page_idx": 2, "type": "text", "text": repeated, "bbox": [10, 50, 800, 130]},
        {"page_idx": 4, "type": "equation", "text": repeated, "bbox": [30, 80, 900, 140]},
        {"page_idx": 4, "type": "text", "text": unique, "bbox": [40, 150, 800, 250]},
    ]
    listing = tmp_path / "课程清单.json"
    listing.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(course_sources, "CONTENT_LIST", listing)
    documents = [
        {"content": "忽略图像说明", "metadata": {"source_type": "image"}},
        SimpleNamespace(page_content=repeated, metadata={"Chapter": "第三章"}),
        {"content": f"{missing}\n{unique}", "metadata": {}},
        {"content": missing, "metadata": {}},
    ]
    ambiguous, verified, unknown = course_sources.build_course_sources(documents)
    assert ambiguous["id"] == "S1"
    assert ambiguous["page"] is None and ambiguous["chapter"] == "第三章"
    assert verified == {"id": "S2", "chapter": None, "excerpt": unique, "page": 5, "bbox": rows[2]["bbox"]}
    assert unknown["excerpt"] == missing and unknown["page"] is None


def test_uninstalled_layout_and_pdf_keep_textual_source_usable(tmp_path, monkeypatch):
    monkeypatch.setattr(course_sources, "CONTENT_LIST", tmp_path / "missing.json")
    monkeypatch.setattr(course_sources, "ORIGINAL_PDF", tmp_path / "missing.pdf")
    assert course_sources.build_course_sources([{"content": "课内检索结果"}])[0]["page"] is None
    assert course_sources.render_course_page(1) is None


def test_printed_number_comes_from_footer_on_this_pdf_page(tmp_path, monkeypatch):
    rows = [{"type": "text", "page_idx": i, "text": "段落正文"} for i in range(4)]
    rows += [{"type": "page_number", "page_idx": i, "text": label}
             for i, label in [(1, " 3 "), (2, "4"), (2, "6"), (3, "目录")]]
    listing = tmp_path / "版面.json"
    listing.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(course_sources, "CONTENT_LIST", listing)
    assert [course_sources.printed_page_number(i) for i in range(1, 6)] == [None, 3, None, None, None]


def test_reading_sections_use_exact_headings_not_contents_or_duplicate_titles(tmp_path, monkeypatch):
    rows = [
        {"page_idx": 0, "type": "text", "text": "3.4.1 稳定性的概念"},
        {"page_idx": 4, "type": "text", "text": "3.4.1 稳定性的概念", "text_level": 1},
        {"page_idx": 8, "type": "text", "text": "5.4.1 相对稳定性", "text_level": 1},
        {"page_idx": 9, "type": "text", "text": "5.4.1 相对稳定性", "text_level": 1},
    ]
    listing = tmp_path / "课本.json"
    listing.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(course_sources, "CONTENT_LIST", listing)
    assert course_sources.course_sections() == [
        {"id": "3.4.1", "title": "稳定性的概念", "page": 5, "bbox": None},
    ]


def test_cross_block_excerpt_preserves_the_longest_verifiable_passage(tmp_path, monkeypatch):
    short = "前面这个教材段落也能够提供一条有效记录。"
    instructions = ["先建立辅助多项式，再对它求导。", "用求导得到的系数替代原来的一行。"]
    rows = [
        {"type": "text", "text": short, "page_idx": 1},
        {"type": "list", "list_items": instructions, "page_idx": 2, "bbox": [10, 20, 930, 320]},
    ]
    listing = tmp_path / "清单.json"
    listing.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(course_sources, "CONTENT_LIST", listing)
    text = "\n".join(["<table></table>", short, *instructions, "![教材图](image.png)"])
    source, = course_sources.build_course_sources([{"content": text}])
    assert source["page"] == 3 and source["excerpt"] == "\n".join(instructions)


def test_preview_renders_the_original_without_modifying_it(tmp_path, monkeypatch):
    path = tmp_path / "教材.pdf"
    with fitz.open() as doc:
        doc.new_page(width=128, height=180)
        doc.save(path)
    before = path.read_bytes()
    monkeypatch.setattr(course_sources, "ORIGINAL_PDF", path)
    image = course_sources.render_course_page(1, [100, 200, 700, 400])
    assert image.startswith(b"\x89PNG") and image != course_sources.render_course_page(1)
    assert course_sources.render_course_page(0) is None and course_sources.render_course_page(2) is None
    assert path.read_bytes() == before
