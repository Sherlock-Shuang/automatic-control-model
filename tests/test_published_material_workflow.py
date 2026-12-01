"""Publish two sample slides in the teacher app, then ask about one in the student app."""
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import fitz
import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from backend.services import course_materials as materials
from test_chat_ui import APP_PATH, offline_models, run_app


def _presentation(*, image=None):
    data = BytesIO()
    ids = ["r2", "r1"] if image else ["r1", "r2"]
    slides = "".join(f'<p:sldId r:id="{rid}"/>' for rid in ids)
    with ZipFile(data, "w") as archive:
        archive.writestr("ppt/presentation.xml", f"""
            <p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
              <p:sldIdLst>{slides}</p:sldIdLst>
            </p:presentation>""")
        archive.writestr("ppt/_rels/presentation.xml.rels", """
            <Relationships><Relationship Id="r1" Target="slides/slide1.xml"/>
              <Relationship Id="r2" Target="slides/slide2.xml"/></Relationships>""")
        for i, text in enumerate(("绪论", "相位裕度实验中，按实测频率读取相应的相位角。"), 1):
            content = f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
            if i == 2 and image:
                content = '<a:blip r:embed="image1"/>'
                archive.writestr("ppt/slides/_rels/slide2.xml.rels", """
                    <Relationships><Relationship Id="image1" Target="../media/image1.png"/></Relationships>""")
                archive.writestr("ppt/media/image1.png", image)
            archive.writestr(f"ppt/slides/slide{i}.xml", f"""
                <p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
                    xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                    xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
                  {content}</p:sld>""")
    data.name = "课堂试验.pptx"
    return data


def test_picture_only_pptx_follows_presentation_order_and_republish_preserves_citations(monkeypatch, tmp_path):
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "files.db"))
    png = BytesIO()
    Image.new("RGB", (4, 3), "blue").save(png, format="PNG")
    data = _presentation(image=png.getvalue()).getvalue()
    identity, plain = materials.publish("第1讲.pptx", data)
    assert plain == ["", "绪论"]  # the first displayed slide is slide2.xml
    assert materials.illustrations(".pptx", data, 1) == [png.getvalue()]
    assert not materials.illustrations(".pptx", data, 2)
    read = Mock(return_value="测速反馈框图")
    enhanced_id, enhanced = materials.publish("第1讲.pptx", data, read)
    read.assert_called_once_with(png.getvalue())
    assert enhanced_id == identity and enhanced == ["测速反馈框图", "绪论"]
    assert materials.publish("复制件.pptx", data) == (identity, enhanced)
    assert materials.publish("复制件.pptx", data, lambda _: "") == (identity, enhanced)
    assert materials.unit_source(identity, 1)["excerpt"] == "测速反馈框图"
    assert materials.unit_source(identity, 2)["location"] == "第 2 张幻灯片"
    assert len(materials.catalog()) == 1
    with pytest.raises(RuntimeError):
        materials.publish("第1讲.pptx", data, Mock(side_effect=RuntimeError("OCR unavailable")))
    assert materials.unit_source(identity, 1)["excerpt"] == "测速反馈框图"


def test_pdf_and_utf8_handout_keep_page_and_paragraph_numbers(monkeypatch, tmp_path):
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "files.db"))
    with fitz.open() as pdf:
        pdf.new_page().insert_text((30, 40), "Course handout")
        pdf.new_page()
        data = pdf.tobytes()
    read = Mock(return_value="补充推导")
    identity, pages = materials.publish("补充讲义.pdf", data, read)
    assert pages == ["Course handout", "补充推导"] and read.call_count == 1
    assert materials.unit_source(identity, 2)["location"] == "PDF 第 2 页"
    assert materials.illustrations(".pdf", data, 2)[0].startswith(b"\x89PNG")
    md_id, _ = materials.publish("步骤.md", "第一步\n\n第二步".encode("utf-8-sig"))
    second = materials.unit_source(md_id, 2)
    assert (second["location"], second["excerpt"]) == ("讲义第 2 段", "第二步")


def test_teacher_publishes_slide_student_asks_and_opens_citation(offline_models, tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "files.sqlite"))
    uploaded = _presentation()
    real_upload = st.file_uploader

    def uploader(label, *args, **kwargs):
        if label == "选择课件或讲义":
            return uploaded
        return real_upload(label, *args, **kwargs)

    monkeypatch.setattr(st, "file_uploader", uploader)
    teacher = AppTest.from_file(str(APP_PATH.parent / "frontend" / "app.py"), default_timeout=20)
    run_app(teacher)
    teacher.radio(key="teacher_workspace").set_value("课程资料")
    run_app(teacher)
    next(b for b in teacher.button if b.label == "发布到课程资料").click()
    run_app(teacher)
    assert any("已发布 2 页" in s.value for s in teacher.success)

    offline_models.stream.side_effect = lambda _: iter([SimpleNamespace(content="根据实测频率读取相位角 [P1]。")])
    student = run_app()
    student.chat_input[0].set_value("相位裕度实验如何读取相位角？")
    run_app(student)
    answer = student.session_state["messages"][-1]
    hits = {source["id"]: source for source in answer["sources"]}
    assert hits["P1"]["unit"] == 2 and hits["P1"]["kind"] == "material"
    assert "相位裕度实验中" in offline_models.stream.call_args.args[0]["context"]
    assert "[P1]" in answer["content"]
    student.button(key="source_1_P1").click()
    run_app(student)
    assert student.session_state["course_reader"]["unit"] == 2
    assert any("第 2 张幻灯片" in item.value for item in student.caption)
