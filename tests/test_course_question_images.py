"""Student image questions, validated and answered without using a network service."""
import base64
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from backend.services import course_images
from backend.services.course_chat import recent_history, retrieval_query
from test_chat_ui import APP_PATH, offline_models, run_app


def photo():
    buffer = BytesIO()
    Image.new("RGBA", (32, 16), (255, 0, 0, 0)).save(buffer, "PNG")
    return course_images.prepare_image(r"C:\fakepath\题图.png", buffer.getvalue())


def test_upload_decodes_and_normalizes_pixels_before_vision():
    image = photo()
    assert image["name"] == "题图.png"
    with Image.open(BytesIO(image["data"])) as saved:
        assert saved.format == "JPEG" and saved.size == (32, 16)
        assert saved.getpixel((0, 0)) == (255, 255, 255)
    with pytest.raises(ValueError, match="无法读取"):
        course_images.prepare_image("题图.jpg", b"this is text")
    with pytest.raises(ValueError, match="20 MB"):
        course_images.prepare_image("题图.png", b"x" * (course_images.MAX_IMAGE_BYTES + 1))


def test_crop_keeps_its_page_when_vision_is_retried(offline_models, monkeypatch):
    cropped = photo()
    source = {"id": "S1", "title": "自动控制原理", "page": 61, "bbox": [30, 50, 420, 650]}
    read = Mock(side_effect=[RuntimeError("temporarily unavailable"), "图中有一个负反馈回路。"])
    monkeypatch.setattr(course_images, "read_question_image", read)
    app = run_app()
    app.session_state["course_draft_image"] = cropped
    app.session_state["course_draft_source"] = source
    app.session_state["course_image_is_clip"] = True
    run_app(app)
    app.chat_input[0].set_value("解释这个框图")
    run_app(app)
    assert app.session_state["messages"][-1]["question_source"] == source
    assert "course_draft_source" not in app.session_state
    app.button(key="retry_course_1").click()
    run_app(app)
    answer = app.session_state["messages"][-1]
    assert answer["sources"][0]["bbox"] == source["bbox"]
    assert answer["sources"][0]["page"] == 61
    assert "教材 PDF 第 61 页" in offline_models.stream.call_args.args[0]["context"]


def test_vision_receives_the_actual_pixels_and_question(monkeypatch):
    from backend.services import ai_pipeline
    fake = Mock()
    fake.invoke.return_value = SimpleNamespace(content=[{"type": "text", "text": "开环传递函数为 G(s)。"}])
    factory = Mock(return_value=fake)
    monkeypatch.setattr(ai_pipeline, "_get_llm", factory)
    image = photo()
    assert course_images.read_question_image(image, "这张图的反馈支路在哪里？") == "开环传递函数为 G(s)。"
    factory.assert_called_once_with("vision")
    blocks = fake.invoke.call_args.args[0][-1].content
    assert base64.b64decode(blocks[0]["image_url"]["url"].split(",")[1]) == image["data"]
    assert blocks[1]["text"] == "这张图的反馈支路在哪里？"


@pytest.mark.parametrize("with_text", [False, True])
def test_image_turn_retrieves_answers_and_reopens(offline_models, monkeypatch, with_text):
    image = photo()
    reading = "电动机转速通过负反馈连接至求和点，传递函数为 G(s)。"
    read = Mock(return_value=reading)
    monkeypatch.setattr(course_images, "read_question_image", read)
    app = run_app()
    app.session_state["course_draft_image"] = image
    run_app(app)
    if with_text:
        app.chat_input[0].set_value("请解释反馈方向")
    else:
        app.button(key="ask_initial_send_photo").click()
    run_app(app)
    user, answer = app.session_state["messages"]
    assert user["image"]["data"] == image["data"]
    assert user["image"]["transcript"] == reading
    assert user["content"] == ("请解释反馈方向" if with_text else "请解释这张题图，并说明解题思路。")
    assert answer["content"] == "教材中的回答"
    assert reading in offline_models.stream.call_args.args[0]["question"]
    assert "course_draft_image" not in app.session_state
    reopened = AppTest.from_file(str(APP_PATH), default_timeout=15)
    reopened.query_params["chat"] = app.query_params["chat"]
    run_app(reopened)
    assert reopened.session_state["messages"] == [user, answer]
    assert reading in recent_history([user, answer])
    assert "传递函数" in retrieval_query("这张图的反馈支路呢？", [user, answer])
    assert len([e for e in app.expander if e.label == "查看题图识别内容"]) == 1
    read.assert_called_once()


def test_local_mode_keeps_question_image_available_for_retry(offline_models, monkeypatch):
    monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    read = Mock(return_value="反馈回路")
    monkeypatch.setattr(course_images, "read_question_image", read)
    app = run_app()
    app.session_state["course_draft_image"] = photo()
    run_app(app)
    app.button(key="ask_initial_send_photo").click()
    run_app(app)
    assert any("本地摘答模式" in error.value for error in app.error)
    read.assert_not_called()
    monkeypatch.delenv("COURSE_ANSWER_MODE")
    app.button(key="retry_course_1").click()
    run_app(app)
    messages = app.session_state["messages"]
    assert len(messages) == 4 and messages[0]["image"]["data"] == messages[2]["image"]["data"]
    assert messages[-1]["content"] == "教材中的回答"
    read.assert_called_once()
