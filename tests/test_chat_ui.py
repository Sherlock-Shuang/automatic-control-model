"""Offline course Q&A regressions; no credentials, embeddings, or model calls."""

import builtins
import json
import os
from pathlib import Path
import socket
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def offline_models(monkeypatch, tmp_path):
    """Replace model dependencies before Streamlit can import any of them."""
    from backend.services import course_sources
    monkeypatch.delenv("COURSE_ANSWER_MODE", raising=False)
    monkeypatch.setattr(course_sources, "CONTENT_LIST", tmp_path / "pages.json")
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path / "captions"))
    review = tmp_path / "test-review.json"
    review.write_text(json.dumps({
        "filename": "演示录像.mp4", "source_label": "测试索引",
        "recommendations": [["演示录像.mp4", "01:07–02:11"], ["示例课.mp4", "03:12–03:30"]],
        "segments": [["01:07", "01:19"], ["02:03", "02:11"]],
    }), encoding="utf-8")
    monkeypatch.setenv("COURSE_REVIEW_INDEX", str(review))
    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(tmp_path / "chats.sqlite"))
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "materials.sqlite"))
    load_env = Mock()
    get_vectorstore = Mock(side_effect=RuntimeError("Synthetic unavailable index"))
    get_llm = Mock()
    prompt = MagicMock()
    prompt_factory = Mock(return_value=prompt)
    stream = Mock(return_value=iter([SimpleNamespace(content="教材中的回答")]))
    prompt.__or__.return_value.stream = stream
    dependencies = {
        "dotenv": {"load_dotenv": load_env},
        "backend.services.local_db": {"get_vectorstore": get_vectorstore},
        "backend.services.ai_pipeline": {"_get_llm": get_llm},
        "langchain_core.prompts": {"ChatPromptTemplate": SimpleNamespace(from_messages=prompt_factory)},
    }
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    imported_dependencies = []
    real_import = builtins.__import__

    def track_import(name, *args, **kwargs):
        if name in dependencies:
            imported_dependencies.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", track_import)
    no_network = Mock(side_effect=AssertionError("Unexpected network request"))
    monkeypatch.setattr("requests.sessions.Session.request", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    st.cache_resource.clear()
    yield SimpleNamespace(
        load_env=load_env, get_vectorstore=get_vectorstore, get_llm=get_llm,
        imported_dependencies=imported_dependencies, stream=stream,
    )
    no_network.assert_not_called()
    st.cache_resource.clear()


def run_app(app=None):
    app = AppTest.from_file(str(APP_PATH), default_timeout=15) if app is None else app
    app.run()
    assert not app.exception, [error.message for error in app.exception]
    return app


def test_initial_page_does_not_import_or_load_model_or_environment(offline_models):
    app = run_app()

    assert len(app.chat_input) == 1
    assert len([button for button in app.button if (button.key or "").startswith("starter_")]) == 3
    assert not app.session_state["messages"]
    assert offline_models.imported_dependencies == []
    offline_models.load_env.assert_not_called()
    offline_models.get_vectorstore.assert_not_called()
    offline_models.get_llm.assert_not_called()


def test_example_question_can_retry_failure_and_start_new_conversation(offline_models):
    app = run_app()
    app.button(key="starter_01").click()
    run_app(app)

    messages = app.session_state["messages"]
    question = messages[0]["content"]
    assert question and messages[0]["role"] == "user"
    assert messages[1]["error"] is True
    assert len(app.error) == 1
    assert "未完成" in app.error[0].value
    assert not any((button.key or "").startswith("starter_") for button in app.button)
    offline_models.get_vectorstore.assert_called_once()
    offline_models.load_env.assert_called_once_with(APP_PATH.parent / ".env")
    offline_models.get_llm.assert_not_called()

    app.button(key="retry_course_1").click()
    run_app(app)
    assert offline_models.get_vectorstore.call_count == 2
    assert len(app.session_state["messages"]) == 4
    assert app.session_state["messages"][2]["content"] == question
    assert app.session_state["messages"][3]["error"] is True

    next(button for button in app.button if button.label == "新建对话").click()
    run_app(app)
    assert not app.session_state["messages"]
    assert not app.error
    assert len([button for button in app.button if (button.key or "").startswith("starter_")]) == 3
    assert offline_models.get_vectorstore.call_count == 2


def test_answer_uses_shared_resources_and_preserves_proxy_configuration(offline_models, monkeypatch):
    proxy_settings = {
        "http_proxy": "http://proxy.example:8080",
        "https_proxy": "http://proxy.example:8081",
        "ALL_PROXY": "socks5://proxy.example:1080",
    }
    for name, value in proxy_settings.items():
        monkeypatch.setenv(name, value)
    store = Mock()
    store.similarity_search.return_value = [SimpleNamespace(page_content="单位负反馈公式", metadata={})]
    offline_models.get_vectorstore.side_effect = None
    offline_models.get_vectorstore.return_value = store
    app = run_app()
    app.chat_input[0].set_value("单位负反馈公式是什么？")
    run_app(app)

    assert not app.error
    offline_models.load_env.assert_called_once_with(APP_PATH.parent / ".env")
    offline_models.get_vectorstore.assert_called_once_with()
    offline_models.get_llm.assert_called_once_with("logic")
    assert store.similarity_search.call_args_list == [
        call("单位负反馈公式是什么？", k=5, filter={"source_type": {"$ne": "image"}}),
    ]
    assert app.session_state["messages"][-1]["content"] == "教材中的回答"
    assert "单位负反馈公式" in offline_models.stream.call_args.args[0]["context"]
    assert {name: os.environ[name] for name in proxy_settings} == proxy_settings


def test_empty_retrieval_does_not_ask_model_to_invent_answer(offline_models):
    store = Mock()
    store.similarity_search.return_value = []
    offline_models.get_vectorstore.side_effect = None
    offline_models.get_vectorstore.return_value = store
    app = run_app()
    app.chat_input[0].set_value("未收录的课程内容")
    run_app(app)

    assert not app.error
    assert app.session_state["messages"][-1]["content"] == "现有课程资料还不足以回答这个问题。可以把相关题干或公式发来。"
    offline_models.stream.assert_not_called()
    offline_models.get_llm.assert_not_called()
    assert store.similarity_search.call_count == 1


def test_billing_failure_is_actionable_without_exposing_provider_body(offline_models):
    class BillingFailure(RuntimeError):
        status_code = 400
        body = {"code": "Arrearage", "message": "private-provider-message-and-key"}

    store = Mock()
    store.similarity_search.return_value = [SimpleNamespace(page_content="已有教材", metadata={})]
    offline_models.get_vectorstore.side_effect = None
    offline_models.get_vectorstore.return_value = store
    offline_models.stream.side_effect = BillingFailure("private-provider-message-and-key")
    app = run_app()
    app.chat_input[0].set_value("系统稳定的条件是什么？")
    run_app(app)

    assert any("账户欠费" in info.value for info in app.info)
    assert app.session_state["messages"][-1]["error"] is True
    assert "private-provider" not in str(app.session_state["messages"])
    assert "private-provider" not in " ".join(error.value for error in app.error)


def test_generated_image_description_is_never_sent_to_model(offline_models):
    wrong_image = SimpleNamespace(
        page_content="错误的 AI 图像说明：所有右半平面极点都稳定",
        metadata={"source_type": "image", "image_path": "chart-one.png"},
    )
    legacy_text = SimpleNamespace(page_content="教材原文：闭环特征根应处于左半平面", metadata={"Chapter": "第三章"})
    store = Mock()
    # Even if a retrieval backend ignores the text filter, do not trust an image
    # description or attach an unrelated diagram.
    store.similarity_search.side_effect = [
        [wrong_image, legacy_text],
        [wrong_image, SimpleNamespace(page_content="另一个错误说明", metadata={"source_type": "image", "image_path": "chart-two.png"})],
    ]
    offline_models.get_vectorstore.side_effect = None
    offline_models.get_vectorstore.return_value = store
    app = run_app()
    app.chat_input[0].set_value("如何判断稳定？")
    run_app(app)

    context = offline_models.stream.call_args.args[0]["context"]
    assert "教材原文：闭环特征根应处于左半平面" in context
    assert "错误" not in context
    assert "所有右半平面极点都稳定" not in context
    assert not app.session_state["messages"][-1].get("images")
    assert store.similarity_search.call_args_list == [
        call("如何判断稳定？", k=5, filter={"source_type": {"$ne": "image"}}),
    ]


@pytest.mark.parametrize("document", [
    SimpleNamespace(page_content="只有不可信图像说明", metadata={"source_type": "image"}),
    SimpleNamespace(page_content=" \n ", metadata={"Chapter": "第三章"}),
])
def test_no_textbook_text_does_not_initialize_or_call_model(offline_models, document):
    store = Mock()
    store.similarity_search.return_value = [document]
    offline_models.get_vectorstore.side_effect = None
    offline_models.get_vectorstore.return_value = store
    app = run_app()
    app.chat_input[0].set_value("没有正文依据的问题")
    run_app(app)

    assert app.session_state["messages"][-1]["content"] == "现有课程资料还不足以回答这个问题。可以把相关题干或公式发来。"
    assert not app.session_state["messages"][-1].get("images")
    offline_models.get_llm.assert_not_called()
    offline_models.stream.assert_not_called()
    assert store.similarity_search.call_count == 1


def test_saved_legacy_chat_has_no_automatic_illustrations(offline_models):
    from backend.services.course_chat import CourseChatStore
    archive = CourseChatStore()
    token = archive.create_chat()
    archive.append_turn(token, "历史问题", {"content": "历史回答", "images": ["old-chart.png"],
                                        "image_warning": "教材图表暂时未能加载。"})
    app = AppTest.from_file(str(APP_PATH), default_timeout=15)
    app.query_params.update({"chat": [token]})
    run_app(app)
    assert not any("图表" in entry.label for entry in app.expander)
    assert not any("图表" in entry.value for entry in app.caption)
    offline_models.stream.assert_not_called()


def test_follow_up_and_saved_citation_work_across_sessions(offline_models):
    first = SimpleNamespace(page_content="连续系统的闭环特征根应处于左半平面", metadata={"Chapter": "第三章"})
    vectors = Mock()
    vectors.similarity_search.side_effect = [[first], [first]]
    offline_models.get_vectorstore.side_effect = None
    offline_models.get_vectorstore.return_value = vectors
    offline_models.stream.side_effect = lambda payload: iter([SimpleNamespace(content="教材支持这个结论 [S1]")])
    app = run_app()
    app.chat_input[0].set_value("闭环系统为何渐近稳定？")
    run_app(app)
    token = app.session_state["course_loaded"]
    app.chat_input[0].set_value("那如果其中一个极点移到虚轴上呢？")
    run_app(app)
    assert len(app.session_state["messages"]) == 4
    assert "闭环系统为何" in vectors.similarity_search.call_args_list[1].args[0]
    assert "闭环系统为何" in offline_models.stream.call_args.args[0]["history"]

    reopened = AppTest.from_file(str(APP_PATH), default_timeout=15)
    reopened.query_params.update({"chat": [token], "turn": ["1"], "source": ["S1"]})
    run_app(reopened)
    assert len(reopened.session_state["messages"]) == 4
    assert reopened.session_state["course_reader"]["excerpt"] == first.page_content
    assert vectors.similarity_search.call_count == 2

    fresh = run_app()
    assert fresh.session_state["messages"] == []
    assert not fresh.session_state["course_recent"]



def test_legacy_footer_is_hidden_and_time_index_is_available(offline_models):
    from backend.services.course_chat import CourseChatStore
    archive = CourseChatStore()
    token = archive.create_chat()
    footer = "知识库中暂无该部分内容的具体编号或页码指向。"
    archive.append_turn(token, "解释奈奎斯特判据", {"content": "奈奎斯特判据需要闭环条件。" + footer})
    app = AppTest.from_file(str(APP_PATH), default_timeout=15)
    app.query_params.update({"chat": [token]})
    run_app(app)
    visible = [entry.value for entry in app.markdown]
    assert any("奈奎斯特判据需要闭环条件。" in text for text in visible)
    assert all(footer not in text for text in visible)
    for interval in ["01:07–02:11", "03:12–03:30"]:
        assert any(interval in text for text in visible)
    assert not app.get("link_button")
    assert archive.load_chat(token)[-1]["content"].endswith(footer)


def test_direct_request_for_archived_video_times_works_offline(offline_models):
    app = run_app()
    app.chat_input[0].set_value("奈奎斯特判据的时间戳在哪里？")
    run_app(app)
    assert app.session_state["messages"][-1]["show_review_times"]
    assert any("复习录像" in item.label for item in app.expander)
    app.checkbox(key="turn_1_review_segments").check()
    run_app(app)
    assert any("01:07–01:19" in entry.value for entry in app.markdown)
    app.selectbox(key="turn_1_review_minute").set_value("02")
    run_app(app)
    assert any("02:03–02:11" in entry.value for entry in app.markdown)
    offline_models.get_llm.assert_not_called()
