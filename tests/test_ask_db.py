"""Legacy CLI regressions without environment access, embeddings or API calls."""

import importlib
from pathlib import Path
import socket
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

import ask_db


@pytest.fixture
def cli_models(monkeypatch):
    load_env = Mock()
    text_search = Mock(return_value=[{"content": "教材原文依据", "metadata": {"Chapter": "第三章"}}])
    store = Mock()
    store.similarity_search.return_value = []
    get_vectorstore = Mock(return_value=store)
    get_llm = Mock()
    prompt = MagicMock()
    stream = Mock(side_effect=lambda _: iter([SimpleNamespace(content="来自教材的回答")]))
    prompt.__or__.return_value.stream = stream
    dependencies = {
        "dotenv": {"load_dotenv": load_env},
        "backend.services.local_db": {"similarity_search": text_search, "get_vectorstore": get_vectorstore},
        "backend.services.ai_pipeline": {"_get_llm": get_llm},
        "langchain_core.prompts": {"ChatPromptTemplate": SimpleNamespace(from_messages=Mock(return_value=prompt))},
    }
    for name, members in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
    no_network = Mock(side_effect=AssertionError("Unexpected network call"))
    monkeypatch.setattr("requests.sessions.Session.request", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    yield SimpleNamespace(
        load_env=load_env, text_search=text_search, store=store, get_vectorstore=get_vectorstore,
        get_llm=get_llm, stream=stream,
    )
    no_network.assert_not_called()


def run_cli(monkeypatch, questions):
    answers = iter(questions)
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert ask_db.main() == 0


def test_import_does_not_read_environment_or_initialize_models(cli_models):
    importlib.reload(ask_db)
    cli_models.load_env.assert_not_called()
    cli_models.text_search.assert_not_called()
    cli_models.get_vectorstore.assert_not_called()
    cli_models.get_llm.assert_not_called()


def test_cli_uses_shared_configuration_and_excludes_generated_descriptions(cli_models, monkeypatch, capsys):
    cli_models.text_search.return_value = [
        {"content": "教材原文：左半平面特征根", "metadata": {"Chapter": "第三章"}},
        {"content": "错误图像说明：右半平面极点都稳定", "metadata": {"source_type": "image"}},
    ]
    cli_models.store.similarity_search.return_value = [
        SimpleNamespace(page_content="另一个错误图像说明", metadata={"source_type": "image", "image_path": "figure-one.png"}),
        SimpleNamespace(page_content="第三个错误图像说明", metadata={"source_type": "image", "image_path": "figure-two.png"}),
    ]
    run_cli(monkeypatch, ["  稳定性判据是什么？  ", "退出"])

    cli_models.load_env.assert_called_once_with(Path(ask_db.__file__).resolve().parent / ".env")
    cli_models.text_search.assert_called_once_with("稳定性判据是什么？", top_k=5)
    cli_models.get_llm.assert_called_once_with("logic")
    cli_models.store.similarity_search.assert_called_once_with("稳定性判据是什么？", k=2, filter={"source_type": "image"})
    context = cli_models.stream.call_args.args[0]["context"]
    assert "教材原文：左半平面特征根" in context
    assert "错误图像说明" not in context
    output = capsys.readouterr().out
    assert "来自教材的回答" in output
    assert "figure-one.png" in output and "figure-two.png" in output
    assert "错误图像说明" not in output


@pytest.mark.parametrize("results", [
    [],
    [{"content": "仅有生成说明", "metadata": {"source_type": "image"}}],
    [{"content": " \n ", "metadata": {"Chapter": "第三章"}}],
])
def test_no_text_does_not_initialize_or_call_model(cli_models, monkeypatch, capsys, results):
    cli_models.text_search.return_value = results
    run_cli(monkeypatch, ["缺少正文的问题", "Q"])
    assert "知识库中暂无该部分内容" in capsys.readouterr().out
    cli_models.get_llm.assert_not_called()
    cli_models.stream.assert_not_called()
    cli_models.get_vectorstore.assert_not_called()


def test_failed_images_do_not_erase_answer_or_stop_next_question(cli_models, monkeypatch, capsys):
    cli_models.store.similarity_search.side_effect = RuntimeError("private-image-failure")
    run_cli(monkeypatch, ["第一问", "第二问", "quit"])
    output = capsys.readouterr().out
    assert output.count("来自教材的回答") == 2
    assert output.count("教材图表暂时未能加载，正文回答已保留。") == 2
    assert "private-image-failure" not in output
    assert cli_models.text_search.call_args_list == [call("第一问", top_k=5), call("第二问", top_k=5)]


def test_blank_and_exit_commands_do_not_load_database(cli_models, monkeypatch, capsys):
    run_cli(monkeypatch, ["   ", " exit "])
    assert "智能助教下线，再见！" in capsys.readouterr().out
    cli_models.text_search.assert_not_called()
    cli_models.get_vectorstore.assert_not_called()
    cli_models.get_llm.assert_not_called()


def test_provider_failure_is_redacted_and_cli_can_exit(cli_models, monkeypatch, capsys):
    class BillingFailure(RuntimeError):
        status_code = 400
        body = {"code": "Arrearage"}

    cli_models.stream.side_effect = BillingFailure("private-provider-secret")
    run_cli(monkeypatch, ["提问", "q"])
    output = capsys.readouterr().out
    assert "账户欠费" in output
    assert "private-provider-secret" not in output
    assert "智能助教下线，再见！" in output
    cli_models.get_vectorstore.assert_not_called()
