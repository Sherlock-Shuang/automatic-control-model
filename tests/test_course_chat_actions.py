from streamlit.testing.v1 import AppTest

from backend.services import course_chat
from test_chat_ui import APP_PATH, offline_models, run_app


def saved_chat():
    store = course_chat.CourseChatStore()
    token = store.create_chat()
    store.append_turn(token, "反馈如何工作？", {
        "content": "比较输出与设定值。 [S1]\n\n比较器给出误差信号。",
        "sources": [{"id": "S1", "page": 4, "excerpt": "负反馈"}],
    })
    store.append_turn(token, "后来问的问题", {"content": "后来得到的回答。"})
    app = AppTest.from_file(str(APP_PATH), default_timeout=15)
    app.query_params.update({"chat": [token]})
    run_app(app)
    return store, token, app


def test_first_answer_can_open_independent_branch_and_return(offline_models):
    store, original, app = saved_chat()
    app.button(key="branch_answer_1").click()
    run_app(app)
    branch = app.session_state["course_loaded"]
    assert branch != original
    assert app.session_state["messages"] == store.load_chat(original)[:2]
    assert app.button(key="source_1_S1")
    app.button(key=f"recent_{original}").click()
    run_app(app)
    assert app.session_state["messages"] == store.load_chat(original)
    assert app.session_state["messages"][-1]["content"] == "后来得到的回答。"
    assert store.load_chat(branch)[-1]["sources"][0]["page"] == 4


def test_quote_followup_uses_selected_earlier_paragraph(offline_models, monkeypatch):
    monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    store, token, app = saved_chat()
    app.selectbox(key=f"quote_passage_{token}_1").set_value(1)
    run_app(app)
    prompt = next(item for item in app.text_input if item.label == "针对这段回答，你想问什么？")
    prompt.set_value("能用个例子解释吗？")
    next(button for button in app.button if button.label == "发送追问").click()
    run_app(app)
    asked = store.load_chat(token)[-2]["content"]
    assert asked.startswith("能用个例子解释吗？")
    assert "反馈如何工作？" in asked and "> 比较器给出误差信号。" in asked
    assert "比较输出与设定值" not in asked
    assert "后来得到的回答" not in asked
