from contextlib import closing

from streamlit.testing.v1 import AppTest

from backend.services.course_chat import CourseChatStore
from frontend.course_history import conversation_markdown, search_history
from frontend.theme import fixed_course_link


def test_full_text_returns_saved_and_current_hits_including_later_answers_only(tmp_path):
    store = CourseChatStore(tmp_path / "chat.sqlite3")
    current, previous, stranger = (store.create_chat() for _ in range(3))
    store.append_turns(previous, [
        ("采样频率怎么定？", {"content": "看信号带宽。"}),
        ({"content": "看这道题", "image": {"name": "question.png", "data": b"BLOB"}},
         {"content": "可按采样定理估算。", "sources": [{"chapter": "仅出现在资料中的术语"}]}),
    ])
    store.append_turn(stranger, "采样频率", {"content": "其他同学的记录"})
    messages = [{"role": "user", "content": "追问"}, {"role": "assistant", "content": "提高採樣頻率。"}]
    hits = search_history({previous: "第一节"}, current, messages, "采样", store)
    assert set(hits) == {previous, current}
    assert [hit.turn for hit in hits[previous]] == [1, 3]
    assert hits[previous][0].excerpt.startswith("提问") and hits[previous][1].excerpt.startswith("回答")
    assert hits[current][0].turn == 1 and "采样频率" in hits[current][0].excerpt
    # Searching JSON bodies also matches sources or image content unrelated to the student's question.
    assert not search_history({previous: "第一节"}, None, [], "仅出现在资料中的术语", store)
    # History search deliberately does not select the image table.
    with closing(store._connect()) as db, db:
        db.execute("ALTER TABLE turn_images RENAME COLUMN data TO archived_data")
    assert search_history({previous: "第一节"}, None, [], "带宽", store)[previous][0].turn == 1


def test_export_preserves_formula_and_sources_and_redacts_pasted_private_links():
    token = "A" * 42 + "-"
    messages = [
        {"role": "user", "content": f"请结合 ?chat={token}&source=S1 解释下题图。",
         "image": {"data": b"hidden", "transcript": "单位阶跃输入", "name": "阶跃题.png"}},
        {"role": "assistant", "content": r"由 \(G(s)=\frac{1}{s+1}\) 得 [S1] [V1]。",
         "sources": [{"id": "S1", "page": 45}, {"id": "V1", "kind": "video", "title": "传递函数",
                                               "time_range": "01:23–01:47"}]},
    ]
    doc = conversation_markdown(messages)
    for part in ["学生提问", "助教回答", "$G(s)=", "[S1]", "PDF 第 45 页", "01:23–01:47", "单位阶跃输入"]:
        assert part in doc
    assert token not in doc and "hidden" not in doc


def test_sidebar_filters_with_preexisting_keys_and_opens_result(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(tmp_path / "demo.sqlite3"))
    monkeypatch.setenv("COURSE_ENTRY_ORIGIN", "https://course.example")
    store = CourseChatStore()
    recent, active = store.create_chat(), store.create_chat()
    store.append_turn(recent, "频率响应", {"content": "在频率域查看裕度。"})
    messages = [{"role": "user", "content": "例题"}, {"role": "assistant", "content": "看时域响应。"}]
    app = AppTest.from_string("""
import streamlit as st
from frontend.course_history import render_course_history
def switch(token):
    st.session_state.selected = token
render_course_history(st.session_state.titles, st.session_state.active, st.session_state.messages, switch)
""")
    app.session_state["titles"] = {active: "例题", recent: "频率响应"}
    app.session_state["active"] = active
    app.session_state["messages"] = messages
    app.run()
    assert [item.value for item in app.code] == ["https://course.example/student?chat=" + active]
    assert not app.exception and len([b for b in app.button if (b.key or "").startswith("recent_")]) == 2
    assert app.button(key=f"recent_{active}").disabled
    app.text_input(key="course_history_search").set_value("频率").run()
    assert len([b for b in app.button if (b.key or "").startswith("recent_")]) == 1
    assert app.selectbox[0].label == "2 条匹配"
    app.button(key=f"recent_{recent}").click().run()
    assert not app.exception and app.session_state["selected"] == recent


def test_course_bookmark_uses_only_fixed_origin_and_encodes_tokens(monkeypatch):
    monkeypatch.delenv("COURSE_ENTRY_ORIGIN", raising=False)
    assert fixed_course_link("student", "example") is None
    monkeypatch.setenv("COURSE_ENTRY_ORIGIN", "https://course.example/class?route=other")
    assert fixed_course_link("teacher", "example") is None
    monkeypatch.setenv("COURSE_ENTRY_ORIGIN", "https://course.example/")
    assert fixed_course_link("student", "") is None
    assert fixed_course_link("student", "a&b?c") == "https://course.example/student?chat=a%26b%3Fc"
    assert fixed_course_link("teacher", "a+b") == "https://course.example/teacher?feedback_manage=a%2Bb"
