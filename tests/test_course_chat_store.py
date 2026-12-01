from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3

import pytest

from backend.services.course_chat import CourseChatStore, recent_history, retrieval_query


def test_private_links_reopen_only_their_own_history(tmp_path):
    store = CourseChatStore(tmp_path / "history.sqlite3")
    first, second = store.create_chat(), store.create_chat()
    source = {"page": 15, "label": "教材", "id": "S1"}
    store.append_turn(first, "什么是反馈？", {"content": "见教材。", "sources": [source]})
    restarted = CourseChatStore(store.database)
    assert restarted.load_chat(first) == [
        {"role": "user", "content": "什么是反馈？"},
        {"role": "assistant", "content": "见教材。", "sources": [source]},
    ]
    assert restarted.load_chat(second) == []
    for invalid in (None, "../other", "a" * 43):
        assert restarted.load_chat(invalid) is None
        with pytest.raises(KeyError):
            restarted.append_turn(invalid, "问题", {"content": "回答"})


def test_completed_turns_stay_paired_on_concurrent_writes(tmp_path):
    store = CourseChatStore(tmp_path / "history.sqlite3")
    token = store.create_chat()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: store.append_turn(token, str(i), {"content": f"答{i}"}), range(8)))
    messages = store.load_chat(token)
    assert len(messages) == 16
    for ask, answer in zip(messages[::2], messages[1::2]):
        assert answer["content"] == f"答{ask['content']}"
    with pytest.raises(TypeError):
        store.append_turn(token, "原图不能直接存储", {"content": "原图", "sources": [b"PNG"]})
    assert store.load_chat(token) == messages


def test_fork_takes_only_selected_prefix_with_its_image_and_sources(tmp_path):
    store = CourseChatStore(tmp_path / "history.sqlite3")
    original, unrelated = store.create_chat(), store.create_chat()
    store.append_turn(unrelated, "另一条对话", {"content": "私有内容"})
    store.append_turn(original, {"content": "图中反馈的方向？", "image": {
        "name": "框图.png", "data": b"example image bytes", "transcript": "单位负反馈"}},
        {"content": "见 [S1]、[V1]", "sources": [
            {"id": "S1", "page": 17}, {"id": "V1", "start_ms": 3000}]})
    store.append_turn(original, "继续", {"content": "原来的第二答"})
    branch = store.fork_chat(original, 1)
    assert branch != original
    assert store.load_chat(branch) == store.load_chat(original)[:2]
    store.append_turn(branch, "换一个方法", {"content": "分支的第二答"})
    assert store.load_chat(original)[-1]["content"] == "原来的第二答"
    assert store.load_chat(branch)[-1]["content"] == "分支的第二答"
    assert len(store.load_chat(unrelated)) == 2
    second_branch = store.fork_chat(branch, 2)
    assert store.load_chat(second_branch) == store.load_chat(branch)


def test_fork_rolls_back_bad_prefix_and_protects_other_chats(tmp_path):
    store = CourseChatStore(tmp_path / "history.sqlite3")
    token = store.create_chat()
    store.append_turn(token, "第一问", {"content": "第一答"})
    for count in (0, -1, 2, True, "1", 10**40):
        with pytest.raises(ValueError):
            store.fork_chat(token, count)
    for invalid in (None, "../token", "x" * 43):
        with pytest.raises(KeyError):
            store.fork_chat(invalid, 1)
    with closing(sqlite3.connect(store.database)) as db:
        assert db.execute("SELECT COUNT(*) FROM chats").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 1


def test_buffered_turns_roll_back_and_retry_together(tmp_path, monkeypatch):
    database = tmp_path / "isolated.sqlite3"
    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(database))
    store = CourseChatStore()
    token = store.create_chat()
    assert store.database == database
    assert CourseChatStore(tmp_path / "different.sqlite3").load_chat(token) is None
    batch = [("第一问", {"content": "第一答"}), ("追问", {"content": "第二答"})]
    with closing(sqlite3.connect(database)) as db, db:
        db.execute(
            "CREATE TRIGGER interrupted BEFORE INSERT ON turns WHEN NEW.question = '追问' "
            "BEGIN SELECT RAISE(ABORT, 'simulated storage failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        store.append_turns(token, batch)
    assert store.load_chat(token) == []
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("DROP TRIGGER interrupted")
    store.append_turns(token, batch)
    assert [m["content"] for m in CourseChatStore().load_chat(token)] == ["第一问", "第一答", "追问", "第二答"]


def test_follow_up_keeps_topic_without_reusing_failed_answers_or_unrelated_history():
    def pair(question, answer, **flags):
        return [{"role": "user", "content": question},
                {"role": "assistant", "content": answer, **flags}]

    history = (pair("闭环极点与稳定性有什么关系？", "连续时间系统")
               + pair("为什么？", "由系统自然响应")
               + pair("占位", "服务失败", error=True)
               + [{"role": "user", "content": "那如果增益变大呢？"}])
    query = retrieval_query("那如果增益变大呢？", history)
    assert "闭环极点" in query and "系统自然响应" in query
    assert "服务失败" not in query and "占位" not in recent_history(history)
    assert retrieval_query("什么是伯德图？", history) == "什么是伯德图？"
    assert retrieval_query("为什么？", []) == "为什么？"
    long_history = sum((pair(str(i) * 1000, "长" * 1000) for i in range(8)), [])
    assert len(recent_history(long_history)) < 4500
    assert "00000" not in recent_history(long_history)
