from unittest.mock import MagicMock

from frontend import course_recents as recents


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def test_fresh_browser_state_hydrates_and_only_sends_explicit_changes(monkeypatch):
    a, b, c = (s * 43 for s in "ABC")
    state = State(course_recent={})
    monkeypatch.setattr(recents.st, "session_state", state)
    response = {"epoch": "initial", "items": [[a, "A"], [b, "B"]], "ack": None}
    bridge = MagicMock(return_value=response)
    monkeypatch.setattr(recents, "_bridge", bridge)
    recents.sync_recent_chats()
    assert bridge.call_args.kwargs["command"] is None
    assert list(state.course_recent) == [a, b]
    state.course_recent = {c: "C", a: "A", b: "B"}
    recents.sync_recent_chats()
    cmd = bridge.call_args.kwargs["command"]
    assert cmd["items"] == [(c, "C")]
    assert list(state.course_recent) == [c, a, b]
    bridge.return_value = {"epoch": "initial", "items": [[c, "C"], *response["items"]], "ack": cmd["id"]}
    recents.sync_recent_chats()
    assert state.device_recent_pending is None
    bridge.return_value = {"epoch": "new-clear", "items": [], "ack": None}
    recents.sync_recent_chats()
    assert not state.course_recent


def test_clear_wins_against_stale_tab_and_storage_falls_back_to_session(monkeypatch):
    token = "X" * 43
    state = State(course_recent={token: "提问"},device_recent_epoch="old")
    monkeypatch.setattr(recents.st, "session_state", state)
    monkeypatch.setattr(recents.st, "toast", lambda label: None)
    bridge = MagicMock(return_value={"available": False})
    monkeypatch.setattr(recents, "_bridge", bridge)
    recents.sync_recent_chats()
    assert state.course_recent == {token: "提问"}
    bridge.return_value = {"epoch": "cleared-elsewhere", "items": [], "ack": None}
    recents.sync_recent_chats()
    assert not state.course_recent and state.device_recent_pending is None
    recents.clear_recent_chats()
    bridge.return_value = {"epoch": "cleared-elsewhere", "items": [[token, "过期结果"]], "ack": None}
    recents.sync_recent_chats()
    assert bridge.call_args.kwargs["command"]["kind"] == "clear" and not state.course_recent


def test_clamps_count_and_strips_malformed_capabilities():
    entries = [("bad", "x"), (None, {})] + [(str(i).zfill(43), str(i) * 200) for i in range(16)]
    kept = recents._clean(entries)
    assert len(kept) == 12
    assert all(len(title) <= 160 for title in kept.values())
