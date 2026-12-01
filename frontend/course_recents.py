"""Synchronize the current browser's private course links without a server-wide index."""
from pathlib import Path
import re
import secrets

import streamlit as st
import streamlit.components.v1 as components


_bridge = components.declare_component("course_browser_recents",
                                       path=str(Path(__file__).with_name("course_recents_component")))
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


def _clean(rows):
    result = {}
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            continue
        token, title = row
        if isinstance(token, str) and _TOKEN.fullmatch(token) and isinstance(title, str):
            result.setdefault(token, title[:160])
        if len(result) == 12:
            break
    return result


def _changed(before, after):
    changed = [(k, v) for k, v in after.items() if before.get(k) != v]
    old_head, new_head = next(iter(before), None), next(iter(after), None)
    if new_head and new_head != old_head and new_head in before:
        changed.insert(0, (new_head, after[new_head]))
    return changed


def clear_recent_chats():
    state = st.session_state
    state.course_recent = {}
    state.device_recent_baseline = {}
    state.device_recent_pending = {"id": secrets.token_hex(12), "kind": "clear",
                                   "epoch": state.get("device_recent_epoch")}
    if state.get("device_recent_available") is False:
        st.toast("本次会话的最近记录已清除")


def sync_recent_chats():
    state = st.session_state
    recent = _clean(state.get("course_recent", {}).items())
    delta = _changed(state.get("device_recent_baseline", {}), recent)
    pending = state.get("device_recent_pending")
    if delta:
        older = (pending or {}).get("items", [])
        pending = {"id": secrets.token_hex(12), "kind": "remember", "epoch": state.get("device_recent_epoch"),
                   "items": list(_clean([*delta, *older]).items())}
    reply = _bridge(command=pending, key="course_recent_device", default=None)
    if isinstance(reply, dict) and isinstance(reply.get("items"), list) and isinstance(reply.get("epoch"), str):
        state.device_recent_available = True
        epoch = reply["epoch"]
        if pending and pending["kind"] == "clear" and reply.get("ack") == pending["id"]:
            st.toast("本设备的最近记录已清除")
        if pending and (reply.get("ack") == pending["id"] or pending.get("epoch") not in (None, epoch)):
            pending = None
        device = _clean(reply["items"])
        if pending and pending["kind"] == "clear":
            recent = {}
        else:
            recent = _clean([*(pending or {}).get("items", []), *device.items()])
        state.device_recent_epoch = epoch
    elif isinstance(reply, dict) and reply.get("available") is False:
        state.device_recent_available = False
    state.device_recent_pending = pending
    state.device_recent_baseline = recent.copy()
    state.course_recent = recent
