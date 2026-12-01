"""Teacher and student views of a single classroom feedback round."""

from collections import Counter
from datetime import date
import secrets
import sqlite3

import streamlit as st

from backend.services.classroom_feedback import (
    ACTIONS, LEVELS, RATINGS, ClassroomFeedback, feedback_csv, location_label, question_example,
)
from frontend.theme import fixed_course_link
from backend.services import remote_library
from urllib.parse import quote


def _code():
    return st.session_state.get("feedback_join", "").strip().upper()


class _HostedStudentFeedback:
    def student_view(self, code):
        if not code or len(code) != 8 or not code.isascii() or not code.isalnum():
            return None
        return remote_library.request_json("GET", "/feedback/" + quote(code, safe=""))

    def submit(self, code, receipt, level, rating, location, note, example):
        remote_library.request_json("POST", "/feedback/" + quote(code, safe=""), json={
            "receipt": receipt, "level": level, "rating": rating, "location": location,
            "note": note, "example": example,
        })


def _choose_example(messages, code, previous):
    choices = [previous] if previous else []
    for question, answer in zip(messages[::2], messages[1::2]):
        if question.get("role") == "user" and answer.get("role") == "assistant" and answer.get("content"):
            pair = question_example(question.get("content"), answer.get("content"))
            if pair not in choices:
                choices.append(pair)
    if not choices:
        return None
    with st.expander("附上一次问答供老师复查（选填）"):
        options = [None, *reversed(choices)]
        selected = st.selectbox("选择问答", options, index=options.index(previous), key="feedback_share_" + code,
                                format_func=lambda pair: pair[0][:58] if pair else "不附问答")
        if selected:
            st.caption("提交后老师可以看到以下文字。")
            st.text(selected[0])
            st.text(selected[1])
        return selected


def render_student_feedback(source=None, page=None, messages=()):
    store = _HostedStudentFeedback() if remote_library.enabled() else ClassroomFeedback()
    state = st.session_state
    try:
        if not state.get("feedback_lesson"):
            with st.form("join_feedback"):
                st.text_input("老师提供的课堂码", max_chars=8, key="feedback_join",
                              placeholder="8 位字母或数字")
                if st.form_submit_button("进入课堂", type="primary"):
                    if store.student_view(_code()):
                        state.feedback_lesson = _code()
                        st.rerun()
                    st.warning("没有找到这节课，请核对课堂码。")
            return
        code = state.feedback_lesson
        lesson = store.student_view(code)
        if not lesson:
            state.pop("feedback_lesson", None)
            st.rerun()
        heading, leave = st.columns([4, 1])
        heading.subheader(lesson["title"])
        leave.button("换一节课", on_click=state.pop, args=("feedback_lesson", None))
        if lesson["action"]:
            st.markdown("**老师的教学安排**")
            st.text(lesson["action"] + (" · " + lesson["announcement"] if lesson["announcement"] else ""))
        if lesson["closed"]:
            st.info("本轮反馈已结束。")
            st.button("刷新教学安排")
            return

        saved = state.get("feedback_saved_" + code, {})
        if saved:
            st.success("你的反馈已提交。本次浏览中再次提交会更新这一条。")
        current = location_label(source, page)
        example = _choose_example(messages, code, saved.get("example"))
        with st.form("feedback_response_" + code):
            level = st.radio("这部分听懂了吗？", LEVELS, horizontal=True,
                             index=LEVELS.index(saved["level"]) if saved else None)
            rating = st.selectbox("这次助教回答得怎么样？", RATINGS,
                                  index=RATINGS.index(saved.get("rating", RATINGS[0])))
            options = list(dict.fromkeys(value for value in ("", saved.get("location"), current) if value is not None))
            location = ""
            if len(options) > 1:
                location = st.selectbox("随反馈附上资料位置", options,
                                        index=options.index(saved.get("location", "")),
                                        format_func=lambda item: item or "不附位置")
            note = st.text_area("想让老师再讲哪一步？（选填）", value=saved.get("note", ""),
                                max_chars=500, placeholder="例如：我会列特征方程，还不清楚怎样判断稳定性。")
            st.caption("老师会看到你的选项、选中的资料位置和这段留言。")
            if st.form_submit_button("更新反馈" if saved else "匿名提交", type="primary"):
                if level is None:
                    st.warning("先选一下这部分的理解程度。")
                else:
                    receipt = state.setdefault("feedback_receipt_" + code, secrets.token_urlsafe(32))
                    store.submit(code, receipt, level, rating, location, note, example)
                    state["feedback_saved_" + code] = dict(level=level, rating=rating, location=location, note=note,
                                                           example=example)
                    st.rerun()
        st.button("刷新教学安排")
    except ValueError as exc:
        st.warning(str(exc))
    except (OSError, sqlite3.Error):
        st.error("课堂反馈暂时无法读写，请稍后重试。")


def _open_lesson(store, title):
    _, owner = store.open(title)
    st.session_state["feedback_active_owner"] = owner
    st.query_params["feedback_manage"] = owner
    st.session_state.setdefault("feedback_managed", {})[owner] = title
    st.rerun()


def render_teacher_feedback():
    store = ClassroomFeedback()
    requested_owner = st.query_params.get("feedback_manage")
    owner = st.session_state.get("feedback_active_owner") if requested_owner is None else requested_owner
    if requested_owner is not None and requested_owner != st.session_state.get("feedback_active_owner"):
        st.session_state.pop("feedback_active_owner", None)
    known = st.session_state.setdefault("feedback_managed", {})
    try:
        with st.expander("发起一轮反馈", expanded=not owner):
            with st.form("feedback_open"):
                title = st.text_input("课堂主题", value=f"{date.today():%m月%d日} · 自动控制原理", max_chars=100)
                if st.form_submit_button("开始收集", type="primary"):
                    _open_lesson(store, title)
        if len(known) > 1 or (known and not owner):
            with st.expander("本次打开过的课堂"):
                for token, label in known.items():
                    if st.button(label, key="switch_feedback_" + token, disabled=owner == token):
                        st.session_state["feedback_active_owner"] = token
                        st.query_params["feedback_manage"] = token
                        st.rerun()
        if not owner:
            return
        lesson, entries = store.results(owner)
        st.session_state["feedback_active_owner"] = owner
        if requested_owner is None:
            st.query_params["feedback_manage"] = owner
        known[owner] = lesson["title"]
        code = lesson["code"]
        st.subheader(lesson["title"])
        manage_link = fixed_course_link("teacher", owner)
        instruction = "把课堂码发给学生，在学生端的「课堂反馈」中输入。"
        st.caption(instruction if manage_link else instruction + "请把当前教师管理网址收藏好。")
        st.code(code, language=None)
        if manage_link:
            with st.expander("保存教师管理链接"):
                st.caption("复制后自行保存。持有此链接的人可以查看反馈、管理这节课。")
                st.code(manage_link, language=None)
        refresh, finish = st.columns(2)
        refresh.button("刷新反馈", key="feedback_refresh", use_container_width=True)
        if not lesson["closed"] and finish.button("结束收集", key="feedback_close", use_container_width=True):
            store.close(owner)
            st.rerun()
        st.caption(f"{'已结束' if lesson['closed'] else '收集中'} · {len(entries)} 份匿名反馈")
        if entries:
            levels = Counter(entry["level"] for entry in entries)
            for column, level in zip(st.columns(3), LEVELS):
                column.metric(level, levels[level])
            ratings = Counter(entry["rating"] for entry in entries if entry["rating"] != RATINGS[0])
            if ratings:
                st.write("助教评价　" + "　·　".join(f"{label} {ratings[label]} 份" for label in RATINGS[1:] if ratings[label]))
            places = Counter(entry["location"] for entry in entries if entry["location"] and entry["level"] != LEVELS[0])
            if places:
                st.markdown("**需要再讲的资料**")
                for place, count in places.most_common(5):
                    st.text(f"{place}　·　{count} 份")
            with st.expander(f"逐条查看 · {sum(not row['reviewed'] for row in entries)} 条待看"):
                for row in entries:
                    st.write(f"**{row['level']}**　·　{row['rating']}")
                    if row["location"]:
                        st.caption(row["location"])
                    if row["note"]:
                        st.text(row["note"])
                    if row["question"]:
                        st.caption("学生选送的问答")
                        st.text(row["question"])
                        st.text(row["answer"])
                    if st.button("标回待看" if row["reviewed"] else "标为已阅", key=f"review_{code}_{row['id']}"):
                        store.mark(owner, row["id"], not row["reviewed"])
                        st.rerun()
            st.download_button("导出本轮匿名反馈", data=feedback_csv(lesson, entries),
                               file_name=f"课堂反馈-{code}.csv", mime="text/csv")
        with st.form("feedback_announcement_" + code):
            action = st.selectbox("接下来的教学安排", ACTIONS, index=ACTIONS.index(lesson["action"] or ACTIONS[0]))
            announcement = st.text_input("给学生的说明（选填）", value=lesson["announcement"] or "", max_chars=500)
            if st.form_submit_button("发布给本轮学生"):
                store.publish(owner, action, announcement)
                st.success("已发布，学生在本轮课堂页刷新即可看到。")
    except ValueError as exc:
        st.warning(str(exc))
    except (OSError, sqlite3.Error):
        st.error("课堂反馈暂时无法读写，请稍后重试。")
