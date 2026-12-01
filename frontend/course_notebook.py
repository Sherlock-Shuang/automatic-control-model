"""Student notebook controls for the course reader and chat."""

import sqlite3
from urllib.parse import urlencode

import streamlit as st

from backend.services.course_notebook import CourseNotebook, answer_note, export_markdown, source_location, source_note
from backend.services.course_video import simplified
from frontend.math_rendering import renderable_math


def _save(make_draft, *args):
    notebook = CourseNotebook()
    state = st.session_state
    try:
        draft = make_draft(*args)
        token = state.get("course_loaded")
        if not token:
            token = notebook.create_chat()
        created = notebook.save(token, draft)
        if not state.get("course_loaded"):
            state.course_loaded = token
            st.query_params["chat"] = token
            recent = state.get("course_recent", {})
            state.course_recent = {token: f"笔记 · {draft.title}", **dict(list(recent.items())[:11])}
        st.toast("已存入学习笔记" if created else "已经存过这条笔记")
    except (KeyError, ValueError, OSError, sqlite3.Error):
        st.error("这条笔记保存失败，请再试一次。")


def save_source_note(source, page=None):
    _save(source_note, source, page)


def render_source_save(source, page=None):
    st.button("收藏片段" if source.get("kind") == "video" else "收藏到笔记", key="notebook_save_source",
              on_click=save_source_note, args=(source, page), use_container_width=True)


def render_answer_save(message, turn, question):
    st.button("存为笔记", key=f"notebook_save_answer_{turn}", on_click=_save,
              args=(answer_note, message, turn, question), disabled=bool(st.session_state.get("course_unsaved")),
              help="保存回答和其中的课程资料", use_container_width=True)


def _update_note(notebook, token, note_id, prefix):
    try:
        ok = notebook.update(token, note_id, st.session_state[prefix + "_title"],
                             st.session_state[prefix + "_comment"])
        if ok:
            st.toast("修改已保存")
        else:
            st.warning("这条笔记已被删除。")
    except ValueError as error:
        st.warning(str(error))
    except (OSError, sqlite3.Error):
        st.error("修改保存失败，请再试一次。")


def _remove_note(notebook, token, note_id):
    try:
        if notebook.remove(token, note_id):
            st.toast("笔记已删除")
    except (OSError, sqlite3.Error):
        st.error("删除失败，请再试一次。")


def _render_note(notebook, token, note, show_source):
    prefix = f"notebook_{note['id']}"
    location = "助教回答" if note["kind"] == "answer" else source_location(note["sources"][0])
    with st.expander(f"{location}　·　{note['title']}"):
        if note["comment"]:
            st.markdown(renderable_math(note["comment"]))
        if note["excerpt"]:
            st.caption("回答摘录" if note["kind"] == "answer" else "原文摘录")
            st.markdown(renderable_math(note["excerpt"]))
        if note["kind"] == "answer":
            link = "?" + urlencode({"chat": token}) + f"#course-answer-{note['turn']}"
            st.markdown(f"[回到这条回答]({link})")
        for index, source in enumerate(note["sources"]):
            label = "打开" + source_location(source)
            title = simplified(source.get("title") or source.get("chapter") or "")
            if source.get("id") and note["kind"] == "answer":
                label += f"　[{source['id']}]"
            st.button(label, key=f"{prefix}_open_{index}", help=title or None, on_click=show_source, args=(source,))
        with st.form(prefix + "_edit"):
            st.text_input("笔记标题", value=note["title"], key=prefix + "_title", max_chars=160)
            st.text_area("我的想法", value=note["comment"], key=prefix + "_comment",
                         placeholder="记下自己的理解，或下次想问的问题")
            st.form_submit_button("保存修改", on_click=_update_note, args=(notebook, token, note["id"], prefix))
        st.button("删除笔记", key=prefix + "_remove", on_click=_remove_note, args=(notebook, token, note["id"]))


def render_notebook(show_source):
    """Only offer chats whose private link is already present in this browser session."""
    st.subheader("学习笔记")
    notebook = CourseNotebook()
    titles = dict(st.session_state.get("course_recent", {}))
    current = st.session_state.get("course_loaded")
    if current:
        titles = {current: titles.get(current, "当前对话"), **titles}
    try:
        groups = {token: notes for token in titles if (notes := notebook.notes(token))}
    except (OSError, sqlite3.Error):
        st.error("笔记暂时无法读取，请稍后重试。")
        return
    if not groups:
        st.caption("读教材、看课堂字幕时可以收藏片段，也可以把一条助教回答存到这里。")
        return
    scope = None
    if len(groups) > 1:
        scope = st.selectbox("筛选对话", [None, *groups],
                             format_func=lambda token: titles.get(token, "本次浏览的全部对话"),
                             key="notebook_filter")
    visible = {scope: groups[scope]} if scope else groups
    selection = [note for notes in visible.values() for note in notes]
    st.download_button("导出 Markdown", data=export_markdown(selection),
                       file_name="自动控制原理-学习笔记.md", mime="text/markdown", key="notebook_export")
    for token, notes in visible.items():
        st.caption(f"{titles[token]} · {len(notes)} 条")
        for note in notes:
            _render_note(notebook, token, note, show_source)
