"""Shared navigation and typography for the local course workspaces."""

from html import escape
import os
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import streamlit as st


def fixed_course_link(role, token):
    """Link through the configured course entry even if the runtime hostname changes."""
    if not token:
        return None
    try:
        origin = urlsplit(os.getenv("COURSE_ENTRY_ORIGIN", "").strip())
        if (origin.scheme not in ("https", "http") or not origin.hostname or origin.username is not None
                or origin.password is not None or origin.path not in ("", "/") or origin.query or origin.fragment):
            return None
    except ValueError:
        return None
    key = {"student": "chat", "teacher": "feedback_manage"}[role]
    return f"{origin.scheme}://{origin.netloc}/{role}?" + urlencode({key: token})


def apply_theme(student=False):
    css = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")
    workspace_css = "student.css" if student else "teacher.css"
    css += Path(__file__).with_name(workspace_css).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_sidebar(mode="teacher"):
    with st.sidebar:
        role = "教师工作台" if mode == "teacher" else "学生工作区"
        st.markdown('<div class="course-brand"><span class="book-mark" aria-hidden="true">∫</span>'
                    f'<div><strong>自动控制原理</strong><small>{role}</small></div></div>',
                    unsafe_allow_html=True)


def student_header(view, landing, reader, focus):
    name = {"chat": "课程问答", "library": "课程资料", "notes": "学习笔记", "feedback": "课堂反馈"}[view]
    layout = "split" if view == "chat" and reader and not focus else "single"
    st.markdown(f'<div class="desk-trail {layout}"><span>自动控制原理</span><i> / </i>'
                f'<strong>{name}</strong></div>', unsafe_allow_html=True)
    if view == "chat" and landing:
        st.markdown('<header class="desk-welcome"><h1>今天想弄懂什么？</h1>'
                    '<p>可以直接提问，也可以发一道题。点回答里的引用，就能翻到教材或找到课堂原话。</p>'
                    '</header>', unsafe_allow_html=True)
    elif view != "notes":
        heading = "阅读与问答" if layout == "split" else ("专注阅读" if view == "chat" and focus else name)
        st.markdown(f'<header class="desk-heading"><h1>{heading}</h1></header>', unsafe_allow_html=True)


def render_hero(mode="teacher"):
    if mode == "welcome":
        st.markdown('<header class="course-welcome"><h1><span aria-hidden="true">∫</span>今天想弄懂什么？</h1></header>',
                    unsafe_allow_html=True)
        return
    title = "课程问答" if mode == "chat" else "作业评阅"
    st.markdown(f'<header class="workspace-head {mode}"><h1>{title}</h1></header>', unsafe_allow_html=True)


def section_heading(number, title, description):
    st.markdown(f'<div class="section-heading"><h2>{escape(title)}</h2>'
                f'<p>{escape(description)}</p></div>', unsafe_allow_html=True)


def empty_state(title, description, symbol=""):
    st.markdown(f'<div class="empty-state"><h3>{escape(title)}</h3>'
                f'<p>{escape(description)}</p></div>', unsafe_allow_html=True)


def note_card(kicker, title, description):
    st.markdown(f'<aside class="note-card"><strong>{escape(title)}</strong>'
                f'<p>{escape(description)}</p></aside>', unsafe_allow_html=True)
