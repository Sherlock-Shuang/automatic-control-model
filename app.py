"""Student workspace for questions, follow-ups, and verifiable textbook references."""

from pathlib import Path
import os
import re
import sqlite3
from uuid import uuid4
import mimetypes
from time import monotonic
from urllib.parse import urlencode

import streamlit as st

from backend.services.course_chat import CourseChatStore
from backend.services.course_answer import NYQUIST_TOPIC, answer_events, answer_text, model_components
from backend.services.course_images import prepare_image, read_question_image
from backend.services.course_sources import (
    course_pdf_length, printed_page_number, read_course_page,
)
from backend.services.course_video import (
    archived_review_segments, simplified,
)
from backend.services import remote_library
from backend.services.provider_errors import provider_error_hint
from frontend.math_rendering import renderable_math
from frontend.course_notebook import render_notebook, render_source_save
from frontend.course_library import render_course_library
from frontend.course_recents import sync_recent_chats
from frontend.theme import apply_theme, render_sidebar, student_header


st.set_page_config(page_title="自动控制原理 · 课程问答", page_icon="📖", layout="wide")
apply_theme(student=True)
store = CourseChatStore()
state = st.session_state



@st.cache_resource
def load_course_environment():
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")


@st.cache_resource
def load_rag_components():
    return model_components()


def queue_question(question, image=None, source=None):
    state.course_pending_since = monotonic()
    state.course_pending_question = question
    state.course_pending_image = image
    state.course_pending_source = source


def submit_input(key):
    value = state.get(key)
    image = state.get("course_draft_image")
    if (value or image) and not state.get("course_image_error"):
        question = (value or "").strip()
        if question or image:
            queue_question(question or "请解释这张题图，并说明解题思路。", image,
                           state.pop("course_draft_source", None))
            clear_draft_image()


def clear_draft_image():
    if state.pop("course_image_is_clip", False):
        state.pop("course_draft_source", None)
    state.pop("course_draft_image", None)
    state.pop("course_image_error", None)
    state.pop("course_image_panel", None)
    state.course_upload_version = state.get("course_upload_version", 0) + 1


def select_question_image(key):
    upload = state.get(key)
    state.pop("course_draft_image", None)
    state.pop("course_image_error", None)
    if state.pop("course_image_is_clip", False):
        state.pop("course_draft_source", None)
    if upload is not None:
        try:
            state.course_draft_image = prepare_image(upload.name, upload.getvalue())
        except ValueError as error:
            state.course_image_error = str(error)


def render_composer(key, placeholder):
    pending = state.get("course_draft_image")
    uploader_key = f"question_photo_{state.get('course_upload_version', 0)}"
    if source := state.get("course_draft_source"):
        location = source.get("location") or source.get("time_range") or f"PDF 第 {source.get('page')} 页"
        with st.expander(f"已引用 · {location}"):
            if source.get("excerpt"):
                st.markdown(renderable_math(simplified(source["excerpt"])))
            st.button("移除引用", key=f"{key}_drop_source", on_click=remove_draft_source)
    entry, attach = st.columns([4.6, 1.35], gap="small", vertical_alignment="center")
    opened = state.get("course_image_panel", False)
    attach.button("收起题图" if opened else "添加题图", key=f"{key}_attach",
                  use_container_width=True, on_click=set_image_panel, args=(not opened,))
    entry.chat_input("围绕引用的资料提问…" if state.get("course_draft_source") else placeholder,
                     key=key, on_submit=submit_input, args=(key,))
    if pending:
        entry.caption(f"已附题图 · {pending['name']}")
    if opened:
        st.file_uploader("选择题图", type=["jpg", "jpeg", "png", "webp"],
                         key=uploader_key, on_change=select_question_image, args=(uploader_key,),
                         help="发送时由配置的视觉模型读取题干、公式和框图。")
        if pending:
            st.image(pending["data"], width=160)
    if pending:
        send, remove = st.columns(2)
        send.button("直接询问这张图", key=f"{key}_send_photo", on_click=submit_input, args=(key,))
        remove.button("移除题图", key=f"{key}_remove_photo", on_click=clear_draft_image)
    if state.get("course_image_error"):
        st.error(state.course_image_error)


def set_image_panel(opened):
    state.course_image_panel = opened


def remove_draft_source():
    state.pop("course_draft_source", None)
    if state.get("course_image_is_clip"):
        clear_draft_image()


def quote_source(source):
    if state.get("course_image_is_clip"):
        clear_draft_image()
    state.course_draft_source = source
    state.course_focus_reader = False
    state.mobile_reader_pane = "课程问答"
    st.toast("已加入输入框，可以接着提问")


def attach_page_clip(image, source):
    clear_draft_image()
    quote_source(source)
    state.course_draft_image = image
    state.course_image_is_clip = True


def start_example(question):
    if not state.messages:
        queue_question(question)


def close_reader():
    state.pop("course_reader", None)
    state.pop("course_reader_page", None)
    state.pop("course_focus_reader", None)
    state.pop("course_reader_tabs", None)
    state.pop("course_reader_active", None)
    state.pop("reader_material_tab", None)


def change_workspace(view):
    state.course_workspace = view


def switch_chat(token=None):
    change_workspace("chat")
    st.query_params.clear()
    clear_draft_image()
    state.pop("course_pending_image", None)
    state.pop("course_pending_source", None)
    state.pop("course_draft_source", None)
    if token:
        st.query_params["chat"] = token
    close_reader()
    state.pop("course_pending_question", None)
    state.pop("course_unsaved", None)
    state.pop("course_loaded", None)
    state.messages = []


def remember_chat(token, messages):
    first = next((m["content"] for m in messages if m["role"] == "user"), None)
    if first:
        recent = state.course_recent
        title = state.get("course_branch_titles", {}).get(token) or recent.get(token, first)
        if title.startswith("笔记 · "):
            title = first
        others = [(k, v) for k, v in recent.items() if k != token]
        state.course_recent = {token: title, **dict(others[:11])}


def restore_chat():
    token = st.query_params.get("chat")
    if state.get("course_loaded") == token:
        return
    close_reader()
    loaded = store.load_chat(token) if token else []
    if loaded is None:
        st.warning("这条对话链接已失效。你可以在下方重新提问。")
        switch_chat()
        return
    state.messages = loaded
    state.course_loaded = token
    if token:
        remember_chat(token, loaded)


def show_source(source):
    change_workspace("chat")
    state.mobile_reader_pane = "查看原文"
    tabs = state.setdefault("course_reader_tabs", {})
    if source.get("kind") == "video":
        tab = "video:" + (source.get("transcript") or source.get("title") or "课堂字幕")
    elif source.get("kind") == "material":
        tab = "material:" + source["material_id"]
    else:
        tab = "book" if source.get("page") else "excerpt"
    if tab not in tabs and len(tabs) >= 5:
        del tabs[next(iter(tabs))]
    tabs[tab] = (source, source.get("page"))
    state.reader_material_tab = tab
    select_reader_tab()


def select_reader_tab():
    state.course_reader_active = state.reader_material_tab
    source, page = state.course_reader_tabs[state.course_reader_active]
    state.course_reader = source
    state.course_reader_page = page


def go_to_course_page(page):
    state.course_reader_page = page
    if tabs := state.get("course_reader_tabs"):
        tabs["book"] = (state.course_reader, page)


def linked_answer(message, turn):
    text = simplified(answer_text(message.get("content", "")))
    token = state.get("course_loaded")
    sources = {source["id"] for source in message.get("sources", [])}

    def replace(match):
        sid = match.group(1)
        if sid not in sources:
            return ""
        if not token:
            return match.group(0)
        params = urlencode({"chat": token, "turn": turn, "source": sid})
        return f"[〔{sid}〕](?{params})"

    return re.sub(r"\[([SVP][1-9]\d*)\](?!\()", replace, text)


def restore_source_link():
    turn = st.query_params.get("turn", "")
    sid = st.query_params.get("source", "")
    if not re.fullmatch(r"[0-9]{1,8}", turn) or not sid:
        return
    index = int(turn)
    if index < len(state.messages):
        source = next((s for s in state.messages[index].get("sources", []) if s["id"] == sid), None)
        if source:
            show_source(source)
    del st.query_params["turn"]
    if "source" in st.query_params:
        del st.query_params["source"]


def render_reader(source):
    try:
        _render_reader(source)
    except remote_library.LibraryUnavailable as error:
        st.warning(str(error))
        st.button("返回对话", key="close_unavailable_reader", on_click=close_reader)


def _render_reader(source):
    with st.container(border=True):
        tabs = state.get("course_reader_tabs", {})
        if len(tabs) > 1:
            def tab_title(key):
                opened, position = tabs[key]
                if key.startswith("video:"):
                    return "字幕 · " + (opened.get("time_range") or opened.get("title", "课堂"))
                if key.startswith("material:"):
                    return opened["title"] + " · " + opened["location"]
                return f"教材 · 第 {position} 页" if position else "教材摘录"

            keys = list(tabs)
            state.reader_material_tab = state.course_reader_active
            st.selectbox("已打开的资料", keys, format_func=tab_title, key="reader_material_tab",
                         on_change=select_reader_tab)
        if source.get("kind") == "material":
            from frontend.teaching_materials import render_material_reader
            render_material_reader(source, show_source, quote_source, close_reader)
            return
        is_video = source.get("kind") == "video"
        heading = "课堂字幕" if is_video else "教材原文"
        st.markdown(f'<h3 class="reader-heading">{heading}</h3>', unsafe_allow_html=True)
        citation = source.get("page")
        page = state.get("course_reader_page", citation)
        at_citation = page == citation
        title = simplified(source.get("title") or source.get("chapter") or "自动控制原理")
        location = source.get("time_range") if is_video else (f"PDF 第 {page} 页" if page else None)
        if not is_video and page and (printed := printed_page_number(page)):
            location += f"（书中第 {printed} 页）"
        st.caption(f"{title} · {location}" if location else str(title))
        save_original = is_video or not page or state.get("reader_view", "PDF 原页") == "PDF 原页"
        tools_row = st.columns(3 if save_original else 2, gap="small")
        focus = state.get("course_focus_reader", False)
        tools_row[0].button("对照问答" if focus else "专注阅读", key="reader_focus",
                            on_click=set_reading_focus, args=(not focus,), use_container_width=True)
        if save_original:
            with tools_row[1]:
                render_source_save(source, page)
        tools_row[-1].button("收起原文", key="close_reader", on_click=close_reader, use_container_width=True)
        if is_video:
            from frontend.course_library import render_transcript_navigation
            if source.get("excerpt"):
                st.markdown(renderable_math(simplified(source["excerpt"])))
                st.button("引用这段字幕", key="reader_quote_video", on_click=quote_source, args=(source,))
            media = remote_library.playable_media(source)
            if media:
                filename, data = media
                mime = mimetypes.guess_type(filename)[0] or ""
                if mime.startswith("audio/") or Path(filename).suffix.lower() in {".m4a", ".aac", ".opus", ".flac"}:
                    st.audio(data, format=mime or "audio/mpeg", start_time=int(source["start_ms"]) // 1000)
                else:
                    st.video(data, format=mime or "video/mp4", start_time=int(source["start_ms"]) // 1000)
            else:
                st.caption("此处已有带时间的字幕，当前设备尚未关联这段视频。")
            render_transcript_navigation(source, show_source)
        elif page:
            mode = st.radio("阅读视图", ["PDF 原页", "文本阅读"], horizontal=True,
                            key="reader_view", label_visibility="collapsed")
            preview, total = (read_course_page(page, source.get("bbox") if at_citation else None)
                              if mode == "PDF 原页" else (None, course_pdf_length()))
            if total:
                prev, back, nxt = st.columns([1, 1.3, 1], gap="small")
                prev.button("上一页", key="reader_prev", disabled=page <= 1, on_click=go_to_course_page,
                            args=(page - 1,), use_container_width=True)
                back.button("回到引用页", key="reader_back", disabled=at_citation, on_click=go_to_course_page,
                            args=(citation,), use_container_width=True)
                nxt.button("下一页", key="reader_next", disabled=page >= total, on_click=go_to_course_page,
                           args=(page + 1,), use_container_width=True)
            if mode == "文本阅读":
                from frontend.reading_passages import render_text_page
                render_text_page(page, quote_source)
            elif preview:
                from frontend.course_clip import render_page_clip
                if not render_page_clip(page, attach_page_clip):
                    st.image(preview, use_column_width=True, caption=f"PDF 第 {page} 页 / 共 {total} 页")
            else:
                st.caption("当前设备无法打开这页教材。")
            if mode == "PDF 原页" and at_citation and source.get("excerpt"):
                with st.expander("引用原文"):
                    st.markdown(renderable_math(simplified(source["excerpt"])))
                    st.button("引用到提问", key="reader_quote_excerpt", on_click=quote_source, args=(source,))
        elif source.get("excerpt"):
            st.markdown(renderable_math(simplified(source["excerpt"])))


def set_reading_focus(enabled):
    state.course_focus_reader = enabled
    if not enabled:
        state.mobile_reader_pane = "课程问答"


def select_mobile_pane():
    state.mobile_reader_pane = state.mobile_reader_choice


def render_review_times(key, record):
    for name, interval in record["recommendations"]:
        st.markdown(f"**约 {interval}**　{name}")
    if record.get("source_label"):
        st.caption(record["source_label"])
    if record.get("segments") and st.checkbox("查看第一段录像的匹配时间", key=f"{key}_segments"):
        st.markdown(f"**{record['filename']}**")
        segments = record["segments"]
        minutes = list(dict.fromkeys(start.split(":")[0] for start, end in segments))
        minute = st.selectbox("按起始分钟浏览", minutes, key=f"{key}_minute",
                              format_func=lambda value: f"{value}:00")
        st.markdown("　".join(f"`{start}–{end}`" for start, end in segments if start.split(":")[0] == minute))
        st.caption(f"共 {len(segments)} 个匹配区间。")


def fork_answer(turn):
    token = state.get("course_loaded")
    try:
        branch = store.fork_chat(token, through_turn=turn // 2 + 1)
    except (KeyError, ValueError, OSError, sqlite3.Error):
        state.course_branch_issue = (token, turn)
        return
    original_question = state.messages[turn - 1]["content"]
    state.setdefault("course_branch_titles", {})[branch] = f"分支 · {original_question}"
    state.pop("course_branch_issue", None)
    switch_chat(branch)
    st.toast("分支已打开，可从这条回答继续提问。")


def render_answer_actions(message, turn):
    from frontend.course_notebook import render_answer_save

    original = state.messages[turn - 1]["content"]
    quote, branch, note = st.columns(3, gap="small")
    token = state.get("course_loaded")
    with quote.popover("引用追问", use_container_width=True):
        # Citation numbers belong to the original turn. New evidence will be numbered anew.
        raw = re.sub(r"\[([SVP][1-9]\d*)\]", "", simplified(answer_text(message["content"])))
        passages = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
        if len(passages) > 1:
            selected = st.selectbox("引用哪一段", range(len(passages)), key=f"quote_passage_{token}_{turn}",
                                    format_func=lambda i: f"第 {i + 1} 段 · {passages[i][:42]}")
            passage = passages[selected]
        else:
            passage = next(iter(passages), "")
        st.markdown(renderable_math(passage))
        with st.form(f"quote_followup_{token}_{turn}", clear_on_submit=True):
            follow_up = st.text_input("针对这段回答，你想问什么？", max_chars=2000)
            if st.form_submit_button("发送追问"):
                if follow_up.strip():
                    block = "\n".join(f"> {line}" for line in passage.splitlines())
                    queue_question(f"{follow_up.strip()}\n\n引用「{original[:140]}」的回答\n\n{block}")
                else:
                    st.caption("先写下想问的问题。")
    unsaved = not token or bool(state.get("course_unsaved"))
    branch.button("从这里分支", key=f"branch_answer_{turn}", use_container_width=True,
                  disabled=unsaved, on_click=fork_answer, args=(turn,),
                  help="保存当前对话后可创建分支。" if unsaved else "复制到这一轮为止的问答，在新对话里继续。")
    with note:
        render_answer_save(message, turn, original)
    if state.get("course_branch_issue") == (token, turn):
        st.warning("分支保存失败，请重试。")


def render_message(message, turn):
    assistant = message["role"] == "assistant"
    with st.chat_message(message["role"], avatar=":material/school:" if assistant else ":material/edit_note:"):
        if assistant:
            st.markdown(f'<span id="course-answer-{turn}"></span>', unsafe_allow_html=True)
        if not assistant and (image := message.get("image")):
            st.image(image["data"], width=280, caption=image["name"])
            if image.get("transcript"):
                with st.expander("查看题图识别内容"):
                    st.markdown(renderable_math(image["transcript"]))
        if not assistant and turn + 1 < len(state.messages):
            attached = state.messages[turn + 1].get("question_source")
            if attached:
                loc = attached.get("location") or attached.get("time_range") or f"PDF 第 {attached.get('page')} 页"
                st.button(f"提问引用 · {loc}", key=f"question_source_{turn}", on_click=show_source, args=(attached,))
        if message.get("content"):
            body = linked_answer(message, turn) if assistant else message["content"]
            st.markdown(renderable_math(body))
        if message.get("error"):
            st.error(message.get("image_error") or "本次回答未完成，请检查模型服务与课程知识库配置后重试。")
            if message.get("error_hint"):
                st.info(message["error_hint"])
            original = state.messages[turn - 1] if turn else {}
            st.button("重新尝试这个问题", key=f"retry_course_{turn}", on_click=queue_question,
                      args=(original.get("content", message.get("question", "")), original.get("image"),
                            message.get("question_source")))
        sources = message.get("sources", [])
        if sources:
            cited = re.findall(r"\[([SVP][1-9]\d*)\]", message.get("content", ""))
            ordered = sorted(sources, key=lambda s: cited.index(s["id"]) if s["id"] in cited else len(cited))
            book = next((s for s in ordered if s.get("page")), None)
            video = next((s for s in ordered if s.get("kind") == "video"), None)
            material = next((s for s in ordered if s.get("kind") == "material"), None)
            main = [s for s in (book, material, video) if s]
            if message.get("extractive"):
                st.caption("本地课程资料摘答")
            for col, source in zip(st.columns(len(main)) if main else [], main):
                label = (f"课件 · {source['location']}" if source.get("kind") == "material"
                         else f"课堂 · {source['time_range']}" if source.get("kind") == "video"
                         else f"教材 · PDF 第 {source['page']} 页")
                col.button(label, key=f"source_{turn}_{source['id']}", on_click=show_source,
                           args=(source,), use_container_width=True)
            others = [s for s in sources if s not in main]
            if others:
                with st.expander("更多课程资料"):
                    for source in others:
                        loc = source.get("location") or source.get("time_range") or (f"PDF 第 {source['page']} 页" if source.get("page") else "教材摘录")
                        title = simplified(source.get("title") or source.get("chapter") or "自动控制原理")
                        label = f"{source['id']} · {title}　{loc}"
                        st.button(label, key=f"source_{turn}_{source['id']}", on_click=show_source,
                                  args=(source,), use_container_width=True)
        if assistant and NYQUIST_TOPIC.search(message.get("content", "")) and (record := archived_review_segments()):
            with st.expander("奈奎斯特稳定判据 · 复习录像", expanded=bool(message.get("show_review_times"))):
                render_review_times(f"turn_{turn}_review", record)
        if assistant and message.get("content") and not message.get("error"):
            render_answer_actions(message, turn)


def answer_question(question, previous, placeholder, *, image_context=None, attached_source=None):
    load_course_environment()
    text, last_paint = "", 0
    for event in answer_events(question, previous, reader=state.get("course_reader"), page=state.get("course_reader_page"),
                               image_context=image_context, attached_source=attached_source, components=load_rag_components):
        if event["type"] == "status":
            placeholder.caption(event["text"])
        elif event["type"] == "delta":
            text += event["text"]
            now = monotonic()
            if now - last_paint >= 0.05:
                placeholder.markdown(renderable_math(simplified(answer_text(text))))
                last_paint = now
        else:
            answer = event["answer"]
            if answer["content"]:
                placeholder.markdown(renderable_math(answer["content"]))
            return answer


def answer_with_image(question, image, previous, placeholder, *, attached_source=None):
    load_course_environment()
    if not image.get("transcript"):
        issue = {"role": "assistant", "content": "", "sources": [], "question": question, "error": True}
        if os.getenv("COURSE_ANSWER_MODE", "").lower() == "local":
            return {**issue, "image_error": "当前为本地摘答模式。可输入题干继续提问，或切换到模型模式后重试识图。"}
        try:
            image["transcript"] = read_question_image(image, question)
        except Exception as error:
            return {**issue, "image_error": "这次题图识别未完成。可以重试，或把图里的题干发成文字。",
                    "error_hint": provider_error_hint(error) or "请检查视觉模型 VISION_MODEL 和模型服务配置。"}
    placeholder.caption("已读取题图，正在查阅课程资料…")
    return answer_question(question, previous, placeholder, image_context=image["transcript"],
                           attached_source=attached_source)


def save_course_turn(question, image, answer):
    token = state.get("course_loaded")
    user_turn = {"role": "user", "content": question}
    if image:
        user_turn["image"] = image
    turns = [*state.get("course_unsaved", []), (user_turn, answer)]
    try:
        if not token:
            token = store.create_chat()
        store.append_turns(token, turns)
        state.pop("course_unsaved", None)
        state.course_loaded = token
        st.query_params["chat"] = token
    except (OSError, sqlite3.Error, KeyError):
        state.course_unsaved = turns
    state.messages.extend([user_turn, answer])
    if state.get("course_loaded"):
        if not state.get("course_unsaved"):
            try:
                state.messages = store.load_chat(token) or state.messages
            except (OSError, sqlite3.Error):
                st.caption("回答已保存，重新打开链接可查看完整记录。")
        remember_chat(state.course_loaded, state.messages)


state.setdefault("course_recent", {})
state.setdefault("messages", [])
try:
    restore_chat()
except (OSError, sqlite3.Error):
    st.error("无法读取本机对话记录，请检查项目 output 目录。")
    st.stop()
restore_source_link()
if not state.get("course_pending_question"):
    sync_recent_chats()
view = state.get("course_workspace", "chat")
landing = not (state.messages or state.get("course_reader") or state.get("course_pending_question"))
render_sidebar(mode="chat")
with st.sidebar:
    st.button("新建对话", key="new_chat", on_click=switch_chat, use_container_width=True)
    st.markdown('<span class="rail-section">课程空间</span>', unsafe_allow_html=True)
    for target, icon, label in (("chat", "forum", "课程问答"), ("library", "library_books", "课程资料"),
                                ("notes", "bookmarks", "学习笔记"), ("feedback", "forum", "课堂反馈")):
        st.button(f":material/{icon}:　{label}", key=f"nav_{target}",
                  type="primary" if view == target else "secondary", on_click=change_workspace,
                  args=(target,), use_container_width=True)
    if state.course_recent or state.messages:
        from frontend.course_history import render_course_history
        render_course_history(state.course_recent, state.get("course_loaded"), state.messages, switch_chat)

student_header(view, landing, state.get("course_reader"), state.get("course_focus_reader"))
if view == "library":
    load_course_environment()
    try:
        render_course_library(show_source)
    except remote_library.LibraryUnavailable as error:
        st.warning(str(error))
    if record := archived_review_segments():
        with st.expander("复习录像时间索引"):
            st.markdown("**奈奎斯特稳定判据**")
            render_review_times("library_review", record)
    st.stop()
if view == "notes":
    render_notebook(show_source)
    st.stop()
if view == "feedback":
    from frontend.classroom_feedback import render_student_feedback
    load_course_environment()
    render_student_feedback(state.get("course_reader"), state.get("course_reader_page"), state.messages)
    st.stop()

reader = state.get("course_reader")
if reader and state.get("course_focus_reader"):
    render_reader(reader)
    st.stop()
if reader:
    mobile = state.get("mobile_reader_pane", "查看原文")
    pane_name = "source" if mobile == "查看原文" else "chat"
    st.markdown(f'<span class="mobile-pane-marker mobile-show-{pane_name}"></span>', unsafe_allow_html=True)
    state.mobile_reader_choice = mobile
    st.radio("当前面板", ["查看原文", "课程问答"], horizontal=True,
             key="mobile_reader_choice", on_change=select_mobile_pane, label_visibility="collapsed")
pane, body = st.columns([1.14, 1], gap="large") if reader else (None, st.container())
if reader:
    with pane:
        render_reader(reader)

examples = [
    ("理解闭环极点", "为什么连续系统的闭环极点都在左半平面时渐近稳定？"),
    ("弄懂闭环反馈", "什么是闭环控制？反馈起什么作用？"),
    ("推导传递函数", "单位负反馈系统的闭环传递函数是怎么推出来的？"),
]
with body:
    for index, message in enumerate(state.messages):
        render_message(message, index)
    question = state.get("course_pending_question")
    if question:
        start = state.get("course_pending_since", monotonic())
        image = state.get("course_pending_image")
        attached = state.get("course_pending_source")
        with st.chat_message("user", avatar=":material/edit_note:"):
            if image:
                st.image(image["data"], width=280)
            st.markdown(renderable_math(question))
        with st.chat_message("assistant", avatar=":material/school:"):
            preview = st.empty()
            preview.caption("正在读取题图…" if image else "正在查阅课程资料…")
            if image:
                answer = answer_with_image(question, image, state.messages, preview, attached_source=attached)
            else:
                answer = answer_question(question, state.messages, preview, attached_source=attached)
        if attached:
            answer["question_source"] = attached
        mode = "model"
        if answer.get("teacher_guide"):
            mode = "teacher"
        elif answer.get("guide"):
            mode = "guide"
        elif answer.get("calculated"):
            mode = "calculated"
        elif os.getenv("COURSE_ANSWER_MODE", "").lower() == "local":
            mode = "local"
        elif answer.get("extractive"):
            mode = "fallback"
        answer["measurement"] = {"id": uuid4().hex, "elapsed_ms": round((monotonic()-start)*1000, 1),
                                 "mode": mode, "status": "error" if answer.get("error") else "ok"}
        if mode == "model" and answer.get("model_route"):
            answer["measurement"]["model_route"] = answer["model_route"]
        save_course_turn(question, image, answer)
        for field in ("course_pending_question", "course_pending_image", "course_pending_source", "course_pending_since"):
            state.pop(field, None)
        st.rerun()
    if state.get("course_unsaved"):
        st.warning("本机历史写入失败。未保存的问答仍在当前页面，下次提问时将重试保存。")
    if not state.messages:
        if reader:
            st.markdown("### 对着原文提问")
        render_composer("ask_initial", "输入概念、公式，或某一步推导…")
        if reader and not state.get("course_draft_source"):
            question = ("这段课讲了什么？" if reader.get("kind") == "video" else "这页主要讲什么？")
            st.button(question, key="ask_open_material", on_click=queue_question, args=(question,))
        elif not reader:
            for i, (col, (label, example)) in enumerate(zip(st.columns(len(examples)), examples), 1):
                col.button(label, key=f"starter_{i:02d}", on_click=start_example, args=(example,),
                           help=example, use_container_width=True)

    else:
        render_composer("ask_next", "继续追问，或提出一个新问题…")
