"""Student course materials. Every open action points to the indexed original."""

from hashlib import sha256

import streamlit as st

from backend.services.course_sources import (
    course_outline, course_pdf_length, printed_page_number, search_course_pages,
)
from backend.services.course_video import simplified
from backend.services.remote_library import adjacent_video_sources, course_recordings, enabled as remote_enabled


def _token(value):
    return sha256(value.encode()).hexdigest()[:12]


def _select(label, options, identity, format_func=str, **kwargs):
    """Remember the last location when leaving the library to read and coming back."""
    key = f"library_{identity}"
    saved = st.session_state.get("course_library_choices", {}).get(identity)
    index = options.index(saved) if saved in options else 0

    def remember():
        st.session_state.setdefault("course_library_choices", {})[identity] = st.session_state[key]

    return st.selectbox(label, options, index=index, format_func=format_func, key=key,
                        on_change=remember, **kwargs)


def _page_slice(rows, identity, range_label=None):
    size = 8
    if len(rows) <= size:
        return rows
    pages = list(range((len(rows) + size - 1) // size))

    def label(page):
        start = page * size
        end = min(start + size, len(rows))
        return range_label(rows[start], rows[end - 1]) if range_label else f"第 {start + 1}–{end} 项"

    page = _select("显示范围", pages, identity, format_func=label)
    return rows[size * page:size * (page + 1)]


def _book_entry(item):
    return {"id": "S1", "title": "自动控制原理", "page": item["page"],
            "bbox": item["bbox"], "excerpt": item["label"]}


def _book_location(page):
    printed = printed_page_number(page)
    return f"书中第 {printed} 页 · PDF 第 {page} 页" if printed else f"PDF 第 {page} 页"


def _browse_book(on_open, total):
    chapters = course_outline()
    if chapters:
        label, entry = st.columns([4, 1.5], vertical_alignment="bottom")
        with label:
            chosen = _select("教材目录", list(range(len(chapters))), "chapter",
                             lambda i: chapters[i]["label"])
        chapter = chapters[chosen]
        entry.button("阅读章首" if chapter["sections"] else "打开原文", key="library_chapter_open",
                     on_click=on_open, args=(_book_entry(chapter),), use_container_width=True)
        if chapter["sections"]:
            rows = _page_slice(chapter["sections"], f"outline_{chosen}",
                               lambda a, b: f'{a["label"].split()[0]} – {b["label"].split()[0]}')
            for i, section in enumerate(rows):
                row_label = f'{section["label"]}　·　PDF 第 {section["page"]} 页'
                st.button(row_label, key=f"library_section_{i}", on_click=on_open,
                          args=(_book_entry(section),), use_container_width=True)
    if total:
        col, jump = st.columns([4, 1.5], vertical_alignment="bottom")
        page = col.number_input(f"跳到 PDF 页（共 {total} 页）", min_value=1, max_value=total,
                                value=1, step=1, key="library_page_number")
        jump.button("跳转", key="library_page_open", on_click=on_open,
                    args=({"id": "S1", "title": "自动控制原理", "page": page},), use_container_width=True)
    if not total and not chapters:
        st.info("当前课程还没有可浏览的教材。")


def _browse_recordings(on_open, recordings):
    if not recordings:
        st.info("当前课程还没有带时间的课堂转写。")
        return
    names = {record.name: record for record in recordings}
    name = _select("选择课堂录像", list(names), "recording", lambda name: names[name].title)
    recording = names[name]
    st.caption(f"{len(recording.cues):,} 条课堂字幕")
    rows = _page_slice(recording.cues, "time_" + _token(name),
                       lambda a, b: recording.source(a)["time_range"].split("–")[0]
                       + " – " + recording.source(b)["time_range"].split("–")[-1])
    for i, cue in enumerate(rows):
        source = {"id": "V1", **recording.source(cue)}
        time, excerpt = st.columns([1.55, 4], vertical_alignment="center")
        time.button(source["time_range"], key=f"library_cue_{i}", on_click=on_open,
                    args=(source,), use_container_width=True)
        excerpt.write(cue.text)


def _search_results(query, scope, recordings, on_open):
    if scope == "教材":
        sources = search_course_pages(query)
        count = f"{len(sources)} 页教材"
    else:
        term = query.casefold()
        sources = [{"id": "V1", **record.source(cue)} for record in recordings
                   for cue in record.cues if term in cue.text.casefold()]
        count = f"{len(sources)} 条课堂字幕"
    if not sources:
        st.info(f"在{scope}中没有找到“{query}”。可以换一个关键词。")
        return
    st.caption(f"“{query}” 出现在 {count}中")
    # Keep just the active result page in preferences, independent of past search terms.
    for i, source in enumerate(_page_slice(sources, "results_" + scope)):
        if source.get("kind") == "video":
            location = f'{source["title"]}　·　{source["time_range"]}'
        else:
            location = _book_location(source["page"])
        st.button(location, key=f"library_match_{i}", on_click=on_open, args=(source,),
                  use_container_width=True)
        st.caption(source["excerpt"])


def render_course_library(on_open):
    """Render the materials area. on_open receives a source compatible with the reader."""
    total = course_pdf_length()
    summary = st.empty()

    def remember_query():
        st.session_state["course_library_search"] = st.session_state.library_query
        choices = st.session_state.get("course_library_choices", {})
        for scope in ("教材", "课堂转写"):
            identity = "results_" + scope
            choices.pop(identity, None)
            st.session_state.pop("library_" + identity, None)

    query = st.text_input("搜索课程资料", value=st.session_state.get("course_library_search", ""),
                          placeholder="搜索概念、公式或课堂原话", key="library_query", on_change=remember_query,
                          max_chars=180, label_visibility="collapsed")
    scopes = ["教材", "课堂转写", "课件与讲义"]
    scope = st.radio("资料类型", scopes, index=scopes.index(st.session_state.get("course_library_scope", scopes[0])),
                     horizontal=True, key="library_scope", label_visibility="collapsed")
    st.session_state["course_library_scope"] = scope
    # A remote textbook or slide view doesn't need to download every spoken line.
    recordings = course_recordings() if scope == "课堂转写" or not remote_enabled() else None
    parts = ["《自动控制原理》"]
    if total:
        parts.append(f"教材 {total} 页")
    if recordings is not None:
        parts.append(f"课堂转写 {len(recordings)} 份")
    summary.caption("　·　".join(parts))
    if scope == "课件与讲义":
        from frontend.teaching_materials import browse_materials
        browse_materials(query, on_open)
    elif query.strip():
        _search_results(simplified(query.strip()), scope, recordings, on_open)
    elif scope == "教材":
        _browse_book(on_open, total)
    else:
        _browse_recordings(on_open, recordings)


def render_transcript_navigation(source, on_open):
    previous, following = adjacent_video_sources(source)
    if previous or following:
        left, right = st.columns(2)
        left.button("上一句", key="reader_prev_cue", disabled=previous is None, on_click=on_open,
                    args=(previous,), use_container_width=True)
        right.button("下一句", key="reader_next_cue", disabled=following is None, on_click=on_open,
                     args=(following,), use_container_width=True)
