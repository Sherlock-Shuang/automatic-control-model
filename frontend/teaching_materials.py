"""Publish classroom files and open their actual cited slide or page."""
import sqlite3
from zipfile import BadZipFile

import streamlit as st
from backend.services import course_materials as files
from backend.services import material_retrieval as search
from backend.services import remote_library
from backend.services.course_images import prepare_image, read_question_image
from backend.services.course_video import save_transcript
from frontend.math_rendering import renderable_math


def _read_figure(data):
    return read_question_image(prepare_image("课堂课件.png", data),
                               "转写课程资料上的文字、公式和图中已标出的关系，保留公式编号。")


def render_material_admin():
    st.markdown("### 发布课程资料")
    slides, audio, subtitles = st.tabs(["课件与讲义", "课堂录音", "已有字幕"])
    with slides:
        upload = st.file_uploader("选择课件或讲义", type=["pptx", "pdf", "md", "txt"],
                                  help="按幻灯片、PDF 页或讲义段落保留出处。单份最大 50 MB。")
        ocr = st.checkbox("用视觉模型识读图片和扫描页", help="识读时会将相关页图发送给配置的视觉服务。")
        if st.button("发布到课程资料", type="primary", disabled=upload is None):
            try:
                with st.spinner("正在按页解析课件…"):
                    _, pages = files.publish(upload.name, upload.getvalue(), _read_figure if ocr else None)
                st.success(f"已发布 {len(pages)} 页或段，学生现在可以打开原件、检索文字。")
                blank = sum(not p.strip() for p in pages)
                if blank:
                    st.warning(f"有 {blank} 页没有可检索文字。可启用图像识读后重新发布，或上传带文字的 PDF。")
            except (OSError, ValueError, RuntimeError, KeyError, BadZipFile, sqlite3.Error) as exc:
                st.error(f"课件未发布。{exc}")
            except Exception:
                st.error("解析未完成，请检查文件格式及视觉模型配置后重试。")
    with audio:
        from frontend.course_audio_import import render_audio_import
        render_audio_import()
    with subtitles:
        upload = st.file_uploader("导入带时间戳的字幕", type=["srt","vtt","md","json"], key="course_subtitle_file")
        if st.button("导入字幕", disabled=upload is None):
            try:
                st.success(f"已收录 {save_transcript(upload.name, upload.getvalue())} 段字幕。")
            except (ValueError, OSError) as exc:
                st.error(str(exc))
    st.markdown("### 课程知识库")
    rows = files.catalog()
    if rows:
        st.table([{"已发布资料": r[1], "页 / 段": r[3]} for r in rows])
    st.caption(f"课件和课堂转写已建立 {search.index_count():,} 个语义索引片段。上传后可直接搜原词，更新索引后也可按意思检索。")
    if st.button("更新课件与录音语义索引"):
        bar = st.progress(0)
        try:
            count, changed = search.build_index(lambda done, total: bar.progress(done / total))
            st.success(f"索引已就绪，共 {count:,} 段，本次更新 {changed:,} 段。")
        except Exception:
            st.error("索引未更新，请检查本地嵌入模型及资料目录。")
        finally:
            bar.empty()


def browse_materials(query, on_open):
    rows = remote_library.catalog()
    if not rows:
        st.info("老师发布的课件和补充讲义会出现在这里。")
        return
    if query.strip():
        matches = remote_library.search_materials(query, limit=40, semantic=False)
        if not matches:
            st.info("课件中没有找到匹配片段。")
        for i, source in enumerate(matches):
            st.button(f"{source['title']} · {source['location']}", key=f"course_asset_match_{i}",
                      on_click=on_open, args=(source,))
            st.caption(source["excerpt"][:180])
        return
    documents = {r[0]: r for r in rows}
    selected = st.selectbox("选择课件", list(documents), format_func=lambda k: documents[k][1])
    row = documents[selected]
    unit = st.number_input("页或段", min_value=1, max_value=row[3], value=1, key="unit_"+selected)
    source = remote_library.unit_source(selected, unit)
    st.button("打开课件", on_click=on_open, args=(source,))


def render_material_reader(source, on_open, on_quote, close):
    key, unit = source["material_id"], source["unit"]
    record = remote_library.original(key)
    st.markdown('<h3 class="reader-heading">课程课件</h3>', unsafe_allow_html=True)
    st.caption(f"{source['title']} · {source['location']}")
    page = remote_library.unit_source(key, unit)
    if not record or not page:
        st.info("课程资料库缺少该版课件。已保存的引用仍可查看。")
        st.markdown(renderable_math(source.get("excerpt", "")))
        st.button("收起原文", key="close_reader", on_click=close)
        return
    from frontend.course_notebook import render_source_save
    prev, quote, nxt = st.columns(3)
    previous = remote_library.unit_source(key, unit-1)
    following = remote_library.unit_source(key, unit+1)
    prev.button("上一页", key="asset_prev", disabled=not previous, on_click=on_open, args=(previous,))
    quote.button("引用此处", disabled=not source.get("excerpt"), on_click=on_quote, args=(source,))
    nxt.button("下一页", key="asset_next", disabled=not following, on_click=on_open, args=(following,))
    if page["excerpt"]:
        st.markdown(renderable_math(page["excerpt"]))
    for picture in files.illustrations(record[1], record[2], unit):
        st.image(picture, use_column_width=True)
    render_source_save(source)
    st.download_button("下载原课件", record[2], file_name=record[0])
    st.button("收起原文", key="close_reader", on_click=close)
