"""Read and quote full OCR paragraphs and equations from the open textbook page."""
import streamlit as st

from backend.services.course_sources import course_page_passages
from frontend.course_notebook import save_source_note
from frontend.math_rendering import renderable_math


def _display_formula(text):
    return (text.startswith("$$") and text.endswith("$$")) or (text.startswith(r"\[") and text.endswith(r"\]"))


def render_text_page(page, on_quote):
    passages = course_page_passages(page)
    if not passages:
        st.caption("这一页还没有可读的转写文字，可以切回 PDF 查看。")
        return

    def label(index):
        excerpt = " ".join(passages[index]["excerpt"].split())
        if _display_formula(excerpt):
            excerpt = "公式 · " + excerpt[2:-2].strip()
        return f"第 {index + 1} 段　{excerpt[:42]}{'…' if len(excerpt) > 42 else ''}"

    chosen = st.selectbox("选择段落或公式", range(len(passages)), index=None,
                          placeholder="选择本页内容", format_func=label, key=f"reader_text_passage_{page}")
    selected = passages[chosen] if chosen is not None else None
    quote, note = st.columns(2, gap="small")
    quote.button("引用公式" if selected and _display_formula(selected["excerpt"]) else "引用这段",
                 key="reader_quote_passage", use_container_width=True, disabled=selected is None,
                 on_click=on_quote, args=(selected,))
    note.button("存为笔记", key="reader_note_passage", use_container_width=True, disabled=selected is None,
                on_click=save_source_note, args=(selected,))
    texts = [renderable_math(p["excerpt"]) for p in passages]
    if chosen is None:
        st.markdown("\n\n".join(texts))
        return
    if chosen:
        st.markdown("\n\n".join(texts[:chosen]))
    with st.container(border=True):
        st.caption(f"已选第 {chosen + 1} 段")
        st.markdown(texts[chosen])
    if chosen + 1 < len(texts):
        st.markdown("\n\n".join(texts[chosen + 1:]))
