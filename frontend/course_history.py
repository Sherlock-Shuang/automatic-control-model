"""Find earlier course questions and export a conversation as a readable study record."""

from contextlib import closing
from dataclasses import dataclass
import re
import json
import sqlite3
from urllib.parse import urlencode

import streamlit as st

from backend.services.course_chat import CourseChatStore
from backend.services.course_notebook import source_location
from backend.services.course_video import simplified
from frontend.math_rendering import renderable_math
from frontend.theme import fixed_course_link


@dataclass(frozen=True)
class HistoryHit:
    excerpt: str
    turn: int


def search_history(recent, current_token, messages, query, store=None):
    """Read text only, from the supplied private chats. The newest match is the preview."""
    query = simplified(" ".join(query.split()))
    if not query:
        return {}
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    results = {}

    def find(token, speaker, text, turn):
        text = " ".join(simplified(text).split())
        match = pattern.search(text)
        if not match:
            return
        left, right = max(0, match.start() - 20), min(len(text), match.end() + 34)
        preview = ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")
        results.setdefault(token, []).append(HistoryHit(f"{speaker} · {preview}", turn))

    store = store or CourseChatStore()
    other_chats = {key: token for token in recent if token != current_token and (key := store._key(token))}
    if other_chats and store.database.is_file():
        slots = ",".join("?" for _ in other_chats)
        with closing(store._connect()) as db:
            rows = db.execute(
                "SELECT chat_id,question,json_extract(answer,'$.content') "
                f"FROM turns WHERE chat_id IN ({slots}) ORDER BY chat_id,sequence", tuple(other_chats)
            )
            offsets = {}
            for key, question, answer in rows:
                turn = offsets.get(key, 1)
                find(other_chats[key], "提问", question, turn)
                find(other_chats[key], "回答", answer or "", turn)
                offsets[key] = turn + 2
    if current_token:
        for index, message in enumerate(messages):
            student = message.get("role") == "user"
            find(current_token, "提问" if student else "回答", message.get("content") or "",
                 index + 1 if student else index)
    return results


def redact_private_links(text):
    return re.sub(r"([?&](?:amp;)?(?:chat|feedback_manage)=)[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])",
                  r"\1…", text)


def conversation_markdown(messages):
    lines = ["# 自动控制原理 · 课程问答"]
    for message in messages:
        student = message.get("role") == "user"
        lines += ["", "## 学生提问" if student else "## 助教回答", "",
                  renderable_math(simplified(message.get("content") or ""))]
        if student and (image := message.get("image")):
            lines.extend(["", "题图：" + image.get("name", "随题图片")])
            if image.get("transcript"):
                lines.extend(["", renderable_math(simplified(image["transcript"]))])
        if message.get("error"):
            lines.extend(["", "本次回答未完成。"])
        if sources := message.get("sources"):
            lines.extend(["", "### 参考资料", ""])
            for source in sources:
                title = simplified(source.get("title") or source.get("chapter") or "自动控制原理")
                label = f"[{source['id']}] " if source.get("id") else ""
                lines.append(f"- {label}{title} · {source_location(source)}")
    return redact_private_links("\n".join(lines).rstrip() + "\n")


def render_course_history(recent, current_token, messages, on_switch):
    titles = dict(recent)
    if current_token and current_token not in titles:
        titles[current_token] = next((m["content"] for m in messages if m.get("role") == "user"), "当前对话")
    if titles:
        st.caption("最近对话")
        with st.expander("搜索历史对话"):
            query = st.text_input("搜索提问或回答", placeholder="例如：相位裕度", key="course_history_search",
                                  max_chars=120)
            if recent:
                from frontend.course_recents import clear_recent_chats
                st.button("清除本设备记录", help="移除最近对话入口，保留对话和笔记。", key="device_history_clear",
                          on_click=clear_recent_chats)
        results = None
        if query.strip():
            try:
                results = search_history(titles, current_token, messages, query)
            except (OSError, sqlite3.Error):
                st.warning("部分历史对话暂时无法读取。")
                results = search_history({}, current_token, messages, query)
            if not results:
                st.caption("最近对话中没有找到这个关键词。")
        for token, title in titles.items():
            if results is not None and token not in results:
                continue
            st.button(title[:26], key=f"recent_{token}", on_click=on_switch, args=(token,),
                      disabled=token == current_token, use_container_width=True)
            if results is not None:
                hits = results[token]
                if len(hits) == 1:
                    hit = hits[0]
                    st.caption(hit.excerpt)
                else:
                    hit = st.selectbox(f"{len(hits)} 条匹配", list(reversed(hits)),
                                       format_func=lambda h: f"第 {h.turn // 2 + 1} 轮 · {h.excerpt}",
                                       key=f"history_hit_{token}")
                link = "?" + urlencode({"chat": token}) + f"#course-answer-{hit.turn}"
                st.markdown(f"[查看匹配问答]({link})")
        if link := fixed_course_link("student", current_token):
            with st.expander("保存这条对话的链接"):
                st.caption("复制链接，下次打开可继续这次讨论。")
                st.code(link, language=None)
        else:
            st.caption("收藏对话链接后，可以继续这次讨论。")
    if messages:
        st.download_button("导出当前对话", data=conversation_markdown(messages), mime="text/markdown",
                           file_name="自动控制原理-课程问答.md", key="course_history_export",
                           use_container_width=True)
        samples = []
        for i, answer in enumerate(messages):
            measurement = answer.get("measurement")
            if not measurement or not i or messages[i - 1].get("role") != "user":
                continue
            fields = {"id", "kind", "title", "chapter", "excerpt", "location", "page", "unit", "time_range"}
            sources = [{k: v for k, v in src.items() if k in fields} for src in answer.get("sources", [])]
            samples.append({**measurement, "question": messages[i - 1]["content"], "answer": answer["content"],
                            "sources": sources[:3], "answer_sources": sources})
        if samples:
            with st.expander("供老师评测"):
                st.caption("文件含所选提问、回答、出处与用时。分享前请核对文字中的个人信息。")
                selected = st.multiselect("选择测试题", list(range(len(samples))),
                                          format_func=lambda i: samples[i]["question"][:55], key="eval_sample_choice")
                data = {"schema": "course.qa-evaluation.v1", "samples": [samples[i] for i in selected]}
                st.download_button("导出所选评测样本", redact_private_links(json.dumps(data, ensure_ascii=False, indent=2)),
                                   file_name="课程问答评测.json", mime="application/json", disabled=not selected)
