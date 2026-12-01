"""Import and review measured student answers against the project targets."""

import json
import sqlite3

import streamlit as st

from backend.services.course_evaluation import EvaluationStore, JUDGEMENTS, MODES, metrics
from frontend.math_rendering import renderable_math


def _percent(number, total):
    return f"{100 * number / total:.1f}%（{number}/{total}）" if total else "待核对"


def _location(source):
    title = source.get("title") or source.get("chapter") or ""
    slide = source.get("slide_number") or source.get("slide")
    position = source.get("location") or (f"第 {slide} 张" if slide else source.get("time_range") or
                (f"第 {source['page']} 页" if source.get("page") else ""))
    return " · ".join(part for part in (source.get("id"), title, position) if part) or "检索片段"


def _summary(data):
    mean = data["mean_complete_ms"]
    st.caption(f"共 {data['samples']} 次提问，完成 {data['completed']} 次，失败 {data['failed']} 次。"
               f"已核对 {data['reviewed']} 题，待核对 {data['pending']} 题，已核对的回答中有 "
               f"{data['abstained']} 题未实质作答。")
    st.table([
        {"项目": "前三段至少命中一段（Hit@3）", "本批结果": _percent(data["hits"], data["reviewed"])},
        {"项目": "前三段相关片段占比（Precision@3）", "本批结果": _percent(data["relevant_slots"], data["slots"])},
        {"项目": "完整回答平均耗时", "本批结果": f"{mean / 1000:.2f} 秒" if mean is not None else "暂无完整回答"},
        {"项目": "实质回答中含无依据断言", "本批结果": _percent(data["unsupported"], data["substantive"])},
    ])
    with st.expander("立项指标与统计口径"):
        st.markdown("立项书给出 Top-3 检索准确率目标 **≥90%**。可由老师在试用前约定采用 Hit@3 或 "
                    "Precision@3。这里按样本记录的前三段顺序核对，少于三段时，空位按未命中计。")
        st.markdown("完整回答平均耗时目标 **≤3 秒**，从提交问题到回答完成。含无依据断言的回答占比目标 "
                    "**≤5%**，分母是老师核对过的实质回答。未评、拒答和技术失败分别计数。"
                    "各回答模式分开统计，练习题和调试题可用导入批次单独查看。")


def evaluation_summary(rows, mode, group_name):
    m = metrics(rows)
    average = m["mean_complete_ms"]
    mean = f"{average / 1000:.2f} 秒" if average is not None else "暂无完整回答"
    lines = [
        "# 《自动控制原理》问答评测小结", "",
        f"批次：{group_name}。回答模式：{MODES[mode]}。", "",
        f"记录 {m['samples']} 次提问，完成 {m['completed']} 次，失败 {m['failed']} 次。"
        f"老师已核对 {m['reviewed']} 道完整回答，另有 {m['pending']} 道待核对。", "",
        "| 实测项 | 结果 |", "| --- | --- |",
        f"| 前三段至少命中一段（Hit@3） | {_percent(m['hits'], m['reviewed'])} |",
        f"| 前三段相关片段占比（Precision@3） | {_percent(m['relevant_slots'], m['slots'])} |",
        f"| 完整回答平均耗时 | {mean} |",
        f"| 实质回答中含无依据断言 | {_percent(m['unsupported'], m['substantive'])} |",
        f"| 已核对但未实质作答 | {m['abstained']} 题 |", "",
        "相关性按每道已核对题的前三个位置计算，缺少的位置计为未命中。"
        "完整耗时只统计成功完成的回答。无依据断言占比只统计已人工核对的实质回答。", "",
        "## 逐题核对", "",
    ]
    for i, row in enumerate(rows, 1):
        lines.extend([f"### 第 {i} 题", "", row["question"], ""])
        review = row.get("review")
        if row["status"] == "error":
            lines += ["未完成回答。", ""]
            continue
        lines += [f"完整耗时 {row['elapsed_ms'] / 1000:.2f} 秒。"
                  + (JUDGEMENTS[review["judgement"]] if review else "待老师核对") + "。", ""]
        for j, source in enumerate(row["sources"]):
            vote = ("相关" if review["relevance"][j] else "不相关") if review else "待核对"
            lines.append(f"- {_location(source)}（{vote}）")
        lines.append("")
    return "\n".join(lines)


def _review(store, row):
    st.markdown(renderable_math(row["question"]))
    if row["answer"]:
        st.markdown(renderable_math(row["answer"]))
    if row["status"] == "error":
        st.warning("本次生成失败，已经计入失败次数。")
        return
    prior = row["review"]
    with st.expander("查看回答可用的全部出处"):
        for source in row["answer_sources"]:
            st.caption(_location(source))
            if source.get("excerpt"):
                st.markdown(renderable_math(source["excerpt"]))
        if not row["answer_sources"]:
            st.caption("这次没有返回课程资料。")
    with st.form(f"sample_review_{row['id']}_{row['revision']}"):
        votes = []
        for index, source in enumerate(row["sources"]):
            st.caption(f"检索位置 {index + 1}　{_location(source)}")
            if source.get("excerpt"):
                st.markdown(renderable_math(source["excerpt"]))
            vote = st.radio(f"第 {index + 1} 段能支持回答这个问题吗？", ("相关", "不相关"),
                            horizontal=True, index=(0 if prior["relevance"][index] else 1) if prior else None)
            votes.append(None if vote is None else vote == "相关")
        options = list(JUDGEMENTS)
        verdict = st.radio("核对原件后，这条回答属于哪一种？", options,
                           index=options.index(prior["judgement"]) if prior else None,
                           format_func=JUDGEMENTS.get, horizontal=True)
        if st.form_submit_button("保存核对结果"):
            try:
                store.review(row["id"], row["revision"], votes, verdict)
            except ValueError as error:
                st.warning(str(error))
            else:
                st.toast("已保存核对结果")
                st.rerun()


def render_course_evaluation():
    st.subheader("问答效果评测")
    st.caption("从学生端导出脱敏问答样本，在这里核对检索结果、完整回答耗时和引用依据。")
    store = EvaluationStore()
    upload = st.file_uploader("导入评测样本", type=["json"], key="course_eval_upload",
                              help="问答 JSON，每份最多 8 MB。重复导入会保留已有的核对结果。")
    try:
        if st.button("导入本批样本", disabled=upload is None, key="course_eval_import"):
            try:
                group = store.import_file(upload.getvalue(), upload.name)
                st.session_state.course_eval_group = group
                st.success("已导入，可在下方逐题核对。")
            except ValueError as error:
                st.warning(str(error))
        groups = store.groups()
        if not groups:
            st.info("首次试用时，可先用一道有明确出处的问题完成一次实测。")
            return
        group = st.selectbox("评测批次", [None, *groups], format_func=lambda key: (
            f"{groups[key]} · {key[:6]}" if key else "全部样本"), key="course_eval_group")
        all_rows = store.rows(group)
        modes = [mode for mode in MODES if any(row["mode"] == mode for row in all_rows)]
        mode = st.radio("实际回答模式", modes, format_func=MODES.get, horizontal=True)
        rows = [row for row in all_rows if row["mode"] == mode]
        data = metrics(rows)
        _summary(data)
        report = json.dumps({"schema": "course.qa-evaluation.report.v1", "mode": mode, "metrics": data,
                             "samples": rows}, ensure_ascii=False, indent=2)
        summary_file, raw_file = st.columns(2)
        summary_file.download_button("下载评测小结", evaluation_summary(rows, mode, groups.get(group, "全部样本")),
                                     "智能助教-评测小结.md", mime="text/markdown", key="eval_summary_file")
        raw_file.download_button("导出本组评测明细", report.encode("utf-8"), "智能助教-问答评测.json",
                                 mime="application/json", key="course_eval_export")
        by_id = {row["id"]: row for row in rows}

        def label(sid):
            row = by_id[sid]
            status = "失败" if row["status"] == "error" else ("已核对" if row["review"] else "待核对")
            return f"{status} · {row['question'][:70]} · {sid[:6]}"

        sid = st.selectbox("逐题核对", list(by_id), format_func=label)
        _review(store, by_id[sid])
    except (OSError, sqlite3.Error):
        st.error("无法读写问答评测记录，请检查本机目录权限或稍后重试。")
