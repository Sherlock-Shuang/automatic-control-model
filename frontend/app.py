"""Teacher workspace for task setup, accountable grading, and local report review."""

import json
import math
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from dotenv import load_dotenv
import requests
import streamlit as st

from backend.services.grade_export import grade_csv
from frontend.assignment_setup import DEFAULT_EDITOR, render_assignment_setup
from frontend.homework_client import api_base, homework_request
from frontend.math_rendering import renderable_math
from frontend.theme import apply_theme, render_hero, render_sidebar

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

st.set_page_config(page_title="Control Lab · 教师工作台", page_icon="◉", layout="wide")
apply_theme()
render_sidebar()
areas = ("作业评阅", "课程资料", "课堂反馈", "立项评测")
area = st.sidebar.radio("教师工作台", areas, key="teacher_workspace", label_visibility="collapsed",
                        index=2 if st.query_params.get("feedback_manage") else 0)
if area == "作业评阅":
    render_hero()
else:
    st.title(area)
    if area == "课程资料":
        from frontend.teaching_materials import render_material_admin
        render_material_admin()
    elif area == "课堂反馈":
        from frontend.classroom_feedback import render_teacher_feedback
        render_teacher_feedback()
    else:
        from frontend.course_evaluation import render_course_evaluation
        render_course_evaluation()
    st.stop()

DOWNLOAD_BASE = os.getenv("HOMEWORK_DOWNLOAD_BASE_URL", "").strip().rstrip("/")
REQUEST_TIMEOUT = (5, 30)
GRADING_TIMEOUT = (10, 300)
BATCH_TIMEOUT = (10, 1800)

for name, value in DEFAULT_EDITOR.items():
    st.session_state.setdefault(name, value)
st.session_state.setdefault("updated_reports", {})
st.session_state.setdefault("source_files", {})
st.session_state.setdefault("rubric_editor_version", 0)
st.session_state.setdefault("reference_version", 0)


def api_json(method, path, **kwargs):
    response = homework_request(method, path, timeout=REQUEST_TIMEOUT, **kwargs)
    if not response.ok:
        raise ValueError(f"请求失败（{response.status_code}）：{response.text}")
    return response.json()


def grading_download(container, label, path, filename):
    # The hosted teacher proxy authenticates this exact route before it fetches the file.
    if DOWNLOAD_BASE == "/teacher/download" or not os.getenv("HOMEWORK_API_TOKEN"):
        container.link_button(label, (DOWNLOAD_BASE or api_base()) + path)
    elif container.button(label, key="prepare_file_" + path):
        try:
            with homework_request("GET", path, timeout=REQUEST_TIMEOUT) as response:
                response.raise_for_status()
                container.download_button("下载文件", response.content, file_name=filename,
                                          mime=response.headers.get("Content-Type"), key="download_file_" + path)
        except (requests.RequestException, ValueError) as exc:
            container.error(f"文件加载失败：{exc}")


def scored(report):
    value = report.get("total_score")
    return (
        report.get("status") in {"graded", "reviewed"}
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def score_label(report):
    if report.get("status") == "unreadable":
        return "文件损坏 / 无法读取"
    if not scored(report):
        return "待复核 / 未出分"
    prefix = "教师已复核" if report.get("status") == "reviewed" else "建议得分"
    return f"{prefix}：{report['total_score']:g} / {report.get('max_score', 0):g} 分"


def latest_report(report):
    return st.session_state.updated_reports.get(report.get("report_id"), report)


def review_time(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M（北京时间）")
    except (AttributeError, TypeError, ValueError):
        return "时间未记录"


def render_source(report, key):
    """Fetch the retained original only after the teacher requests it."""
    report_id = report.get("report_id")
    if not report_id or not report.get("source_available"):
        st.caption("本报告未保存原始文件，请对照本地原始答卷进行复核。")
        return
    if report_id not in st.session_state.source_files and st.button("加载原始答卷", key=f"{key}_load_source"):
        try:
            response = homework_request(
                "GET", f"/reports/{quote(str(report_id), safe='')}/source", timeout=REQUEST_TIMEOUT,
            )
            if not response.ok:
                raise ValueError(f"请求失败（{response.status_code}）：{response.text}")
            mime_type = response.headers.get("Content-Type", "application/octet-stream").split(";")[0]
            if mime_type not in {"image/jpeg", "image/png", "application/pdf"}:
                raise ValueError("原始文件格式不可预览，请检查报告存储。")
            st.session_state.source_files[report_id] = {"data": response.content, "type": mime_type}
        except (requests.RequestException, ValueError) as exc:
            st.error(f"原始答卷加载失败：{exc}")
    source = st.session_state.source_files.get(report_id)
    if source:
        if source["type"].startswith("image/"):
            try:
                st.image(source["data"], caption="原始答卷，请与下方识别内容对照", use_column_width=True)
            except (OSError, ValueError):
                st.warning("原始图片暂不能预览，可下载后核对。")
        else:
            try:
                import fitz

                with fitz.open(stream=source["data"], filetype="pdf") as document:
                    if document.needs_pass or not 1 <= len(document) <= 20:
                        raise ValueError("PDF 无法预览")
                    page_number = st.selectbox("原稿页码", range(1, len(document) + 1),
                                               key=f"{key}_source_page")
                    page = document[page_number - 1]
                    scale = min(2, 1600 / max(1, page.rect.width, page.rect.height))
                    preview = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                    st.image(preview.tobytes("png"), caption=f"第 {page_number} / {len(document)} 页",
                             use_column_width=True)
            except (ImportError, RuntimeError, ValueError):
                st.warning("此 PDF 无法在此预览，请下载原稿核对。")
        st.download_button(
            "下载原始答卷", source["data"], file_name=report.get("filename") or "original",
            mime=source["type"], key=f"{key}_source_download",
        )


def render_review(report, key):
    rubric = report.get("rubric", [])
    report_id = report.get("report_id")
    st.markdown("#### 教师复核")
    if not rubric or not report_id:
        st.info("此报告没有保存完整评分细则，暂不能在这里复核。请重新创建批改报告。")
        return
    st.caption("请先核对原始答卷、识别原文和题目。未提供建议分的评分点初始为 0，请逐项确认。")
    if report.get("status") == "reviewed":
        st.caption("再次提交将保留新的复核记录。")
    details = {item["step_id"]: item for item in report.get("details", [])}
    history = report.get("review_history") or []
    revision = (len(history), history[-1].get("reviewed_at") if history else None)
    changed = st.session_state.get(f"{key}_revision") != revision
    st.session_state[f"{key}_revision"] = revision
    with st.form(f"{key}_review_form"):
        reviewer_key = f"{key}_reviewer"
        remembered = st.session_state.get("last_reviewer")
        if remembered and st.session_state.get(f"{key}_prefilled_from") != remembered:
            if not st.session_state.get(reviewer_key):
                st.session_state[reviewer_key] = remembered
            st.session_state[f"{key}_prefilled_from"] = remembered
        reviewer = st.text_input("复核教师", key=reviewer_key)
        reason = st.selectbox("复核说明", ["已对照原卷和评分细则复核", "根据原卷更正识别结果", "按评分细则调整给分"],
                              index=None, placeholder="选择常用说明", key=f"{key}_review_choice")
        with st.popover("自行填写或补充说明"):
            note = st.text_area("补充说明", key=f"{key}_review_reason")
        scores = []
        for item in rubric:
            step_id = item["step_id"]
            maximum = float(item["points"])
            current = details.get(step_id, {})
            value = current.get("points_awarded", 0)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                value = 0
            points_key = f"{key}_points_{step_id}"
            feedback_key = f"{key}_feedback_{step_id}"
            if changed or points_key not in st.session_state:
                st.session_state[points_key] = min(max(float(value), 0), maximum)
            if changed or feedback_key not in st.session_state:
                st.session_state[feedback_key] = current.get("feedback") or ""
            st.markdown(f"**评分点 {step_id}**")
            st.markdown(item["description"])
            awarded = st.number_input(
                f"评分点 {step_id} 得分（满分 {maximum:g}）",
                min_value=0.0, max_value=maximum, step=0.5, key=points_key,
            )
            feedback = st.text_area(
                f"评分点 {step_id} 复核评语", key=feedback_key, height=68,
            )
            scores.append({"step_id": step_id, "points_awarded": awarded, "feedback": feedback})
        submitted = st.form_submit_button("确认复核并保存成绩", use_container_width=True)
    if submitted:
        reason = "。".join(part for part in (reason, note.strip()) if part)
        if not reviewer.strip() or not reason.strip():
            st.error("请填写复核教师，并选择或填写复核说明。")
            return
        try:
            updated = api_json("POST", f"/reports/{quote(str(report_id), safe='')}/review", json={
                "reviewer": reviewer.strip(), "reason": reason.strip(), "scores": scores,
            })
            st.session_state["last_reviewer"] = reviewer.strip()
            st.session_state.updated_reports[report_id] = updated
            st.session_state["review_notice"] = "教师复核已保存，报告与统计已更新。"
            st.rerun()
        except (requests.RequestException, ValueError) as exc:
            st.error(f"复核保存失败：{exc}")


def render_details(details, rubric, show_scores):
    """Read-only rendering shared by the current assessment and AI audit trail."""
    for detail in details:
        with st.container(border=True):
            step_id = detail.get("step_id")
            st.markdown(f"**评分点 {step_id}**")
            if step_id in rubric:
                st.markdown(renderable_math(rubric[step_id]["description"]))
            if show_scores:
                st.caption(f"得分：{detail.get('points_awarded')} 分")
            else:
                st.caption("该评分点尚待教师确认")
            ids = detail.get("student_step_ids", [])
            st.caption("对应识别步骤：" + ("、".join(map(str, ids)) if ids else "未匹配"))
            st.markdown(renderable_math(detail.get("student_step_description") or "未提供作答说明。"))
            if detail.get("feedback"):
                st.markdown("**评阅说明**")
                st.markdown(renderable_math(detail["feedback"]))
            if detail.get("rag_knowledge"):
                st.markdown("**教材辅助讲解**")
                st.markdown(renderable_math(detail["rag_knowledge"]))
            for source in detail.get("rag_sources", []):
                st.markdown("**教材出处**")
                location = [str(source.get("title") or "教材")]
                if source.get("chapter"):
                    location.append(str(source["chapter"]))
                if source.get("page") is not None:
                    location.append(f"第 {source['page']} 页")
                st.caption(" · ".join(location))
                st.caption(f"来源编号：{source.get('source_id', '')}")
                st.markdown(renderable_math(source.get("excerpt") or "未提供摘录。"))
                if source.get("image_path"):
                    st.caption("本地教材图片路径")
                    st.code(source["image_path"], language=None)


def render_report(report, key):
    """One rendering path for single, batch, and archived reports."""
    report = latest_report(report)
    if not scored(report):
        st.warning("待复核 / 未出分：请核对下面的问题，由教师确认后保存成绩。")
    elif report.get("status") == "reviewed":
        st.success(score_label(report))
    else:
        st.info(f"{score_label(report)}。这是辅助评阅结果，可在下方由教师复核。")
    student_label = f" · 学号 {report['student_id']}" if report.get("student_id") else ""
    st.caption(f"报告 {report.get('report_id', '未保存')} · 任务 {report.get('task_id', '')}{student_label}")
    if report.get("review_reasons") and report.get("status") == "reviewed":
        st.caption("初次评阅触发的复核原因（已完成教师复核，保留供追溯）")
        for reason in report["review_reasons"]:
            st.markdown(reason)
    else:
        for reason in report.get("review_reasons", []):
            st.warning(reason)
    for warning in report.get("warnings", []):
        st.warning(warning)
    original, assessment = st.columns([1, 1], gap="large")
    rubric = {item["step_id"]: item for item in report.get("rubric", [])}
    with original:
        st.markdown("#### 答卷原稿")
        render_source(report, key)
        st.markdown("#### 识别原文")
        steps = report.get("extracted_steps", [])
        if not steps:
            st.info("报告中没有可用的识别原文，请核对原始答卷。")
        for step in steps:
            st.caption(f"第 {step.get('page_number', '未知')} 页 · 识别步骤 {step.get('step_id', '')}")
            st.markdown(renderable_math(step.get("content") or "（空）"))
        if report.get("question_text"):
            st.markdown("#### 本次题干")
            st.markdown(renderable_math(report["question_text"]))
        if report.get("standard_answer"):
            st.markdown("#### 本次标准答案")
            st.markdown(renderable_math(report["standard_answer"]))
    with assessment:
        st.markdown("#### 评分点与教材依据")
        render_details(report.get("details", []), rubric, scored(report))
    if report.get("status") == "reviewed":
        # A toggle also works inside the batch report's expander; nesting another
        # expander is unsupported by the project's Streamlit version.
        if st.toggle("展开原始 AI 建议与教材来源", key=f"{key}_ai_audit"):
            st.caption("以下为教师复核前保存的 AI 建议和当时引用的教材，供追溯查阅。当前成绩以上方教师复核结果为准。")
            ai_score = report.get("ai_total_score")
            st.info("原始 AI 未出建议分" if ai_score is None else f"原始 AI 建议分：{ai_score:g} 分")
            if report.get("ai_details"):
                render_details(report["ai_details"], rubric, ai_score is not None)
            else:
                st.caption("本报告没有可用的原始 AI 评分明细。")
    if report.get("overall_feedback"):
        st.markdown("#### 综合评价")
        st.markdown(renderable_math(report["overall_feedback"]))
    if report.get("review_history"):
        st.markdown("#### 复核记录")
        for review in report["review_history"]:
            st.caption(f"复核人：{review.get('reviewer', '未记录')} · {review_time(review.get('reviewed_at'))}")
            st.markdown(review.get("reason") or "未提供说明。")
            for score in review.get("scores", []):
                st.caption(f"评分点 {score.get('step_id')}：{score.get('points_awarded')} 分")
                if score.get("feedback"):
                    st.markdown(score["feedback"])
    st.download_button(
        "下载完整报告（JSON）", data=json.dumps(report, ensure_ascii=False, indent=2),
        file_name=f"report_{report.get('report_id') or 'result'}.json", mime="application/json",
        key=f"{key}_download",
    )
    with assessment:
        render_review(report, key)


def current_batch(result):
    reports = [latest_report(report) for report in result.get("results", [])]
    values = [report["total_score"] for report in reports if scored(report)]
    summary = dict(result.get("summary", {}))
    summary.update({
        "graded_students": len(values),
        "needs_review_students": sum(not scored(report) for report in reports),
        "average_score": round(sum(values) / len(values), 2) if values else None,
        "max_score": max(values) if values else None,
        "min_score": min(values) if values else None,
    })
    return {"summary": summary, "results": reports}


def display_number(value):
    return "未出分" if value is None else f"{value:g}"


if st.session_state.get("review_notice"):
    st.success(st.session_state.pop("review_notice"))

if "saved_task_selection" in st.session_state:
    st.session_state["active_task_id"] = st.session_state.pop("saved_task_selection")
    st.session_state.update(DEFAULT_EDITOR)
    st.session_state.pop("document_signatures", None)
    st.success("作业已保存，可以上传本次作业的学生答卷。")

def clear_grading_results():
    # New submissions must always use the active assignment.
    st.session_state.pop("single_report", None)
    st.session_state.pop("batch_result", None)
    st.session_state.pop("history_report", None)


def clear_editor():
    clear_grading_results()
    st.session_state.update(DEFAULT_EDITOR)
    st.session_state.pop("draft_task_id", None)
    st.session_state.rubric_editor_version += 1
    st.session_state.reference_version += 1
    st.session_state.pop("document_signatures", None)
    st.session_state.pop("browse_history", None)


def new_assignment():
    st.session_state.active_task_id = None
    clear_editor()


with st.sidebar:
    st.markdown("#### 已有作业")
    picker = st.container()
    refresh_tasks = st.button("读取已有作业", key="refresh_tasks", use_container_width=True)
    st.button("新建作业", key="new_task", on_click=new_assignment, use_container_width=True)
if refresh_tasks:
    try:
        st.session_state["task_list"] = api_json("GET", "/tasks").get("tasks", [])
    except (requests.RequestException, ValueError) as exc:
        st.error(f"作业列表加载失败：{exc}")
tasks = {task["task_id"]: task for task in st.session_state.get("task_list", [])}
task_titles = Counter(task["title"] for task in tasks.values())


def task_label(task_id):
    if task_id is None:
        return ""
    title = tasks[task_id]["title"]
    return f"{title} · {task_id}" if task_titles[title] > 1 else title


with picker:
    selected_task = st.selectbox(
        "当前作业", list(tasks), index=None, key="active_task_id",
        format_func=task_label,
        placeholder="按名称选择作业" if tasks else "尚未选择",
        on_change=clear_editor,
    )
ready = bool(selected_task and tasks[selected_task].get("ready_for_grading"))
if selected_task and not ready:
    st.warning("这份作业缺少完整条件，请载入并核对题干、标答和评分细则。")

setup_title = f"本次作业 · {task_label(selected_task)}" if ready else "准备本次作业"
with st.expander(setup_title, expanded=not ready):
    original_names = tasks.get(selected_task, {}).get("originals", {})
    if original_names:
        for col, (kind, label) in zip(st.columns(2), [("question", "原题"), ("answer", "标答")]):
            if kind in original_names:
                grading_download(col, f"查看{label}原件 · {original_names[kind]}",
                                 f"/tasks/{quote(selected_task, safe='')}/originals/{kind}", original_names[kind])
    if selected_task and st.button("编辑选中的作业", key="load_task"):
        try:
            task = api_json("GET", f"/tasks/{quote(selected_task, safe='')}")
            for widget_key, field in [
                ("editor_task_id", "task_id"), ("editor_title", "title"),
                ("editor_question", "question_text"), ("editor_answer", "standard_answer"),
            ]:
                st.session_state[widget_key] = task.get(field) or ""
            st.session_state["editor_rubric"] = json.dumps(task.get("rubric", []), ensure_ascii=False)
            st.session_state.rubric_editor_version += 1
            st.session_state.reference_version += 1
            st.session_state.pop("document_signatures", None)
            st.session_state.editing_assignment = True
        except (requests.RequestException, ValueError) as exc:
            st.error(f"任务加载失败：{exc}")
    if not selected_task or st.session_state.editor_task_id == selected_task:
        prepared = render_assignment_setup(BATCH_TIMEOUT)
        if prepared:
            payload, files = prepared
            task_id = st.session_state.editor_task_id or st.session_state.setdefault("draft_task_id", f"task-{uuid4().hex}")
            payload["task_id"] = task_id
            try:
                if files:
                    reply = api_json("POST", "/upload_task_with_files", files=files,
                                     data={"task_json": json.dumps(payload, ensure_ascii=False)})
                else:
                    reply = api_json("POST", "/upload_task", json=payload)
                tasks[task_id] = {"task_id": task_id, "title": payload["title"], "ready_for_grading": True,
                                  "originals": reply.get("originals", {})}
                st.session_state.task_list = list(tasks.values())
                if selected_task != task_id:
                    clear_grading_results()
                st.session_state.saved_task_selection = task_id
                st.session_state.pop("draft_task_id", None)
                st.session_state.reference_version += 1
                st.rerun()
            except (OSError, requests.RequestException, ValueError) as exc:
                st.error(f"保存失败：{exc}")

if not ready:
    if st.sidebar.button("查看评阅记录", key="browse_reports"):
        st.session_state.browse_history = True
    if not st.session_state.get("browse_history"):
        st.stop()

if ready:
    tab_batch, tab_history, tab_single = st.tabs(["批量批改", "复核与成绩表", "单份批改"])

    with tab_single:
        st.subheader("提交单份答卷")
        single_task_id = selected_task
        with st.container():
            uploaded = st.file_uploader("选择一份作业（JPG / PNG / PDF）", type=["jpg", "jpeg", "png", "pdf"],
                                        key=f"single_upload_{single_task_id}")
            if uploaded is not None and uploaded.type in {"image/jpeg", "image/png"}:
                try:
                    st.image(uploaded.getvalue(), caption="本次上传的答卷", use_column_width=True)
                except (OSError, ValueError):
                    st.warning("图片无法预览，请检查上传文件。")
            grade = st.button("开始单份批改", type="primary")
            st.caption("JPG / PNG / PDF · 单文件 ≤ 20 MB · PDF ≤ 20 页")
        with st.container():
            if grade:
                if uploaded is None or not single_task_id.strip():
                    st.warning("请选择作业并上传答卷。")
                else:
                    progress = st.empty()
                    st.session_state.pop("single_report", None)
                    try:
                        with homework_request(
                            "POST", "/grade_homework", files={"image": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                            data={"task_id": single_task_id.strip()},
                            stream=True, timeout=GRADING_TIMEOUT,
                        ) as response:
                            if not response.ok:
                                raise ValueError(f"请求失败（{response.status_code}）：{response.text}")
                            result = None
                            stream_error = None
                            for line in response.iter_lines():
                                if not line:
                                    continue
                                decoded = line.decode("utf-8")
                                if decoded.startswith("PROGRESS:"):
                                    progress.info(decoded[9:])
                                elif decoded.startswith("ERROR:"):
                                    stream_error = decoded[6:]
                                elif decoded.startswith("RESULT:"):
                                    result = json.loads(decoded[7:])
                            if stream_error:
                                raise ValueError(stream_error)
                            if result is None:
                                raise ValueError("连接已结束，但未收到报告。请刷新历史报告确认是否已保存。")
                            st.session_state["single_report"] = result
                    except (requests.RequestException, ValueError) as exc:
                        st.error(f"批改请求失败：{exc}")
                    finally:
                        progress.empty()
            if st.session_state.get("single_report"):
                report = st.session_state.single_report
                render_report(report, f"single_{report.get('report_id', 'result')}")

    with tab_batch:
        st.subheader("提交多份答卷")
        batch_task_id = selected_task
        with st.container(border=True):
            uploads = st.file_uploader("批量上传学生答卷", type=["jpg", "jpeg", "png", "pdf"], accept_multiple_files=True,
                                       key=f"batch_upload_{batch_task_id}")
            st.caption("每批 ≤ 100 份 · 单文件 ≤ 20 MB · PDF ≤ 20 页")
            if uploads:
                st.caption(f"已选择 {len(uploads)} 份作业，合计 {sum(upload.size for upload in uploads) / 1024 / 1024:.1f} MB")
            start_batch = st.button("开始批量批改", type="primary")
        st.caption("每份文件对应一名学生的作答，同一学生的多页作答请合并为一个 PDF。")
        if start_batch:
            if not uploads or not batch_task_id.strip():
                st.warning("请选择作业并上传至少一份答卷。")
            else:
                st.session_state.pop("batch_result", None)
                try:
                    with st.spinner(f"正在处理 {len(uploads)} 份提交，报告将保存到本地…"):
                        response = homework_request(
                            "POST", "/grade_homework_batch",
                            files=[("files", (upload.name, upload.getvalue(), upload.type)) for upload in uploads],
                            data={"task_id": batch_task_id.strip()}, timeout=BATCH_TIMEOUT,
                        )
                        if not response.ok:
                            raise ValueError(f"请求失败（{response.status_code}）：{response.text}")
                        st.session_state["batch_result"] = response.json()
                except (requests.RequestException, ValueError) as exc:
                    st.error(f"批量请求失败：{exc}。可刷新历史报告查看已保存的部分结果。")
        if st.session_state.get("batch_result"):
            batch = current_batch(st.session_state.batch_result)
            summary = batch["summary"]
            if summary.get("history_warning"):
                st.warning(summary["history_warning"])
            if summary["needs_review_students"]:
                st.warning(f"有 {summary['needs_review_students']} 份提交待教师复核，尚未出分。")
            elif summary.get("failed_students", 0):
                st.warning("部分文件处理失败，请检查下方记录。")
            else:
                st.info("批量处理完成，请核对建议得分和教材依据。")
            columns = st.columns(4)
            for column, label, value in zip(columns, ["提交份数", "已出建议分 / 已复核", "待复核份数", "处理失败份数"], [
                summary.get("total_students", len(batch["results"])), summary["graded_students"],
                summary["needs_review_students"], summary.get("failed_students", 0),
            ]):
                column.metric(label, value)
            col_avg, col_max, col_min = st.columns(3)
            col_avg.metric("平均分", display_number(summary["average_score"]))
            col_max.metric("最高分", display_number(summary["max_score"]))
            col_min.metric("最低分", display_number(summary["min_score"]))
            st.caption("平均分、最高分和最低分只统计已生成建议分或已由教师复核的报告。")
            for error in summary.get("errors", []):
                st.error(f"{error.get('filename', '文件')} · {error.get('student_id', '')}：{error.get('error', '处理失败')}")
            st.download_button("导出本批成绩表（CSV）",
                               grade_csv(batch["results"], summary.get("errors", []), task_title=tasks.get(batch_task_id, {}).get("title", batch_task_id)),
                               file_name="本批成绩表.csv", mime="text/csv; charset=utf-8", key="batch_grades_csv")
            st.download_button("下载本批次全部报告（JSON）", json.dumps(batch, ensure_ascii=False, indent=2),
                               file_name="grading_batch.json", mime="application/json", key="batch_download")
            for index, report in enumerate(batch["results"]):
                with st.expander(f"第 {index + 1} 份 · {report.get('student_id') or report.get('filename') or '答卷'} · {score_label(report)}"):
                    render_report(report, f"batch_{index}_{report.get('report_id', 'result')}")
else:
    tab_history = st.container()
with tab_history:
    if selected_task:
        with st.expander("本次作业讲评"):
            st.caption("按教师已确认的评分点汇总，同一评分点优先显示失分答卷较多的项。")
            if st.button("查看最新讲评统计", key=f"teaching_summary_{selected_task}"):
                try:
                    summary = api_json("GET", f"/tasks/{quote(selected_task, safe='')}/teaching-summary")
                    st.caption(f"已复核 {summary['reviewed']} / {summary['reports']} 份答卷")
                    if summary["criteria"]:
                        st.table([{"评分点": r["criterion"], "满分": r["maximum"], "平均得分": r["average"],
                                   "失分份数": r["lost"], "已核份数": r["count"]} for r in summary["criteria"]])
                    else:
                        st.info("复核第一份有逐项分数的答卷后，这里会显示讲评统计。")
                except (requests.RequestException, ValueError) as exc:
                    st.error(f"讲评统计读取失败：{exc}")
    if selected_task:
        grading_download(st, "导出本次作业全部成绩（CSV）", f"/tasks/{quote(selected_task, safe='')}/grades.csv",
                         task_label(selected_task) + "_成绩表.csv")
    history_heading, history_refresh = st.columns([3, 1])
    with history_heading:
        st.subheader("复核队列")
    with history_refresh:
        refresh_reports = st.button("刷新历史报告", key="refresh_reports", use_container_width=True)
    st.caption("按当前作业查看答卷。清除上方的作业选择可查看全部作业。")
    if refresh_reports:
        try:
            st.session_state["report_list"] = api_json("GET", "/reports").get("reports", [])
        except (requests.RequestException, ValueError) as exc:
            st.error(f"历史报告读取失败：{exc}")
    reports = [latest_report(item) for item in st.session_state.get("report_list", [])
               if not selected_task or item.get("task_id") == selected_task]
    selected_report = None
    if reports:
        pending = sum(report.get("status") == "needs_review" for report in reports)
        st.caption(f"{len(reports)} 份答卷，{pending} 份等待人工处理")
        review_filter = st.radio("查看状态", ["全部", "待人工处理", "已有建议分", "已复核"],
                                 horizontal=True, key="history_status")
        statuses = {"待人工处理": "needs_review", "已有建议分": "graded", "已复核": "reviewed"}
        visible = [r for r in reports if review_filter == "全部" or r.get("status") == statuses[review_filter]]
        visible.sort(key=lambda report: report.get("status") != "needs_review")
        history_map = {report["report_id"]: report for report in visible}
        if history_map:
            def report_label(report_id):
                item = history_map[report_id]
                return f"{item.get('filename') or item.get('student_id') or report_id} · {score_label(item)}"

            selected_report = st.selectbox("选择答卷", list(history_map), format_func=report_label,
                                           key="history_choice")
        else:
            st.caption("当前筛选下没有答卷。")
        if selected_report and history_map[selected_report].get("error"):
            st.error(history_map[selected_report]["error"])
        if selected_report and st.button("打开报告", key="load_report"):
            try:
                loaded = api_json("GET", f"/reports/{quote(selected_report, safe='')}")
                st.session_state["history_report"] = loaded
                st.session_state.updated_reports[selected_report] = loaded
            except (requests.RequestException, ValueError) as exc:
                st.error(f"报告加载失败：{exc}")
    elif "report_list" in st.session_state:
        st.info("还没有评阅记录。")
    else:
        st.info("点击「刷新历史报告」查看待复核答卷。")
    if selected_report and st.session_state.get("history_report", {}).get("report_id") == selected_report:
        report = st.session_state.history_report
        render_report(report, f"history_{report.get('report_id', 'result')}")
