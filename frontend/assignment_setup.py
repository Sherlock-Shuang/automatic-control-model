"""Prepare an assignment from the teacher's files, with an optional text editor."""
from hashlib import sha256
import json
from pathlib import Path

import requests
import streamlit as st
from pydantic import TypeAdapter

from backend.models.schemas import RubricItem
from frontend.homework_client import homework_request


COURSE_ANSWERS = Path(__file__).resolve().parents[1] / "output" / "标准答案PDF"
LIBRARY = tuple(f"测试题-{i}-An.pdf" for i in (2, 4, 7, 8))
BLANK_RUBRIC = [{"step_id": 1, "description": "", "points": 0.0}]
DEFAULT_EDITOR = {
    "editor_task_id": "", "editor_title": "", "editor_question": "", "editor_answer": "",
    "editor_rubric": json.dumps(BLANK_RUBRIC), "editing_assignment": False,
    "rubric_note": "", "draft_prepared": False,
}


def assignment_uploads(version):
    file_types = ["pdf", "jpg", "jpeg", "png"]
    help_text = "支持 PDF、JPG、PNG，每份最多 20 MB、PDF 最多 20 页。"
    left, right = st.columns(2)
    editing = st.session_state.editing_assignment
    question = left.file_uploader("上传本次作业原题", type=file_types, key=f"question_upload_{version}",
                                  help=help_text, disabled=editing)
    answer = right.file_uploader("上传标准答案", type=file_types, key=f"reference_upload_{version}",
                                 help=help_text, disabled=editing)
    files = {}
    for kind, upload in (("question", question), ("answer", answer)):
        if upload is not None:
            files[kind] = (upload.name, upload.getvalue(), upload.type)
    choices = [name for name in LIBRARY if (COURSE_ANSWERS / name).is_file()]
    if choices:
        name = right.selectbox("或选用课程已有标答", choices, index=None, placeholder="选用已有标准答案",
                               key=f"reference_library_{version}", label_visibility="collapsed", disabled=editing or answer is not None)
        if name and name in choices and answer is None:
            files["answer"] = (name, (COURSE_ANSWERS / name).read_bytes(), "application/pdf")
    return files


def sync_documents(files):
    """Invalidate only text from changed sources; an unchanged OCR result is reusable on retry."""
    state = st.session_state
    current = {kind: (file[0], sha256(file[1]).hexdigest()) for kind, file in files.items()}
    previous = state.get("document_signatures", {})
    if current == previous:
        return
    for kind in ("question", "answer"):
        if current.get(kind) != previous.get(kind):
            state[f"editor_{kind}"] = ""
            if kind == "question":
                state.editor_title = Path(files[kind][0]).stem if kind in files else ""
    state.document_signatures = current
    state.editor_rubric = json.dumps(BLANK_RUBRIC)
    state.rubric_editor_version += 1
    state.rubric_note = ""
    state.draft_prepared = False
    state.editing_assignment = False
    state.pop("draft_task_id", None)


def prepare_assignment(files, timeout):
    state = st.session_state
    for kind, endpoint, label in (("question", "assignment", "原题"), ("answer", "standard_answer", "标准答案")):
        if state[f"editor_{kind}"].strip():
            continue
        with st.spinner(f"正在识别{label}…"):
            response = homework_request("POST", f"/{endpoint}/transcribe", files={"file": files[kind]}, timeout=timeout)
        data = response.json()
        if not response.ok:
            raise ValueError(f"{label}识别失败：{data.get('detail') or response.status_code}")
        draft = data.get("draft")
        if not isinstance(draft, str) or not draft.strip():
            raise ValueError(f"{label}未识别到文字。")
        state[f"editor_{kind}"] = draft.strip()
    with st.spinner("正在整理评分方案…"):
        response = homework_request("POST", "/assignment/rubric-draft", timeout=timeout,
                                    json={"question_text": state.editor_question, "standard_answer": state.editor_answer})
    data = response.json()
    if not response.ok:
        raise ValueError(f"评分方案生成失败：{data.get('detail') or response.status_code}")
    rubric = TypeAdapter(list[RubricItem]).validate_python(data.get("rubric"))
    if not 1 <= len(rubric) <= 100 or len({item.step_id for item in rubric}) != len(rubric):
        raise ValueError("生成的评分项不完整，可重试或手动修改。")
    state.editor_rubric = json.dumps([item.model_dump() for item in rubric], ensure_ascii=False)
    state.rubric_editor_version += 1
    state.rubric_note = data.get("note") or ""
    state.draft_prepared = True


def update_rubric(action):
    state = st.session_state
    items = []
    original = json.loads(state.editor_rubric)
    for index, row in enumerate(original):
        prefix = f"rubric_{state.rubric_editor_version}_{index}"
        if action == "remove" and state.get(f"{prefix}_remove"):
            continue
        items.append({"step_id": row["step_id"], "description": state[f"{prefix}_description"],
                      "points": state[f"{prefix}_points"]})
    if action == "add":
        items.append({"step_id": max((row["step_id"] for row in items), default=0) + 1,
                      "description": "", "points": 1.0})
    if items != original:
        state.rubric_note = ""
    state.editor_rubric = json.dumps(items, ensure_ascii=False)
    state.rubric_editor_version += 1
    if action == "back":
        state.editing_assignment = False
        state.draft_prepared = (all(state[key].strip() for key in ("editor_title", "editor_question", "editor_answer"))
                                and bool(items) and all(row["description"].strip() and row["points"] > 0 for row in items))


def editor():
    state = st.session_state
    with st.form("task_editor"):
        st.text_input("作业名称", key="editor_title")
        st.text_area("题干与已知条件", key="editor_question", height=115)
        st.text_area("标准答案", key="editor_answer", height=135)
        st.markdown("#### 评分细则")
        for index, item in enumerate(json.loads(state.editor_rubric)):
            prefix = f"rubric_{state.rubric_editor_version}_{index}"
            left, right = st.columns([4, 1])
            left.text_area(f"评分点 {item['step_id']} · 评分要求", value=item["description"],
                           key=f"{prefix}_description", height=80)
            right.number_input(f"分值 · 第 {item['step_id']} 项", min_value=0.0, value=float(item["points"]),
                               step=0.5, key=f"{prefix}_points")
            right.checkbox("删除此项", key=f"{prefix}_remove")
        add, remove = st.columns(2)
        add.form_submit_button("＋ 新增评分点", on_click=update_rubric, args=("add",))
        remove.form_submit_button("删除选中评分点", on_click=update_rubric, args=("remove",))
        confirm, back = st.columns(2)
        saved = confirm.form_submit_button("确认作业，进入批改", type="primary", on_click=update_rubric, args=("save",))
        back.form_submit_button("收起编辑", on_click=update_rubric, args=("back",))
        return saved


def edit_assignment():
    st.session_state.editing_assignment = True


def render_assignment_setup(timeout):
    state = st.session_state
    try:
        files = assignment_uploads(state.reference_version)
        sync_documents(files)
    except OSError:
        st.error("无法读取所选标答，请重新上传文件。")
        return None
    if not state.editing_assignment:
        # Keep text from the optional editor when Streamlit removes its hidden widgets.
        for key in ("editor_title", "editor_question", "editor_answer"):
            state[key] = state[key]
        if not state.draft_prepared:
            actions, options = st.columns(2)
            has_sources = bool(files) and all(kind in files or state[f"editor_{kind}"].strip()
                                               for kind in ("question", "answer"))
            prepare = actions.button("准备作业", type="primary", disabled=not has_sources, key="prepare_assignment")
            options.button("手动录入", on_click=edit_assignment)
            if prepare:
                try:
                    prepare_assignment(files, timeout)
                except (ValueError, requests.RequestException) as exc:
                    st.error(f"准备未完成：{exc}")
                    return None
                st.rerun()
            return None
        rubric = json.loads(state.editor_rubric)
        total = sum(row["points"] for row in rubric)
        st.subheader(state.editor_title)
        st.caption(f"{len(rubric)} 个评分项 · 满分 {total:g} 分")
        for row in rubric:
            st.write(f"{row['points']:g} 分 · {row['description']}")
        if state.rubric_note:
            st.caption(state.rubric_note)
        for field, label in (("editor_question", "原题"), ("editor_answer", "标准答案")):
            if "无法辨认" in state[field]:
                st.warning(f"{label}含有无法辨认的内容，可点「查看并修改」核对。")
        actions, options = st.columns(2)
        confirm = actions.button("确认作业，进入批改", type="primary")
        options.button("查看并修改", on_click=edit_assignment)
    else:
        confirm = editor()
    if not confirm:
        return None
    title, question, answer = (state[key].strip() for key in ("editor_title", "editor_question", "editor_answer"))
    rubric = json.loads(state.editor_rubric)
    if not all((title, question, answer)):
        st.error("请补全作业名称、题干和标准答案。")
        return None
    if not rubric or any(not row["description"].strip() or row["points"] <= 0 for row in rubric):
        st.error("请为每个评分点填写评分要求和大于 0 的分值。")
        return None
    return {"title": title, "question_text": question, "standard_answer": answer, "rubric": rubric}, files
