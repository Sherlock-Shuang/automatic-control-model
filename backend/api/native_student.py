"""Student HTTP operations for the classroom web client."""
import json
from itertools import chain
import mimetypes
import os
from pathlib import Path
import sqlite3
from time import monotonic
from urllib.parse import quote
from uuid import uuid4

from fastapi import APIRouter, Body, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from backend.api import classroom_pilot, learner_feedback
from backend.services import course_answer, course_sources as book, remote_library as library, study_topics
from backend.services.course_chat import CourseChatStore
from backend.services.course_images import MAX_IMAGE_BYTES, prepare_image, read_question_image
from backend.services.course_notebook import CourseNotebook, answer_note, export_markdown, source_note
from backend.services.course_video import archived_review_segments, resolve_video_file, simplified, _passages
from backend.services.provider_errors import provider_error_hint
from frontend.math_rendering import renderable_math

router = APIRouter(prefix="/student")
router.include_router(learner_feedback.router)
router.include_router(classroom_pilot.student)


def history(token):
    messages = CourseChatStore().load_chat(token)
    if messages is None:
        raise HTTPException(404, "这条对话链接不存在。")
    return messages


@router.post("/chats", status_code=201)
def create_chat(first: bool = Form(False), question: str = Form(default="", max_length=8000),
                image: UploadFile | None = File(default=None),
                reference: str | None = Form(default=None, max_length=1500)):
    if first:
        return _answer_response(None, question, image, reference)
    return {"token": CourseChatStore().create_chat()}


@router.get("/chats/{token}")
def get_chat(token: str):
    messages = history(token)
    for message in messages:
        if message.get("image"):
            message["image"].pop("data", None)
        if message.get("role") == "assistant":
            message["content"] = renderable_math(message["content"])
            if message.get("show_review_times"):
                message["review_times"] = (archived_review_segments() or {}).get("recommendations", [])
    return {"messages": messages}


@router.get("/chats/{token}/images/{turn}")
def get_image(token: str, turn: int):
    rows = history(token)
    index = (turn - 1) * 2
    image = rows[index].get("image") if 0 <= index < len(rows) else None
    if not image:
        raise HTTPException(404, "这轮提问没有题图。")
    return Response(image["data"], media_type="image/jpeg")


@router.post("/chats/{token}/fork", status_code=201)
def fork_chat(token: str, turn: int = Body(embed=True, ge=1)):
    try:
        return {"token": CourseChatStore().fork_chat(token, turn)}
    except (ValueError, KeyError) as exc:
        raise HTTPException(404, "找不到要继续的这一轮对话。") from exc


def _page_source(number):
    if type(number) is not int or not 1 <= number <= book.course_pdf_length():
        raise HTTPException(404, "找不到这页教材。")
    return {"kind": "book", "title": "自动控制原理", "page": number, "excerpt": book.course_page_text(number)[:6000]}


def _recording(name, digest):
    if not library.enabled():
        from backend.services.course_video import _cited_recording
        return _cited_recording({"transcript": name, "digest": digest})
    return next((r for r in library.course_recordings() if r.name == name and r.digest == digest), None)


def _reference(ref, previous):
    """Resolve the browser's identifiers against a saved answer or a published source."""
    if not isinstance(ref, dict):
        raise HTTPException(422, "请选择一处课程资料。")
    if "turn" in ref:
        turn = ref["turn"]
        index = 2 * turn - 1 if type(turn) is int else -1
        if 0 <= index < len(previous):
            for source in previous[index].get("sources", []):
                if source.get("id") == ref.get("id"):
                    return source
    elif ref.get("kind") == "material" and type(ref.get("unit")) is int and isinstance(ref.get("material_id"), str):
        found = library.unit_source(ref["material_id"], ref["unit"])
        if found:
            return found
    elif ref.get("kind") == "video":
        recording = _recording(ref.get("transcript"), ref.get("digest"))
        if recording and recording.cues:
            # Retrieval can merge adjacent cues. Rebuild those exact ranges on the server too.
            for cue in chain(recording.cues, _passages(recording.cues)):
                if (cue.start, cue.end) == (ref.get("start_ms"), ref.get("end_ms")):
                    return recording.source(cue)
    elif "page" in ref:
        source = _page_source(ref["page"])
        if "passage" in ref:
            passages = book.course_page_passages(source["page"])
            n = ref["passage"]
            if type(n) is not int or not 0 <= n < len(passages):
                raise HTTPException(404, "教材的这一段已经更新，请重新选择。")
            source = {**passages[n], "passage": n}
        elif book._valid_box(ref.get("bbox")):
            source["bbox"] = ref["bbox"]
        if "quote" in ref:
            quote = ref["quote"]
            if not isinstance(quote, str) or not quote.strip() or len(quote) > 300:
                raise HTTPException(422, "请选择 1 至 300 个字的教材原文。")
            if quote not in source["excerpt"]:
                raise HTTPException(409, "选中的文字与当前教材不一致，请重新选取。")
            source = {**source, "excerpt": quote, "quote": quote}
        return source
    raise HTTPException(404, "找不到所选的课程资料。")


def _line(event):
    return json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"


@router.post("/chats/{token}/answer")
def answer(token: str, question: str = Form(default="", max_length=8000), image: UploadFile | None = File(default=None),
           reference: str | None = Form(default=None, max_length=1500)):
    return _answer_response(token, question, image, reference)


def _answer_response(token, question, image, reference):
    previous = history(token) if token else []
    question = question.strip() or ("请帮我分析这道题。" if image else "")
    if not question:
        raise HTTPException(422, "请先写下问题或添加题图。")
    attached = None
    if reference:
        try:
            attached = _reference(json.loads(reference), previous)
        except ValueError as exc:
            raise HTTPException(422, "引用格式有误。") from exc
    uploaded = None
    if image:
        try:
            uploaded = prepare_image(image.filename or "题图", image.file.read(MAX_IMAGE_BYTES + 1))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    headers = {"Cache-Control": "private, no-store", "X-Accel-Buffering": "no"}
    if not token:
        token = CourseChatStore().create_chat()
        headers["X-Course-Chat"] = token

    def events():
        started = monotonic()
        yield _line({"type": "status", "text": "正在读取题图…" if uploaded else "正在查阅教材和课堂字幕…"})
        if uploaded:
            if os.getenv("COURSE_ANSWER_MODE", "").lower() == "local":
                yield _line({"type": "error", "text": "本地摘答模式暂时无法识图，可以输入题干继续。"})
                return
            try:
                uploaded["transcript"] = read_question_image(uploaded, question)
            except Exception as exc:
                yield _line({"type": "error", "text": provider_error_hint(exc) or "题图识别未完成，请重试或输入题干。"})
                return
        for event in course_answer.answer_events(question, previous, attached_source=attached,
                                                  image_context=uploaded and uploaded["transcript"],
                                                  components=course_answer.model_components):
            if event["type"] == "result":
                result = event["answer"]
                if attached and attached.get("quote"):
                    result["reading_source"] = attached
                result["measurement"] = {"id": uuid4().hex, "elapsed_ms": round((monotonic() - started) * 1000),
                                         "status": "error" if result.get("error") else "ok",
                                         "mode": "teacher" if result.get("teacher_guide") else
                                         "guide" if result.get("guide") else
                                         "calculated" if result.get("calculated") else
                                         "local" if os.getenv("COURSE_ANSWER_MODE") == "local" else
                                         "fallback" if result.get("extractive") else "model"}
                if result["measurement"]["mode"] == "model" and result.get("model_route"):
                    result["measurement"]["model_route"] = result["model_route"]
                if result.get("show_review_times"):
                    result["review_times"] = (archived_review_segments() or {}).get("recommendations", [])
                try:
                    CourseChatStore().append_turn(token, {"content": question, "image": uploaded}, result)
                except (OSError, KeyError, sqlite3.Error):
                    yield _line({"type": "error", "text": "这轮对话未能保存，请稍后重新打开对话核对。"})
                    return
                result["content"] = renderable_math(result["content"])
            yield _line(event)
    return StreamingResponse(events(), media_type="application/x-ndjson", headers=headers)


@router.get("/topics/{topic_id}/resources")
def topic_resources(topic_id: str):
    topic = study_topics.topics().get(topic_id)
    if not topic:
        raise HTTPException(404, "找不到这个知识点。")
    return study_topics.resources(topic)


@router.get("/book")
def get_book():
    return {"pages": book.course_pdf_length(), "outline": book.course_outline()}


@router.get("/book/search")
def find_page(q: str = Query(min_length=1, max_length=300)):
    return book.search_course_pages(q)[:80]


@router.get("/book/pages/{number}")
def page_image(number: int, bbox: str | None = Query(default=None, max_length=100)):
    try:
        bounds = [float(part) for part in bbox.split(",")] if bbox else None
        if bounds is not None and len(bounds) != 4:
            raise ValueError
    except ValueError as exc:
        raise HTTPException(422, "高亮坐标有误。") from exc
    image, total = book.read_course_page(number, bounds)
    if not image:
        raise HTTPException(404, "找不到这页教材。")
    return Response(image, media_type="image/png", headers={"X-Course-Pages": str(total)})


@router.get("/book/pages/{number}/text")
def page_text(number: int):
    return {**_page_source(number), "printed": book.printed_page_number(number),
            "passages": book.course_page_passages(number)}


@router.get("/recordings")
def recordings():
    return [{"name": r.name, "title": simplified(r.title), "digest": r.digest, "count": len(r.cues)}
            for r in library.course_recordings()]


@router.get("/recordings/cues")
def cues(name: str, digest: str):
    r = _recording(name, digest)
    if not r:
        raise HTTPException(404, "找不到这一版字幕。")
    media = {} if library.enabled() else {
        "playable": bool(resolve_video_file({"transcript": name, "digest": digest})),
    }
    return [{**r.source(cue), **media, "excerpt": simplified(cue.text)} for cue in r.cues]


@router.get("/recordings/media")
def media(name: str, digest: str):
    found = library.playable_media({"transcript": name, "digest": digest})
    if not found:
        raise HTTPException(404, "这段字幕还没有关联音视频。")
    filename, data = found
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return FileResponse(data, media_type=mime) if isinstance(data, str) else Response(data, media_type=mime)


@router.get("/materials")
def materials():
    return [{"id": identity, "title": title, "ext": ext, "units": units}
            for identity, title, ext, units in library.catalog()]


@router.get("/materials/{identity}/units/{unit}")
def material_unit(identity: str, unit: int):
    source = library.unit_source(identity, unit)
    if not source:
        raise HTTPException(404, "找不到这页课件。")
    return source


@router.get("/materials/{identity}/original")
def material_original(identity: str):
    found = library.original(identity)
    if not found:
        raise HTTPException(404, "课件原文件暂时不可用。")
    name, ext, data = found
    filename = name if Path(name).suffix.lower() == ext else name + ext
    return Response(data, media_type=mimetypes.guess_type(filename)[0] or "application/octet-stream",
                    headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(filename, safe="")})


class NoteSelection(BaseModel):
    turn: int | None = Field(default=None, ge=1)
    source: dict | None = None


class NoteEdit(BaseModel):
    title: str = Field(min_length=1, max_length=150)
    comment: str = Field(default="", max_length=8000)


@router.get("/chats/{token}/notes")
def notes(token: str):
    history(token)
    return CourseNotebook().notes(token)


@router.post("/chats/{token}/notes")
def save_note(token: str, choice: NoteSelection):
    messages = history(token)
    if choice.source is not None:
        draft = source_note(_reference(choice.source, messages))
    elif choice.turn and 2 * choice.turn <= len(messages):
        index = 2 * choice.turn - 1
        try:
            draft = answer_note(messages[index], index, messages[index - 1]["content"])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    else:
        raise HTTPException(422, "请选择一条回答或一处资料。")
    return {"added": CourseNotebook().save(token, draft)}


@router.patch("/chats/{token}/notes/{note_id}")
def edit_note(token: str, note_id: int, body: NoteEdit):
    if not body.title.strip():
        raise HTTPException(422, "请输入笔记标题。")
    if not CourseNotebook().update(token, note_id, body.title, body.comment):
        raise HTTPException(404, "找不到这条笔记。")
    return {"saved": True}


@router.delete("/chats/{token}/notes/{note_id}")
def remove_note(token: str, note_id: int):
    if not CourseNotebook().remove(token, note_id):
        raise HTTPException(404, "找不到这条笔记。")
    return {"removed": True}


@router.get("/chats/{token}/notes/export")
def download_notes(token: str):
    return Response(export_markdown(notes(token)), media_type="text/markdown; charset=utf-8")
