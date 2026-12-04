"""Teacher operations for the native web app, mounted behind the teacher role gate."""
from dataclasses import asdict
from pathlib import Path
from zipfile import BadZipFile

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, StrictBool

from backend.services import classroom_feedback as feedback
from backend.services import course_audio, course_evaluation, course_materials, course_video


router = APIRouter(prefix="/teacher")


def validated(operation, *args):
    try:
        return operation(*args)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except BadZipFile as exc:
        raise HTTPException(422, "课件文件损坏，请重新选择原文件。") from exc


def uploaded(file, limit):
    data = file.file.read(limit + 1)
    if not data or len(data) > limit:
        raise HTTPException(413, f"请选择非空文件，大小不超过 {limit // 1024**2} MB。")
    return data


@router.get("/materials")
def library():
    from backend.services.material_retrieval import index_count
    return {"materials": [dict(id=i, title=t, ext=e, pages=n) for i, t, e, n in course_materials.catalog()],
            "recordings": [dict(name=r.name, title=r.title, count=len(r.cues), digest=r.digest)
                           for r in course_video.course_recordings()], "indexed": index_count()}


def read_figure(data):
    from backend.services.course_images import prepare_image, read_question_image
    return read_question_image(prepare_image("课堂课件.png", data), "转写文字、公式和图中已标出的关系，保留公式编号。")


@router.post("/materials")
def publish_material(file: UploadFile = File(...), ocr: bool = Form(False)):
    identity, pages = validated(course_materials.publish, file.filename or "", uploaded(file, 50 * 1024**2),
                                read_figure if ocr else None)
    return {"id": identity, "pages": len(pages), "blank": sum(not page.strip() for page in pages)}


@router.get("/materials/{identity}/original")
def material_original(identity: str):
    from urllib.parse import quote
    row = course_materials.original(identity)
    if not row:
        raise HTTPException(404, "未找到课件。")
    title, _, contents = row
    return Response(contents, media_type="application/octet-stream",
                    headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(title, safe="")})


@router.get("/materials/{identity}/units/{unit}")
def material_unit(identity: str, unit: int):
    source = course_materials.unit_source(identity, unit)
    if source is None:
        raise HTTPException(404, "找不到这页课件。")
    return source


@router.post("/materials/index")
def update_index():
    from backend.services.material_retrieval import build_index
    total, changed = build_index()
    return {"total": total, "changed": changed}


@router.post("/subtitles")
def import_subtitle(file: UploadFile = File(...)):
    return {"count": validated(course_video.save_transcript, file.filename or "", uploaded(file, course_video.MAX_BYTES))}


@router.post("/audio")
def import_recording(file: UploadFile = File(...)):
    return asdict(validated(course_audio.import_audio, file.filename or "", uploaded(file, course_audio.MAX_UPLOAD)))


def recording(name):
    row = next((r for r in course_video.course_recordings() if r.name == name), None)
    if row is None:
        raise HTTPException(404, "未找到录音或字幕。")
    return row


@router.get("/recordings/{name}/cues")
def recording_cues(name: str):
    row = recording(name)
    playable = bool(row.cues and course_video.resolve_video_file(row.source(row.cues[0])))
    return {"digest": row.digest, "cues": [row.source(c) for c in row.cues], "playable": playable,
            "editable": "__asr_" in row.name and row.name.endswith(".json")}


@router.get("/recordings/{name}/media")
def recording_media(name: str):
    row = recording(name)
    media = row.cues and course_video.resolve_video_file(row.source(row.cues[0]))
    if not media:
        raise HTTPException(404, "该字幕尚未关联原录音。")
    return FileResponse(media)


class Correction(BaseModel):
    digest: str
    index: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=3000)


@router.post("/recordings/{name}/correct")
def correct(name: str, body: Correction):
    validated(course_audio.correct_cue, name, body.digest, body.index, body.text)
    return {"saved": True}


class Lesson(BaseModel):
    title: str = Field(min_length=1, max_length=100)


@router.post("/lessons")
def open_lesson(body: Lesson):
    code, owner = validated(feedback.ClassroomFeedback().open, body.title)
    return {"code": code, "owner": owner}


def round_data(owner):
    return validated(feedback.ClassroomFeedback().results, owner)


@router.get("/lesson")
def lesson(owner: str = Header(alias="X-Classroom-Owner")):
    row, entries = round_data(owner)
    return {"lesson": row, "entries": entries, "actions": feedback.ACTIONS}


class Arrangement(BaseModel):
    action: str
    announcement: str = Field(max_length=500)


@router.post("/lesson/publish")
def publish_arrangement(body: Arrangement, owner: str = Header(alias="X-Classroom-Owner")):
    validated(feedback.ClassroomFeedback().publish, owner, body.action, body.announcement)
    return {"saved": True}


@router.post("/lesson/close")
def close_lesson(owner: str = Header(alias="X-Classroom-Owner")):
    round_data(owner)
    feedback.ClassroomFeedback().close(owner)
    return {"closed": True}


class Mark(BaseModel):
    entry: int
    reviewed: bool


@router.post("/lesson/mark")
def mark(body: Mark, owner: str = Header(alias="X-Classroom-Owner")):
    validated(feedback.ClassroomFeedback().mark, owner, body.entry, body.reviewed)
    return {"saved": True}


@router.get("/lesson/export")
def export_feedback(owner: str = Header(alias="X-Classroom-Owner")):
    return Response(feedback.feedback_csv(*round_data(owner)), media_type="text/csv; charset=utf-8")


@router.post("/evaluations")
def evaluation_import(file: UploadFile = File(...)):
    group = validated(course_evaluation.EvaluationStore().import_file, uploaded(file, 8 * 1024**2),
                      Path(file.filename or "课堂问答.json").name)
    return {"group": group}


@router.get("/evaluations")
def evaluations(group: str | None = None, mode: str | None = None):
    store = course_evaluation.EvaluationStore()
    rows = store.rows(group)
    if mode:
        rows = [r for r in rows if r["mode"] == mode]
    return {"groups": store.groups(), "rows": rows, "metrics": course_evaluation.metrics(rows),
            "modes": course_evaluation.MODES, "judgements": course_evaluation.JUDGEMENTS}


class Judgement(BaseModel):
    revision: int = Field(ge=0)
    relevance: list[StrictBool] = Field(max_length=3)
    judgement: str


@router.post("/evaluations/{sid}/review")
def evaluate(sid: str, body: Judgement):
    validated(course_evaluation.EvaluationStore().review, sid, body.revision, body.relevance, body.judgement)
    return {"saved": True}
