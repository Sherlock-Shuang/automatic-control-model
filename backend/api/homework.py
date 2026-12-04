"""Local homework API with shared grading, recoverable reports, and teacher review."""
import asyncio
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import RLock
from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from PIL.Image import DecompressionBombError
from pydantic import ValidationError

from backend.models.schemas import (
    BatchGradingResponse, BatchGradingSummary, GradingReportResponse,
    ReviewRequest, RubricDraftRequest, RubricDraftResponse, SavedTask, TaskCreateRequest,
)
from backend.services.grading import (
    MAX_FILE_BYTES, ReferenceTranscriptionError, grade_submission, preview_reference, transcribe_teacher_document,
)
from backend.services.pdf_utils import extract_student_id_from_filename
from backend.services import assignment_files, grading_batches, grading_requests, report_store
from backend.services.grade_export import grade_csv
from backend.services.rubric_draft import prepare_rubric

router = APIRouter()
IdempotencyKey = Annotated[str | None, Header(alias="Idempotency-Key", min_length=1, max_length=255)]
_tasks_lock = RLock()
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASKS_FILE = Path(os.getenv("HOMEWORK_TASKS_PATH", "").strip() or "output/tasks.json").expanduser()
if not TASKS_FILE.is_absolute():
    TASKS_FILE = PROJECT_ROOT / TASKS_FILE


def load_tasks():
    if not TASKS_FILE.exists():
        return {}
    data = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    return {tid: SavedTask.model_validate(value) for tid, value in data.items()}


tasks_db = load_tasks()


def save_tasks(tasks=None):
    current = tasks_db if tasks is None else tasks
    report_store.atomic_write_json(TASKS_FILE, {
        key: value.model_dump(mode="json") for key, value in current.items()
    })


def _get_task(task_id):
    if task_id not in tasks_db:
        raise HTTPException(status_code=404, detail="任务不存在，请先创建作业规则。")
    return tasks_db[task_id]


def _batch_call(fn, *args):
    try:
        return fn(*args)
    except grading_batches.GradingBatchError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.put("/tasks/{task_id}/batches/{batch_id}")
def create_grading_batch(task_id: str, batch_id: UUID, manifest: grading_batches.BatchManifest):
    return _batch_call(grading_batches.create, _get_task(task_id), str(batch_id), manifest)


@router.put("/tasks/{task_id}/batches/{batch_id}/files/{index}")
async def upload_grading_batch_file(task_id: str, batch_id: UUID, index: int, file: UploadFile = File(...)):
    data = await _read_upload(file)
    return await asyncio.to_thread(_batch_call, grading_batches.upload, task_id, str(batch_id), index, file.filename, data)


@router.get("/tasks/{task_id}/batches")
def list_grading_batches(task_id: str):
    _get_task(task_id)
    return _batch_call(grading_batches.list_batches, task_id)


@router.get("/tasks/{task_id}/batches/{batch_id}")
def grading_batch_detail(task_id: str, batch_id: UUID):
    return _batch_call(grading_batches.get_batch, task_id, str(batch_id))


async def _read_upload(file):
    if Path(file.filename or "").suffix.lower() not in {".jpg", ".jpeg", ".png", ".pdf"}:
        raise HTTPException(status_code=422, detail="仅支持 JPG、PNG 和 PDF。")
    data = await file.read(MAX_FILE_BYTES + 1)
    if not data or len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="文件不能为空且不能超过 20 MB。")
    return data


def _upload_signature(upload):
    """Fingerprint even invalid files without retaining a complete batch in RAM."""
    digest = sha256()
    stream = upload.file
    stream.seek(0)
    try:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    finally:
        stream.seek(0)
    return [upload.filename, digest.hexdigest()]


async def _reserve(key, payload, *, snapshot_task=None):
    try:
        return await asyncio.to_thread(grading_requests.reserve, key, payload, snapshot_task)
    except grading_requests.RequestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


async def _teacher_document(file: UploadFile, *, question: bool):
    data = await _read_upload(file)
    try:
        draft, page_count = await transcribe_teacher_document(data, file.filename or "", question=question)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ReferenceTranscriptionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"draft": draft, "page_count": page_count}


@router.post("/standard_answer/transcribe")
async def transcribe_reference(file: UploadFile = File(...)):
    return await _teacher_document(file, question=False)


@router.post("/assignment/transcribe")
async def transcribe_assignment(file: UploadFile = File(...)):
    return await _teacher_document(file, question=True)


@router.post("/assignment/preview")
async def reference_preview(file: UploadFile = File(...)):
    data = await _read_upload(file)
    try:
        image = await asyncio.to_thread(preview_reference, data, file.filename)
    except (OSError, ValueError, RuntimeError, DecompressionBombError) as exc:
        raise HTTPException(422, "原件首页无法读取，请检查图片或 PDF 后再上传。") from exc
    return Response(image, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/assignment/rubric-draft", response_model=RubricDraftResponse)
async def draft_rubric(request: RubricDraftRequest):
    return await prepare_rubric(request.question_text, request.standard_answer)


def _save_task(task, uploads, request=None):
    with _tasks_lock:
        return _write_task(task, uploads, request)


def _write_task(task, uploads, request):
    if not task.question_text.strip():
        raise HTTPException(status_code=422, detail="请填写具体题干、参数与已知条件。")
    previous = tasks_db.get(task.task_id)
    receipts = dict(getattr(previous, "save_receipts", {}))
    if request and request.key in receipts:
        return receipts[request.key]
    originals = dict(getattr(previous, "originals", {}))
    originals.update({kind: item for kind, (item, _) in uploads.items()})
    result = {"message": "Task created successfully", "task_id": task.task_id}
    if originals:
        result["originals"] = {kind: item.filename for kind, item in originals.items()}
    if request:
        receipts[request.key] = result
    saved = SavedTask(**task.model_dump(), originals=originals, save_receipts=receipts)
    updated = dict(tasks_db)
    updated[task.task_id] = saved
    created_files = []
    try:
        for item, data in uploads.values():
            path = assignment_files.retain(TASKS_FILE.parent / "assignment-originals", item, data)
            if path:
                created_files.append(path)
        save_tasks(updated)
    except OSError as exc:
        for path in created_files:
            path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="任务未保存，请检查本地存储权限。") from exc
    tasks_db[task.task_id] = saved
    return result


@router.post("/upload_task")
async def upload_task(task: TaskCreateRequest, idempotency_key: IdempotencyKey = None):
    request = await _reserve(idempotency_key, ["upload_task", task.model_dump()]) if idempotency_key else None
    return _save_task(task, {}, request)


@router.post("/upload_task_with_files")
async def upload_task_with_files(task_json: str = Form(...), question: UploadFile | None = File(None),
                                 answer: UploadFile | None = File(None), idempotency_key: IdempotencyKey = None):
    try:
        task = TaskCreateRequest.model_validate_json(task_json)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="请核对作业名称、标准答案和评分细则。") from exc
    files = {kind: file for kind, file in (("question", question), ("answer", answer)) if file is not None}
    request = None
    if idempotency_key:
        signatures = {kind: await asyncio.to_thread(_upload_signature, file) for kind, file in files.items()}
        request = await _reserve(idempotency_key, ["upload_task_with_files", task.model_dump(), signatures])
        receipt = getattr(tasks_db.get(task.task_id), "save_receipts", {}).get(request.key)
        if receipt:
            return receipt
    uploads = {}
    for kind, file in files.items():
        data = await _read_upload(file)
        try:
            original = await asyncio.to_thread(assignment_files.describe, data, file.filename)
        except (OSError, RuntimeError, ValueError, DecompressionBombError) as exc:
            raise HTTPException(status_code=422, detail=f"原件无法读取：{file.filename}") from exc
        uploads[kind] = (original, data)
    return _save_task(task, uploads, request)


@router.get("/tasks")
async def list_tasks():
    return {"tasks": [{
        "task_id": task.task_id, "title": task.title, "rubric_count": len(task.rubric),
        "total_points": sum(item.points for item in task.rubric),
        "ready_for_grading": bool(task.question_text.strip()),
        **({"originals": {kind: item.filename for kind, item in task.originals.items()}}
           if getattr(task, "originals", {}) else {}),
    } for task in tasks_db.values()]}


@router.get("/tasks/{task_id}", response_model=TaskCreateRequest)
async def get_task(task_id: str):
    return _get_task(task_id)


@router.get("/tasks/{task_id}/originals/{kind}", response_class=FileResponse)
def get_task_original(task_id: str, kind: Literal["question", "answer"]):
    original = getattr(_get_task(task_id), "originals", {}).get(kind)
    if original is None:
        raise HTTPException(status_code=404, detail="此作业尚未保留对应的原件。")
    path = TASKS_FILE.parent / "assignment-originals" / original.digest
    if not assignment_files.matches(path, original.digest):
        raise HTTPException(status_code=404, detail="作业原件缺失或完整性校验失败。")
    return FileResponse(path, filename=original.filename, media_type=original.mime,
                        content_disposition_type="inline", headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})


@router.get("/tasks/{task_id}/teaching-summary")
def task_teaching_summary(task_id: str):
    _get_task(task_id)
    return report_store.teaching_summary(task_id)


@router.get("/tasks/{task_id}/grades.csv", response_class=Response)
def export_task_grades(task_id: str):
    task = _get_task(task_id)
    try:
        reports, failures, pending = report_store.grade_snapshot(task_id)
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=500, detail="无法读取完整成绩记录，请检查本地报告目录。") from exc
    filename = "".join("_" if ch in '<>:"/\\|?*' or ord(ch) < 32 else ch for ch in task.title[:65])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    label = "处理中" if pending else "成绩表"
    return Response(
        grade_csv(reports, failures, task_title=task.title), media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(f"{filename}_{label}_{stamp}.csv", safe=""),
                 "X-Course-Grade-Pending": str(pending), "X-Course-Grade-Reports": str(len(reports)),
                 "Cache-Control": "no-store"},
    )


async def _grade_file(task, data, filename, student_id, request, index):
    return await grading_requests.grade_file(task, data, filename, student_id, request, index, grade_submission)


async def _grading_request(key, endpoint, task_id, files, student_id=None):
    if not key:
        return None, _get_task(task_id)
    signatures = [await asyncio.to_thread(_upload_signature, file) for file in files]
    request = await _reserve(key, [endpoint, task_id, student_id, signatures],
                             snapshot_task=lambda: _get_task(task_id).model_dump(exclude={"save_receipts", "originals"}))
    return request, TaskCreateRequest.model_validate(request.task)


async def _grade_homework_generator(task, student_id, file_bytes, filename, request):
    yield "PROGRESS: 正在核对题干、识别作答并校验评分依据；不确定的结果将转为待复核。\n"
    try:
        async with grading_requests.serialize(request):
            report = await _grade_file(task, file_bytes, filename, student_id, request, 0)
        yield f"RESULT: {report.model_dump_json()}\n"
    except ValueError:
        yield "ERROR: 文件或批改数据无效，请检查后重试。\n"
    except Exception:
        yield "ERROR: 批改或报告保存失败，请检查服务配置和本地存储后重试。\n"


@router.post("/grade_homework")
async def grade_homework(
    task_id: str = Form(...), student_id: str = Form(""), image: UploadFile = File(...),
    idempotency_key: IdempotencyKey = None,
):
    student_id = student_id.strip() or extract_student_id_from_filename(image.filename or "")
    request, task = await _grading_request(idempotency_key, "grade_homework", task_id, [image], student_id)
    data = await _read_upload(image)
    return StreamingResponse(
        _grade_homework_generator(task, student_id, data, image.filename or "", request),
        media_type="text/plain",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/grade_homework_batch", response_model=BatchGradingResponse)
async def grade_homework_batch(task_id: str = Form(...), files: list[UploadFile] = File(...),
                              idempotency_key: IdempotencyKey = None):
    if not files or len(files) > 100:
        raise HTTPException(status_code=422, detail="每批请上传 1 至 100 份文件。")
    request, task = await _grading_request(idempotency_key, "grade_homework_batch", task_id, files)
    async with grading_requests.serialize(request):
        return await _grade_batch(task, files, request)


async def _grade_batch(task, files, request):
    task_id = task.task_id
    results, errors = [], []
    retryable = False
    # Files are processed in order; the grading workflow bounds page concurrency.
    for index, file in enumerate(files):
        filename = file.filename or "unknown"
        student_id = extract_student_id_from_filename(filename)
        try:
            data = await _read_upload(file)
            report = await _grade_file(task, data, filename, student_id, request, index)
            results.append(report)
            continue
        except HTTPException as exc:
            retryable = retryable or exc.status_code >= 500
            errors.append({"filename": filename, "student_id": student_id, "error": exc.detail})
        except Exception:
            retryable = True
            errors.append({"filename": filename, "student_id": student_id,
                           "error": "批改或报告保存失败，请检查服务和文件后重试。"})
        if request:
            errors[-1]["report_id"] = request.report_id(index)
    scores = [r.total_score for r in results if r.status in {"graded", "reviewed"}
              and r.total_score is not None]
    history_warning = None
    if errors or request:
        try:
            await asyncio.to_thread(report_store.save_batch_failures, task_id, errors,
                                    batch_id=request.key if request else None)
        except OSError:
            retryable = True
            history_warning = "失败文件清单未写入作业历史，请下载本批成绩表保留记录。"
    summary = BatchGradingSummary(
        task_id=task_id, total_students=len(files), graded_students=len(scores),
        needs_review_students=sum(r.status == "needs_review" for r in results),
        failed_students=len(errors),
        average_score=round(sum(scores) / len(scores), 2) if scores else None,
        max_score=max(scores) if scores else None, min_score=min(scores) if scores else None,
        errors=errors,
        history_warning=history_warning,
    )
    response = BatchGradingResponse(summary=summary, results=results)
    if retryable and request:
        return JSONResponse(response.model_dump(mode="json"), status_code=503, headers={"Retry-After": "1"})
    return response


@router.get("/reports")
async def reports():
    return {"reports": await asyncio.to_thread(report_store.list_reports)}


@router.get("/reports/{report_id}", response_model=GradingReportResponse)
async def report_detail(report_id: str):
    try:
        return await asyncio.to_thread(report_store.get_report, report_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="报告不存在或无法读取。") from exc


@router.post("/reports/{report_id}/review", response_model=GradingReportResponse)
async def review(report_id: str, request: ReviewRequest):
    try:
        return await asyncio.to_thread(report_store.review_report, report_id, request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="报告不存在。") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="复核结果保存失败，请重试。") from exc


@router.get("/reports/{report_id}/source")
async def report_source(report_id: str):
    try:
        path, filename = await asyncio.to_thread(report_store.get_source, report_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="原作业不存在或完整性校验失败。") from exc
    return FileResponse(path, filename=filename)
