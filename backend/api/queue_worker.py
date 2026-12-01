"""Signed service-only commands from the Vercel course broker."""
import asyncio
import hashlib
import hmac
import os
import time
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, ValidationError

from backend.services import grading_batches
from backend.services.course_activity import course_activity

router = APIRouter()


class Work(BaseModel):
    taskId: str = Field(min_length=1, max_length=120)
    batchId: UUID
    action: Literal["submit", "retry"]
    generation: int = Field(ge=0, strict=True)


class IdleControl(BaseModel):
    action: Literal["touch", "claim", "cancel"]
    sessionId: str = Field(min_length=1, max_length=160)
    token: str = Field(default="", pattern=r"^[a-zA-Z0-9_-]{0,64}$")


async def signed_body(request, operation):
    secret = os.getenv("COURSE_QUEUE_SECRET")
    issued = request.headers.get("X-Course-Issued", "")
    supplied = request.headers.get("X-Course-Signature", "")
    if (not secret or not issued.isascii() or not issued.isdecimal() or len(issued) > 12
            or not -15 <= time.time() - int(issued) <= 120):
        raise HTTPException(401, "需要有效的后台批改凭据。")
    body = await request.body()
    if len(body) > 4096:
        raise HTTPException(413)
    payload = f"{issued}\n{operation}\n".encode() + body
    expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    if not supplied.isascii() or not hmac.compare_digest(supplied, expected):
        raise HTTPException(401, "后台批改凭据无效。")
    return body


async def signed_work(request, operation):
    body = await signed_body(request, operation)
    try:
        message = Work.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(422, "批改任务格式有误。") from exc
    return message.taskId, str(message.batchId), message.action, message.generation


async def active_job(request: Request):
    job = await signed_work(request, request.scope["route"].name)
    if not course_activity.admit():
        raise HTTPException(503, "请重新连接课程服务。", headers={"Retry-After": "2", "X-Course-Draining": "1"})
    try:
        yield job
    finally:
        course_activity.finish()


@router.post("/idle")
async def idle(request: Request):
    body = await signed_body(request, "idle")
    try:
        command = IdleControl.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(422, "休眠请求格式有误。") from exc
    session = os.getenv("COURSE_RUNTIME_SESSION_ID")
    if not session or command.sessionId != session:
        raise HTTPException(409, "课程运行实例已更换。")
    if command.action == "touch":
        return course_activity.touch()
    if command.action == "cancel":
        if not command.token:
            raise HTTPException(422, "缺少休眠令牌。")
        return course_activity.cancel(command.token)
    return await asyncio.to_thread(course_activity.claim, grading_batches.has_pending_work)


@router.post("/validate")
async def validate(job=Depends(active_job)):
    try:
        return grading_batches.validate_dispatch(*job)
    except grading_batches.GradingBatchError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc


@router.post("/step")
async def step(job=Depends(active_job)):
    try:
        state = grading_batches.prepare_dispatch(*job)
        if state["finished"]:
            return {"done": True, "retryAfter": 0}
        outcome = await grading_batches.run_one(job[1], state["generation"])
        return {"done": not outcome["pending"], "retryAfter": outcome["retry_after"]}
    except grading_batches.GradingBatchError as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
