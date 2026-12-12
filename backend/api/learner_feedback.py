"""Student feedback with optional, single-turn consent for the teacher's evaluation."""
import json
import re

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StrictBool

from backend.services import course_evaluation
from backend.services.classroom_feedback import ClassroomFeedback
from backend.services.course_chat import CourseChatStore
from frontend.math_rendering import renderable_math

router = APIRouter(prefix="/feedback")


class EvaluationConsent(BaseModel):
    consent: StrictBool
    chat: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    turn: int = Field(strict=True, ge=1, le=2**31-1)
    measurement: str = Field(pattern=r"^[0-9a-f]{32}$")
    browser_timing: dict | None = None


class FeedbackSubmission(BaseModel):
    receipt: str = Field(min_length=20, max_length=128)
    level: str = Field(max_length=30)
    rating: str = Field(default="未评价", max_length=30)
    location: str = Field(default="", max_length=180)
    note: str = Field(default="", max_length=500)
    example: tuple[str, str] | None = None
    evaluation: EvaluationConsent | None = None


def selected_sample(consent, example):
    if not consent or not consent.consent:
        return None
    selected = CourseChatStore().selected_text(consent.chat, consent.turn)
    if not selected or not example:
        raise ValueError("请先选中一条完整问答，再决定是否用于本次评测。")
    question, answer = selected
    measure = answer.get("measurement") or {}
    text = renderable_math(answer["content"])
    if (example != (question, text) or measure.get("id") != consent.measurement or measure.get("status") != "ok"):
        raise ValueError("这条问答与预览不一致，请重新选择。")
    fields = ("id","kind","title","chapter","excerpt","location","page","unit","time_range")
    sources = [{k: row[k] for k in fields if k in row} for row in answer.get("sources", [])]
    sample = {**measure, "question": question, "answer": text, "sources": sources[:3],
              "answer_sources": sources, "browser_timing": consent.browser_timing}
    raw = json.dumps({"schema":course_evaluation.SCHEMA, "samples":[sample]}, ensure_ascii=False)
    if consent.chat in raw or re.search(r"[?#&](?:amp;)?(?:chat|feedback_manage|pilot_manage|invite)=",raw):
        raise ValueError("问答含有私人链接，请只提交不含链接的意见。")
    return course_evaluation.read_samples(raw.encode("utf-8"))[0]


@router.get("/{code}")
def check_class(code: str):
    return ClassroomFeedback().student_view(code.upper())


@router.post("/{code}")
def submit_feedback(code: str, answer: FeedbackSubmission):
    if answer.example and any(len(part) > 1200 for part in answer.example):
        raise HTTPException(422, "每段问答摘录最多 1200 字。")
    try:
        sample = selected_sample(answer.evaluation, answer.example)
        ClassroomFeedback().submit(code.upper(), **answer.model_dump(exclude={"evaluation"}), evaluation=sample)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"saved": True}
