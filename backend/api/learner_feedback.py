"""The two student operations on the classroom store owned by the teacher service."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.classroom_feedback import ClassroomFeedback

router = APIRouter(prefix="/feedback")


class FeedbackSubmission(BaseModel):
    receipt: str = Field(min_length=20, max_length=128)
    level: str = Field(max_length=30)
    rating: str = Field(default="未评价", max_length=30)
    location: str = Field(default="", max_length=180)
    note: str = Field(default="", max_length=500)
    example: tuple[str, str] | None = None


@router.get("/{code}")
def check_class(code: str):
    return ClassroomFeedback().student_view(code.upper())


@router.post("/{code}")
def submit_feedback(code: str, answer: FeedbackSubmission):
    if answer.example and any(len(part) > 1200 for part in answer.example):
        raise HTTPException(422, "每段问答摘录最多 1200 字。")
    try:
        ClassroomFeedback().submit(code.upper(), **answer.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"saved": True}
