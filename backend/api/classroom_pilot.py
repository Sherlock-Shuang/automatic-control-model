"""Routes are included under independently authenticated /student and /teacher roles."""
from typing import Annotated, Literal

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from backend.services import classroom_pilot as service

student = APIRouter(prefix="/pilots")
teacher = APIRouter(prefix="/pilots")
Key = Annotated[str, Header(alias="X-Classroom-Owner")]
Mark = Annotated[int, Field(strict=True, ge=0, le=2)]
Answer = Annotated[str, Field(max_length=600)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Parameter(Input):
    z: float = Field(ge=.1, le=.9, strict=True)
    w: float = Field(ge=.5, le=5, strict=True)


class Setup(Input):
    title: str = Field(min_length=1, max_length=80)
    material: str = Field(min_length=1, max_length=140)
    version: str = Field(default="", max_length=60)
    pre: tuple[Parameter, Parameter]
    post: tuple[Parameter, Parameter]


class Join(Input):
    consent: StrictBool


class Paper(Input):
    stage: Literal["pre", "practice", "post"]
    answers: list[Answer] = Field(default_factory=list, max_length=3)


class Advance(Input):
    current: Literal["pre", "practice", "post", "review"]
    notes: str = Field(default="", max_length=600)
    expected: dict[str, Annotated[int, Field(strict=True, ge=0, le=2**31-1)]] = Field(max_length=7)


class Grades(Input):
    scores: tuple[Mark, Mark, Mark]
    version: int = Field(strict=True, ge=0)


def call(operation, *args):
    try:
        return operation(*args)
    except service.Problem as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@teacher.get("/template")
def get_template():
    return service.template(service.DEFAULT)


@teacher.post("/preview")
def preview(setup: Setup):
    return call(service.template, setup.model_dump(mode="json"))


@teacher.post("")
def start(setup: Setup, owner: Key):
    return call(service.Pilot().create, owner, setup.model_dump(mode="json"))


@teacher.get("/{code}")
def dashboard(code: str, owner: Key):
    return call(service.Pilot().dashboard, code.upper(), owner)


@teacher.post("/{code}/advance")
def advance(code: str, data: Advance, owner: Key):
    return call(service.Pilot().advance, code.upper(), owner, data.current, data.notes, data.expected)


@teacher.get("/{code}/papers")
def papers(code: str, owner: Key):
    return call(service.Pilot().papers, code.upper(), owner)


@teacher.put("/{code}/papers/{blind}")
def score(code: str, blind: str, data: Grades, owner: Key):
    return call(service.Pilot().mark, code.upper(), owner, blind, data.scores, data.version)


@teacher.get("/{code}/export/{kind}")
def export(code: str, owner: Key, kind: Literal["csv", "detail", "report"]):
    raw = call(service.Pilot().export, code.upper(), owner, kind)
    return Response(raw, media_type="text/markdown" if kind == "report" else "text/csv",
                    headers={"Cache-Control": "no-store", "Content-Disposition": "attachment"})


@teacher.delete("/{code}")
def remove(code: str, owner: Key):
    return call(service.Pilot().remove, code.upper(), owner)


@student.get("/{code}")
def status(code: str, participant: Key = ""):
    return call(service.Pilot().view, code.upper(), participant)


@student.post("/{code}/join")
def join(code: str, data: Join, participant: Key):
    if not data.consent:
        raise HTTPException(422, "参加前请确认已阅读试点说明。")
    return call(service.Pilot().join, code.upper(), participant)


@student.post("/{code}/submit")
def submit(code: str, data: Paper, participant: Key):
    return call(service.Pilot().submit, code.upper(), participant, data.stage, data.answers)


@student.delete("/{code}/participation")
def withdraw(code: str, participant: Key):
    return call(service.Pilot().withdraw, code.upper(), participant)
