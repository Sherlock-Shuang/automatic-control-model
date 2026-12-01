"""Private API for the published course library on the teacher's volume."""
import hmac
import mimetypes
import os
from urllib.parse import quote

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from backend.api import learner_feedback
from backend.services import course_materials, course_video, material_retrieval


def require_token(authorization: str | None = Header(default=None)):
    token = os.environ.get("COURSE_LIBRARY_TOKEN")
    if not token:
        raise HTTPException(503, "课程资料服务尚未配置访问凭据。")
    expected = ("Bearer " + token).encode()
    if not hmac.compare_digest((authorization or "").encode(), expected):
        raise HTTPException(401, "课程资料访问凭据无效。", headers={"WWW-Authenticate": "Bearer"})


app = FastAPI(title="课程资料服务", docs_url=None, redoc_url=None, openapi_url=None,
              dependencies=[Depends(require_token)])
app.include_router(learner_feedback.router)


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.get("/materials")
def catalog():
    return course_materials.catalog()


@app.get("/materials/unit")
def unit(identity: str, unit: int):
    return course_materials.unit_source(identity, unit)


@app.get("/materials/original")
def original(identity: str):
    record = course_materials.original(identity)
    if record is None:
        raise HTTPException(404, "找不到这份课件。", headers={"X-Course-File": "missing"})
    name, _, data = record
    return Response(data, media_type=mimetypes.guess_type(name)[0] or "application/octet-stream",
                    headers={"X-Course-Filename": quote(name, safe=""), "Cache-Control": "private, no-store"})


class Search(BaseModel):
    query: str = Field(max_length=65_536)


class MaterialSearch(Search):
    limit: int = Field(default=3, ge=1, le=100)
    semantic: bool = True


@app.post("/materials/search")
def find_materials(body: MaterialSearch):
    return material_retrieval.search_materials(body.query, limit=body.limit, semantic=body.semantic)


@app.post("/search/answers")
def answer_sources(body: Search):
    return {"recordings": course_video.retrieve_video_sources(body.query),
            "materials": material_retrieval.search_materials(body.query, limit=5)}


@app.get("/recordings")
def recordings():
    # Compact time/text triples retain millisecond precision, including point cues.
    return [{"name": r.name, "title": r.title, "digest": r.digest,
             "cues": [(c.start, c.end, c.text) for c in r.cues]}
            for r in course_video.course_recordings()]


class Citation(BaseModel):
    transcript: str = Field(max_length=180)
    digest: str = Field(max_length=64)
    start_ms: int | None = None
    end_ms: int | None = None
    excerpt: str = ""


@app.post("/recordings/adjacent")
def adjacent(citation: Citation):
    return course_video.adjacent_video_sources(citation.model_dump())


@app.post("/recordings/media")
def media(citation: Citation):
    media = course_video.resolve_video_file(citation.model_dump())
    if media is None:
        raise HTTPException(404, "这份字幕没有对应的录音或视频。", headers={"X-Course-File": "missing"})
    return FileResponse(media, headers={"X-Course-Filename": quote(media.name, safe=""),
                                        "Cache-Control": "private, no-store"})
