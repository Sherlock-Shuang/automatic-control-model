from dotenv import load_dotenv
from contextlib import asynccontextmanager
from pathlib import Path
import os
from hmac import compare_digest
from threading import Thread

# 1. 优先加载环境变量 (必须在导入 homework 之前，否则 ai_pipeline 获取不到 key)
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from starlette.datastructures import Headers
from backend.api import homework
from backend.services.course_activity import TrackCourseWork, course_activity, draining_response
import uvicorn

@asynccontextmanager
async def lifespan(_app):
    if (os.getenv("COURSE_SHORT_ANSWERS") == "1" and os.getenv("COURSE_NATIVE_STUDENT_ORIGIN")
            and os.getenv("COURSE_ANSWER_MODE", "").lower() != "local"):
        from backend.services.course_answer import prepare_question_resources
        Thread(target=prepare_question_resources, name="course-readers", daemon=True).start()
    yield


app = FastAPI(title="自动控制原理作业辅助批改", version="2.0.0", lifespan=lifespan)

if os.getenv("COURSE_QUEUE_SECRET"):
    app.add_middleware(TrackCourseWork, tracked=lambda path: path.startswith("/api/"))


@app.get("/course-internal/legacy", include_in_schema=False)
def legacy_admission():
    # The sandbox Caddy reaches this internal path after legacy role authentication.
    if os.getenv("COURSE_RUNTIME_SESSION_ID") and not course_activity.admit(legacy=True):
        return draining_response()
    return Response(status_code=204)


class GradingServiceAccess:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        token = os.getenv("HOMEWORK_API_TOKEN")
        if scope["type"] == "http" and token and scope["path"] not in {"/", "/healthz"}:
            scheme, _, credential = Headers(scope=scope).get("authorization", "").partition(" ")
            if (scheme.lower() != "bearer" or not credential.strip()
                    or not compare_digest(credential.encode("utf-8"), token.encode("utf-8"))):
                response = JSONResponse({"detail": "需要教师服务凭据。"}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"})
                return await response(scope, receive, send)
        return await self.app(scope, receive, send)


app.add_middleware(GradingServiceAccess)


app.include_router(homework.router, prefix="/api", tags=["homework"])
if os.getenv("COURSE_QUEUE_SECRET"):
    from backend.api.queue_worker import router as queue_router
    app.include_router(queue_router, prefix="/course-jobs", include_in_schema=False)
if all(os.getenv(f"COURSE_NATIVE_{role}_ORIGIN") for role in ("STUDENT", "TEACHER")):
    from backend.native import create_app
    app.mount("/course-native", create_app())


@app.get("/")
@app.api_route("/healthz", methods=["GET", "HEAD"], include_in_schema=False)
def health_check():
    return {"status": "ok", "message": "Autocontrol AI Assistant Backend Running"}


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
