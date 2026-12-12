"""Short-lived, origin- and role-bound access to the two independent course websites."""
import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from backend.services.course_activity import TrackCourseWork


def accepts_ticket(role, ui_origin, authorization, now):
    configured = os.getenv(f"COURSE_NATIVE_{role.upper()}_ORIGIN")
    secret = os.getenv(f"COURSE_NATIVE_{role.upper()}_SECRET")
    if not secret or not configured or ui_origin != configured or not authorization.startswith("Bearer "):
        return False
    value = authorization[7:]
    if len(value) > 1500 or value.count(".") != 1 or not value.isascii():
        return False
    body, signature = value.split(".")
    mac = hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest()
    expected = base64.urlsafe_b64encode(mac).rstrip(b"=").decode()
    if not hmac.compare_digest(expected, signature):
        return False
    try:
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        return (isinstance(claims, dict) and claims.get("r") == role and claims.get("a") == configured
                and type(claims.get("e")) is int and now < claims["e"] <= now + 300)
    except (ValueError, UnicodeDecodeError):
        return False


class ClassroomAccess:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"].removeprefix(scope.get("root_path", "")).lstrip("/")
        role = path.partition("/")[0]
        headers = Headers(scope=scope)
        if role not in ("student", "teacher") or not accepts_ticket(
            role, headers.get("origin", ""), headers.get("authorization", ""), time.time()
        ):
            response = JSONResponse({"detail": "请重新连接课程服务。"}, status_code=401,
                                    headers={"Cache-Control": "no-store"})
            return await response(scope, receive, send)
        return await self.app(scope, receive, send)


def create_app():
    from backend.api import homework, native_student, native_teacher

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.include_router(homework.router, prefix="/teacher/grading")
    app.include_router(native_student.router)
    app.include_router(native_teacher.router)
    if os.getenv("COURSE_QUEUE_SECRET"):
        app.add_middleware(TrackCourseWork)
    app.add_middleware(ClassroomAccess)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[os.environ[f"COURSE_NATIVE_{role}_ORIGIN"] for role in ("STUDENT", "TEACHER")],
        allow_methods=["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Classroom-Owner"],
        expose_headers=["Content-Disposition", "Content-Type", "X-Course-Filename", "X-Course-Pages", "Retry-After",
                        "X-Course-Grade-Pending", "X-Course-Grade-Reports",
                        "X-Course-Draining", "X-Course-Chat"],
        max_age=300,
    )
    return app
