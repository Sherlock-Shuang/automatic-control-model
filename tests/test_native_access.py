import base64
import hashlib
import hmac
import json
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.native import create_app
from backend.services import course_activity as activity_module


def bearer(role, origin, secret, expires):
    def encode(raw):
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    claims = encode(json.dumps({"r": role, "a": origin, "e": expires}).encode())
    return "Bearer " + claims + "." + encode(hmac.new(secret.encode(), claims.encode(), hashlib.sha256).digest())


def test_classroom_mount_requires_its_own_origin_and_unexpired_role(monkeypatch):
    student = "https://student.example.edu"
    teacher = "https://teacher.example.edu"
    for role, origin in (("STUDENT", student), ("TEACHER", teacher)):
        monkeypatch.setenv("COURSE_NATIVE_" + role + "_ORIGIN", origin)
        monkeypatch.setenv("COURSE_NATIVE_" + role + "_SECRET", role)
    app = FastAPI()
    native = create_app()
    native.add_api_route("/student/check", lambda: {"ok": True})
    app.mount("/course-native", native)
    client = TestClient(app)
    url = "/course-native/student/check"
    token = bearer("student", student, "STUDENT", int(time.time()) + 180)
    assert client.get(url).status_code == 401
    assert client.get(url, headers={"Origin": teacher, "Authorization": token}).status_code == 401
    headers = {"Origin": student, "Authorization": token}
    assert client.get(url, headers=headers).json() == {"ok": True}
    assert client.get("/course-native/teacher/materials", headers=headers).status_code == 401
    expired = bearer("student", student, "STUDENT", int(time.time()) - 1)
    assert client.get(url, headers={"Origin": student, "Authorization": expired}).status_code == 401
    response = client.options(url, headers={"Origin": student, "Access-Control-Request-Method": "POST",
                                            "Access-Control-Request-Headers": "Authorization,Idempotency-Key"})
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == student


def test_native_draining_signals_safe_retry_only_before_serving_authenticated_requests(monkeypatch):
    origins = {"student": "https://student.example.edu", "teacher": "https://teacher.example.edu"}
    for role, origin in origins.items():
        monkeypatch.setenv(f"COURSE_NATIVE_{role.upper()}_ORIGIN", origin)
        monkeypatch.setenv(f"COURSE_NATIVE_{role.upper()}_SECRET", role)
    monkeypatch.setenv("COURSE_QUEUE_SECRET", "local-test")
    now = [0]
    activity = activity_module.CourseActivity(clock=lambda: now[0])
    monkeypatch.setattr(activity_module, "course_activity", activity)
    app = create_app()
    writes = []
    app.add_api_route("/student/write", lambda: writes.append(1), methods=["POST"])
    client = TestClient(app)
    origin = origins["student"]
    headers = {"Origin": origin, "Authorization": bearer("student", origin, "student", int(time.time()) + 180)}
    now[0] = 400
    assert client.post("/student/write", headers={"Origin": origin}).status_code == 401
    assert client.options("/student/write", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}).is_success
    token = activity.claim(lambda: False)["token"]
    response = client.post("/student/write", headers=headers)
    assert response.status_code == 503 and response.headers["X-Course-Draining"] == "1"
    assert "X-Course-Draining" in response.headers["Access-Control-Expose-Headers"]
    assert response.headers["Access-Control-Allow-Origin"] == origin and not writes
    activity.cancel(token)
    assert client.post("/student/write", headers=headers).is_success and writes == [1]
