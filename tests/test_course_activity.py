import asyncio
import hashlib
import hmac
import json
import time
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import queue_worker
from backend.services import course_activity as activity_module
from backend.services.course_activity import CourseActivity, TrackCourseWork


def test_active_upload_and_stream_are_protected_through_last_send():
    timer = Mock(return_value=0)
    activity = CourseActivity(clock=timer)

    async def exercise():
        waiting_for_body = asyncio.Event()
        allow_body = asyncio.Event()
        sending_last_chunk = asyncio.Event()
        allow_send = asyncio.Event()

        async def receive():
            waiting_for_body.set()
            await allow_body.wait()
            return {"type": "http.request", "body": b"question"}

        async def send(event):
            if event.get("body") == b"final":
                sending_last_chunk.set()
                await allow_send.wait()

        async def answer(scope, receive, send):
            await receive()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"first", "more_body": True})
            await send({"type": "http.response.body", "body": b"final"})

        task = asyncio.create_task(TrackCourseWork(answer, activity=activity)({"type":"http"}, receive, send))
        await waiting_for_body.wait()
        timer.return_value = 700
        assert activity.claim(lambda: False)["state"] == "busy"
        allow_body.set()
        await sending_last_chunk.wait()
        timer.return_value = 1400
        assert activity.claim(lambda: False)["state"] == "busy"
        allow_send.set()
        await task
        assert activity.claim(lambda: False) == {"state": "busy", "retry_after": 300}
        timer.return_value = 1700
        claim = activity.claim(lambda: False)
        assert claim["state"] == "draining"
        assert not activity.admit()
        assert not activity.admit(legacy=True)
        assert activity.touch()["state"] == "draining"
        assert "token" not in activity.claim(lambda: False)
        activity.cancel("wrong")
        assert not activity.admit()
        activity.cancel(claim["token"])
        assert activity.touch()["state"] == "ready"
    asyncio.run(exercise())


def test_idle_claim_rechecks_activity_after_probe_and_recovers_abandoned_drains(monkeypatch):
    timer = Mock(return_value=0)
    activity = CourseActivity(clock=timer)
    timer.return_value = 500

    def incoming_during_probe():
        assert activity.admit()
        activity.finish()
        return False

    assert activity.claim(incoming_during_probe)["state"] == "busy"
    timer.return_value = 1000
    assert activity.claim(lambda: True)["state"] == "busy"
    assert activity.admit(legacy=True)
    monkeypatch.setattr(activity_module, "legacy_connected", lambda: True)
    timer.return_value = 1500
    assert activity.claim(lambda: False)["state"] == "busy"
    monkeypatch.setattr(activity_module, "legacy_connected", lambda: False)
    timer.return_value = 2000
    assert activity.claim(lambda: False)["state"] == "draining"
    timer.return_value = 2121
    assert activity.admit()
    activity.finish()


def test_idle_control_requires_signed_body_and_current_runtime(monkeypatch):
    monkeypatch.setenv("COURSE_QUEUE_SECRET", "local-test-key")
    monkeypatch.setenv("COURSE_RUNTIME_SESSION_ID", "new-session")
    timer = Mock(return_value=0)
    activity = CourseActivity(clock=timer)
    monkeypatch.setattr(queue_worker, "course_activity", activity)
    monkeypatch.setattr(queue_worker.grading_batches, "has_pending_work", lambda: False)
    app = FastAPI()
    app.include_router(queue_worker.router, prefix="/course-jobs")
    client = TestClient(app)
    url = "/course-jobs/idle"

    def post(command, *, operation="idle"):
        raw = json.dumps(command).encode()
        issued = str(int(time.time()))
        signed = issued.encode() + b"\n" + operation.encode() + b"\n" + raw
        signature = hmac.new(b"local-test-key", signed, hashlib.sha256).hexdigest()
        return client.post(url, content=raw, headers={"X-Course-Issued": issued, "X-Course-Signature": signature})

    command = {"action": "claim", "sessionId": "new-session"}
    timer.return_value = 600
    assert client.post(url, json=command).status_code == 401
    assert client.post("/course-jobs/step", json={}).status_code == 401
    assert post(command, operation="step").status_code == 401
    assert post({**command, "sessionId": "retired-session"}).status_code == 409
    response = post(command)
    assert response.json()["state"] == "draining"
    assert post({**command, "action": "touch"}).json()["state"] == "draining"
    assert post({**command, "action": "cancel", "token": response.json()["token"]}).is_success
    assert post({**command, "action": "touch"}).json()["state"] == "ready"
    monkeypatch.delenv("COURSE_RUNTIME_SESSION_ID")
    assert post(command).status_code == 409
