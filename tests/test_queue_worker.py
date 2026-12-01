import hashlib
import hmac
import json
import time
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import queue_worker
from backend.api.queue_worker import router
from backend.services import grading_batches
from backend.services.course_activity import CourseActivity


def test_queue_commands_are_scoped_to_one_operation_and_body(monkeypatch):
    monkeypatch.setenv("COURSE_QUEUE_SECRET", "server-side-test-secret")
    now = [0]
    activity = CourseActivity(clock=lambda: now[0])
    monkeypatch.setattr(queue_worker, "course_activity", activity)
    app = FastAPI()
    app.include_router(router, prefix="/course-jobs")
    client = TestClient(app)
    batch = str(uuid4())
    job = {"batchId": batch, "taskId": "作业", "generation": 0, "action": "submit"}
    body = json.dumps(job).encode()
    def signature(operation, timestamp):
        raw = f"{timestamp}\n{operation}\n".encode() + body
        return {"X-Course-Issued": str(timestamp),
                "X-Course-Signature": hmac.new(b"server-side-test-secret", raw, hashlib.sha256).hexdigest()}

    issued = int(time.time())
    validate = "/course-jobs/validate"
    step = "/course-jobs/step"
    assert client.post(step, content=body).status_code == 401
    assert client.post(step, content=body, headers=signature("validate", issued)).status_code == 401
    assert client.post(step, content=body + b" ", headers=signature("step", issued)).status_code == 401
    assert client.post(step, content=body, headers=signature("step", issued - 180)).status_code == 401
    def validate_job(*args):
        assert args == ("作业", batch, "submit", 0)
        return {"finished": False, "generation": 0}
    async def one(batch_id, generation):
        assert (batch_id, generation) == (batch, 0)
        now[0] += 600
        assert activity.claim(lambda: False)["state"] == "busy"
        return {"pending": True, "retry_after": 2}

    monkeypatch.setattr(grading_batches, "validate_dispatch", validate_job)
    monkeypatch.setattr(grading_batches, "prepare_dispatch", validate_job)
    monkeypatch.setattr(grading_batches, "run_one", one)
    assert client.post(validate, content=body, headers=signature("validate", issued)).json()["generation"] == 0
    assert client.post(step, content=body, headers=signature("step", issued)).json() == {"done": False, "retryAfter": 2}
    now[0] += 300
    assert client.post(step, content=body).status_code == 401
    assert activity.claim(lambda: False)["state"] == "draining"
    delayed = client.post(step, content=body, headers=signature("step", issued))
    assert delayed.status_code == 503 and delayed.headers["X-Course-Draining"] == "1"
