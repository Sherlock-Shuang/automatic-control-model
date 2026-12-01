"""Durable request identity on the grading service's single-writer volume."""
import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from uuid import NAMESPACE_URL, uuid5

from backend.services import report_store
from backend.models.schemas import GradingReportResponse


class RequestConflict(ValueError):
    pass


_lock = Lock()
_active = {}


@dataclass(frozen=True)
class GradingRequest:
    directory: Path
    task: dict | None

    @property
    def key(self):
        return self.directory.name

    def report_id(self, position):
        return str(uuid5(NAMESPACE_URL, f"homework/{self.key}/{position}"))


def reserve(key, payload, snapshot_task=None):
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    signature = sha256(encoded.encode()).hexdigest()
    directory = Path(report_store.REPORTS_DIR) / "requests" / sha256(key.encode()).hexdigest()
    path = directory / "request.json"
    with _lock:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            record = {"signature": signature, "task": snapshot_task() if snapshot_task else None}
            report_store.atomic_write_json(path, record)
        if record["signature"] != signature:
            raise RequestConflict("该重试标识已用于另一份请求。")
    return GradingRequest(directory, record["task"])


@asynccontextmanager
async def serialize(request):
    # A disconnected waiter must never cancel the owner's work or block the event loop.
    if request is None:
        yield
        return
    while True:
        with _lock:
            waiting = _active.get(request.directory)
            if waiting is None:
                completed = _active[request.directory] = Future()
                break
        await asyncio.shield(asyncio.wrap_future(waiting))
    try:
        yield
    finally:
        with _lock:
            del _active[request.directory]
        completed.set_result(None)


async def grade_file(task, data, filename, student_id, request, index, grade):
    if request is None:
        report = await grade(task, data, filename, student_id)
        await asyncio.to_thread(report_store.save_submission, report, data, filename)
        return report
    report_id = request.report_id(index)
    try:
        return await asyncio.to_thread(report_store.get_report, report_id)
    except FileNotFoundError:
        pass
    draft = request.directory / f"{report_id}.draft.json"
    try:
        report = GradingReportResponse.model_validate_json(await asyncio.to_thread(draft.read_bytes))
    except FileNotFoundError:
        report = await grade(task, data, filename, student_id)
        report.report_id = report_id
        # Persist the model output first: recovery reuses it even if saving the original failed.
        await asyncio.to_thread(report_store.atomic_write_json, draft, report.model_dump(mode="json"))
    report = await asyncio.to_thread(report_store.save_submission, report, data, filename, recover=True)
    draft.unlink(missing_ok=True)
    return report
