"""Local report persistence; all generated data lives under ignored output/."""
import json
import hashlib
import os
from pathlib import Path
import tempfile
import threading
from uuid import UUID, uuid4

from backend.models.schemas import GradingReportItem, GradingReportResponse, ReviewRecord
from backend.services.grade_export import suggested_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"
_lock = threading.RLock()


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def _report_path(report_id):
    # A public report id must never become an arbitrary filesystem path.
    return Path(REPORTS_DIR) / f"{UUID(str(report_id))}.json"


def save_report(report):
    with _lock:
        atomic_write_json(_report_path(report.report_id), report.model_dump(mode="json"))


def save_submission(report, file_bytes, filename, *, recover=False):
    """Keep the exact input alongside its report for later teacher verification."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(name).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".pdf"}:
        raise ValueError("不支持的原作业格式")
    with _lock:
        if recover and _report_path(report.report_id).is_file():
            return get_report(report.report_id)
        folder = _report_path(report.report_id).with_suffix("")
        folder.mkdir(parents=True, exist_ok=True)
        source = folder / ("source" + suffix)
        # The report is the commit marker. Retry can repair an incomplete source
        # left by a stopped process, but never replace a committed report.
        with source.open("wb" if recover else "xb") as stream:
            stream.write(file_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        report.filename = name
        report.source_available = True
        report.source_sha256 = hashlib.sha256(file_bytes).hexdigest()
        save_report(report)
        return report


def get_source(report_id):
    report = get_report(report_id)
    suffix = Path(report.filename).suffix.lower()
    if not report.source_available or suffix not in {".jpg", ".jpeg", ".png", ".pdf"}:
        raise FileNotFoundError("原作业未保存")
    source = _report_path(report_id).with_suffix("") / ("source" + suffix)
    if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != report.source_sha256:
        raise FileNotFoundError("原作业缺失或完整性校验失败")
    return source, report.filename


def get_report(report_id):
    path = _report_path(report_id)
    return GradingReportResponse.model_validate_json(path.read_text(encoding="utf-8"))


def list_reports(limit=None, *, task_id=None, include_criteria=False):
    paths = sorted(Path(REPORTS_DIR).glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    reports = []
    for path in paths:
        if limit is not None and len(reports) >= limit:
            break
        try:
            report = GradingReportResponse.model_validate_json(path.read_text(encoding="utf-8"))
            if task_id is not None and report.task_id != task_id:
                continue
            summary = {
                "report_id": report.report_id, "created_at": report.created_at,
                "task_id": report.task_id, "student_id": report.student_id,
                "filename": report.filename, "source_available": report.source_available,
                "status": report.status, "total_score": report.total_score,
                "max_score": report.max_score,
            }
            if task_id is not None:
                summary["source_sha256"] = report.source_sha256
                summary["ai_total_score"] = suggested_score(report.model_dump(include={
                    "status", "total_score", "ai_total_score", "review_history",
                }))
                summary["review_reasons"] = report.review_reasons
                if include_criteria and report.status == "reviewed":
                    scores = {step.step_id: step.points_awarded for step in report.details}
                    summary["criteria"] = [(item.step_id, item.description, item.points, scores[item.step_id])
                                           for item in report.rubric if scores.get(item.step_id) is not None]
            reports.append(summary)
        except (ValueError, OSError):
            # A corrupt record can be flagged in the global list, but its task is unknown.
            if task_id is None:
                reports.append({"report_id": path.stem, "status": "unreadable",
                                "error": "本地报告文件损坏或无法读取"})
    return reports


def teaching_summary(task_id):
    reports = list_reports(task_id=task_id, include_criteria=True)
    groups = {}
    for report in reports:
        for step, label, maximum, score in report.get("criteria", []):
            group = groups.setdefault((step, label, maximum), {"count": 0, "lost": 0, "sum": 0.0})
            group["count"] += 1
            group["lost"] += int(score < maximum)
            group["sum"] += score
    rows = [{"step": step, "criterion": label, "maximum": maximum, "count": g["count"],
             "lost": g["lost"], "average": round(g["sum"] / g["count"], 2)}
            for (step, label, maximum), g in groups.items()]
    return {"reports": len(reports), "reviewed": sum(r["status"] == "reviewed" for r in reports),
            "criteria": sorted(rows, key=lambda r: (-r["lost"], r["step"]))}


def save_batch_failures(task_id, errors, *, batch_id=None):
    """A failed upload has no grade report; keep its filename and reason for exports."""
    if errors or batch_id:
        path = Path(REPORTS_DIR) / "failed-batches" / f"{batch_id or uuid4()}.json"
        with _lock:
            if not errors:
                path.unlink(missing_ok=True)
                return
            atomic_write_json(path, {"task_id": task_id, "errors": errors})


def task_grade_rows(task_id):
    from backend.services.grading_batches import task_failures

    with _lock:
        reports = list_reports(task_id=task_id)
        completed_ids = {report["report_id"] for report in reports}
        failures = []
        for path in sorted((Path(REPORTS_DIR) / "failed-batches").glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["task_id"] == task_id:
                failures.extend(error for error in record["errors"] if error.get("report_id") not in completed_ids)
        failures.extend(f for f in task_failures(task_id) if f["report_id"] not in completed_ids)
        papers = {}
        for report in reports:
            digest = report.get("source_sha256")
            key = (report["filename"], digest) if digest else report["report_id"]
            # Keep a teacher's confirmed grade until they also confirm the new revision.
            rank = (report["status"] == "reviewed", report["created_at"], report["report_id"])
            if key not in papers or papers[key][0] < rank:
                papers[key] = (rank, report)
        return [report for _, report in papers.values()], failures


def grade_snapshot(task_id):
    from backend.services.grading_batches import pending_files

    with _lock:
        pending = pending_files(task_id)
        reports, failures = task_grade_rows(task_id)
        return reports, failures, pending


def review_report(report_id, request):
    from decimal import Decimal

    with _lock:
        report = get_report(report_id)
        rubric = {item.step_id: item for item in report.rubric}
        ids = [item.step_id for item in request.scores]
        if len(ids) != len(set(ids)) or set(ids) != set(rubric):
            raise ValueError("复核必须为全部评分项各提供一次得分")
        for item in request.scores:
            if item.points_awarded > rubric[item.step_id].points:
                raise ValueError(f"评分项 {item.step_id} 超过该项满分")
        previous = {item.step_id: item for item in report.details}
        report.review_history.append(ReviewRecord(
            **request.model_dump(), previous_score=report.total_score, previous_status=report.status))
        scores = {item.step_id: item for item in request.scores}
        report.details = []
        for item in report.rubric:
            score = scores[item.step_id]
            old = previous.get(item.step_id)
            report.details.append(GradingReportItem(
                step_id=item.step_id, is_correct=score.points_awarded == item.points,
                points_awarded=score.points_awarded,
                student_step_description=old.student_step_description if old else "教师依据原作业复核",
                student_step_ids=old.student_step_ids if old else [],
                feedback=score.feedback or request.reason,
            ))
        report.total_score = float(sum(Decimal(str(item.points_awarded)) for item in request.scores))
        report.status = "reviewed"
        report.overall_feedback = f"教师复核完成：{request.reason}"
        # Original AI details and review reasons remain available as the audit trail.
        save_report(report)
        return report
