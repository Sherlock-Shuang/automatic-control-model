"""Excel-readable gradebooks. One row represents one submitted file."""

import csv
from io import StringIO


def _text(value):
    text = "" if value is None else str(value)
    if text.startswith(("\t", "\r", "\n")) or text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def suggested_score(report):
    if report.get("status") == "graded":
        return report.get("total_score")
    if report.get("status") == "reviewed":
        if report.get("ai_total_score") is not None:
            return report["ai_total_score"]
        # Older reports may retain the first suggestion only in the review log.
        history = report.get("review_history") or []
        if history and history[0].get("previous_status") == "graded":
            return history[0].get("previous_score")
    return None


def grade_csv(reports, errors=(), *, task_title):
    """Encode both awarded zeroes and genuinely missing scores without conflating them."""
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(("作业名称", "学号", "答卷文件名", "状态", "满分", "AI建议分", "教师确认分", "说明", "报告编号"))
    for report in reports:
        status = report.get("status")
        score = report.get("total_score")
        if status == "reviewed" and score is not None:
            label = "教师已复核"
        elif status == "graded" and score is not None:
            label = "已有建议分"
        else:
            label = "待复核"
        notes = "；".join(report.get("review_reasons") or []) if label == "待复核" else ""
        writer.writerow((
            _text(task_title), _text(report.get("student_id")), _text(report.get("filename")), label,
            report.get("max_score"), suggested_score(report), score if status == "reviewed" else None,
            _text(notes), _text(report.get("report_id")),
        ))
    for failure in errors:
        writer.writerow((
            _text(task_title), _text(failure.get("student_id")), _text(failure.get("filename")),
            "处理失败", None, None, None, _text(failure.get("error")), "",
        ))
    return stream.getvalue().encode("utf-8-sig")
