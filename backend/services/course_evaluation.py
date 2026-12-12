"""Local classroom evaluation samples and teacher judgements."""

from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3


SCHEMA = "course.qa-evaluation.v1"
MODES = {"model": "模型问答", "local": "本地摘答", "fallback": "模型失败后摘答",
         "calculated": "公式计算", "guide": "课程知识点讲解", "teacher": "教师讲解"}
JUDGEMENTS = {"grounded": "回答有据", "hallucinated": "含无依据的断言", "abstained": "未给出实质回答"}
CORRECTNESS = {"correct": "正确", "partial": "部分正确", "incorrect": "错误"}
BROWSER_TIMING_SCOPE = "submit-to-visible-v1"


def _dump(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def _string(value, limit, required=False):
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError("样本字段为空、格式不对或内容过长。")
    return value


def _sources(raw, limit):
    if not isinstance(raw, list) or len(raw) > limit:
        raise ValueError("请检查样本中的检索片段数量。")
    result = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("检索片段格式不正确。")
        clean = {}
        for key in ("id", "kind", "title", "chapter", "location", "time_range", "excerpt"):
            if entry.get(key) is not None:
                clean[key] = _string(entry[key], 30000 if key == "excerpt" else 500)
        for key in ("page", "slide", "slide_number", "unit", "start_ms", "end_ms"):
            if entry.get(key) is not None:
                if type(entry[key]) is not int or entry[key] < 0:
                    raise ValueError("来源中的页码或时间格式不正确。")
                clean[key] = entry[key]
        if not clean.get("excerpt") and not any(k in clean for k in ("page", "slide", "slide_number", "location", "time_range")):
            raise ValueError("来源缺少摘录或可供核对的位置。")
        result.append(clean)
    return result


def _browser_timing(raw, status):
    if not isinstance(raw, dict) or raw.get("scope") != BROWSER_TIMING_SCOPE:
        raise ValueError("浏览器计时来源或版本不符。")
    first, complete = raw.get("first_visible_ms"), raw.get("complete_visible_ms")
    for value in (first, complete):
        if value is not None and (type(value) is not int or not 0 <= value <= 86_400_000):
            raise ValueError("浏览器计时必须为有效毫秒数或空值。")
    if complete is not None and (status != "ok" or (first is not None and first > complete)):
        raise ValueError("请核对浏览器首段及完整回答的计时顺序和完成状态。")
    if first is not None or complete is not None:
        return {"scope": BROWSER_TIMING_SCOPE, "first_visible_ms": first, "complete_visible_ms": complete}


def read_samples(data):
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("每份评测文件最多 8 MB。")
    try:
        raw = json.loads(data.decode("utf-8-sig"))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("无法读取 JSON，请使用学生端导出的问答评测文件。") from exc
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError("文件格式不符，请从学生端导出问答评测样本。")
    rows = raw.get("samples")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 500:
        raise ValueError("一份文件应含 1–500 道问答。")
    samples = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("问答样本格式不正确。")
        sid = row.get("id")
        if not isinstance(sid, str) or not re.fullmatch(r"[0-9a-zA-Z_-]{1,128}", sid) or sid in seen:
            raise ValueError("样本编号缺失、重复或格式不正确。")
        seen.add(sid)
        mode, status = row.get("mode"), row.get("status")
        if mode not in tuple(MODES) or status not in ("ok", "error"):
            raise ValueError("请标明实际回答模式和完成状态。")
        elapsed = row.get("elapsed_ms")
        if not (elapsed is None and status == "error"):
            if type(elapsed) not in (float, int) or not 0 <= elapsed <= 86_400_000 or not math.isfinite(elapsed):
                raise ValueError("已完成的问答必须包含有效的实测完整耗时（毫秒）。")
        sample = {"id": sid, "question": _string(row.get("question"), 40000, True),
                  "answer": _string(row.get("answer", ""), 200000, status == "ok"), "mode": mode,
                  "status": status, "elapsed_ms": elapsed, "sources": _sources(row.get("sources"), 3)}
        sample["answer_sources"] = _sources(row.get("answer_sources", sample["sources"]), 30)
        if mode == "model" and row.get("model_route") in ("regular", "qwen-flash"):
            sample["model_route"] = row["model_route"]
        if row.get("browser_timing") is not None:
            timing = _browser_timing(row["browser_timing"], status)
            if timing:
                sample["browser_timing"] = timing
        samples.append(sample)
    return samples


class EvaluationStore:
    def __init__(self, path=None):
        default = Path(__file__).resolve().parents[2] / "output" / "course-evaluation" / "teacher.sqlite3"
        self.path = Path(path or os.getenv("COURSE_EVALUATION_DATABASE") or default)

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.executescript("""
            CREATE TABLE IF NOT EXISTS samples (
                id TEXT PRIMARY KEY, sample TEXT NOT NULL, review TEXT, revision INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS groupset (
                id TEXT PRIMARY KEY, label TEXT NOT NULL, members TEXT NOT NULL
            );
        """)
        return db

    def import_file(self, data, filename):
        samples = read_samples(data)
        return self.import_samples(samples, filename)

    def import_samples(self, samples, filename):
        """Import canonical rows from read_samples or the closed lesson's consent store."""
        if not samples:
            raise ValueError("没有可导入的问答。")
        ids = sorted(s["id"] for s in samples)
        group = sha256(_dump(ids).encode()).hexdigest()
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for sample in samples:
                encoded = _dump(sample)
                old = db.execute("SELECT sample FROM samples WHERE id=?", (sample["id"],)).fetchone()
                if not old:
                    db.execute("INSERT INTO samples (id,sample) VALUES (?,?)", (sample["id"], encoded))
                elif old[0] != encoded:
                    # A reopened chat on a different device has no local timing.
                    # Only enrich a matching sample, never replace its review.
                    previous = json.loads(old[0])
                    observed = previous.pop("browser_timing", {})
                    incoming = dict(sample)
                    new_observed = incoming.pop("browser_timing", {})
                    if _dump(previous) != _dump(incoming):
                        raise ValueError("同一编号已对应另一条问答，请核对导出文件。")
                    if not new_observed:
                        continue
                    for key, value in new_observed.items():
                        if value is not None:
                            if observed.get(key) is not None and observed[key] != value:
                                raise ValueError("同一问答的浏览器计时不一致，请核对原始记录。")
                            observed[key] = value
                    previous["browser_timing"] = _browser_timing(observed, previous["status"])
                    db.execute("UPDATE samples SET sample=? WHERE id=?", (_dump(previous), sample["id"]))
            db.execute("INSERT OR IGNORE INTO groupset VALUES (?,?,?)", (
                group, Path(filename).name[:160], _dump(ids)))
        return group

    def groups(self):
        if not self.path.exists():
            return {}
        with closing(self._connect()) as db:
            return dict(db.execute("SELECT id,label FROM groupset ORDER BY rowid DESC"))

    def rows(self, group=None):
        if not self.path.exists():
            return []
        with closing(self._connect()) as db:
            sql = "SELECT sample,review,revision FROM samples"
            if group:
                sql += " WHERE id IN (SELECT j.value FROM groupset, json_each(groupset.members) j WHERE groupset.id=?)"
            rows = db.execute(sql + " ORDER BY rowid", (group,) if group else ())
            return [dict(json.loads(sample), review=json.loads(review) if review else None, revision=revision)
                    for sample, review, revision in rows]

    def review(self, sid, revision, relevance, judgement, correctness=None, comment=None):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT sample,revision,review FROM samples WHERE id=?", (sid,)).fetchone()
            if not row or row[1] != revision:
                raise ValueError("记录已更新，请刷新后再核对。")
            sample = json.loads(row[0])
            if (sample["status"] != "ok" or judgement not in JUDGEMENTS or len(relevance) != len(sample["sources"])
                    or any(type(v) is not bool for v in relevance)):
                raise ValueError("请逐条判断相关性，并给出本题的回答结论。")
            # Older interfaces only send relevance and grounding. Preserve the
            # independent answer check unless this reply is now an abstention.
            old = json.loads(row[2]) if row[2] else {}
            record = {"relevance": relevance, "judgement": judgement}
            if correctness is None:
                correctness = old.get("correctness", "") if judgement != "abstained" else ""
            if correctness:
                if correctness not in CORRECTNESS or judgement == "abstained":
                    raise ValueError("请只对实质回答判断正误。")
                record["correctness"] = correctness
            comment = old.get("comment", "") if comment is None else comment.strip()
            if len(comment) > 500:
                raise ValueError("核对说明最多 500 字。")
            if comment:
                record["comment"] = comment
            db.execute("UPDATE samples SET review=?,revision=revision+1 WHERE id=?", (_dump(record), sid))


def answer_quality(rows):
    """A relevant or fully sourced answer can still contain a calculation error."""
    marked = [s["review"] for s in rows if s["status"] == "ok" and s.get("review")
              and s["review"]["judgement"] != "abstained"]
    counts = {key: sum(r.get("correctness") == key for r in marked) for key in CORRECTNESS}
    assessed = sum(counts.values())
    return {**counts, "assessed": assessed, "unassessed": len(marked) - assessed}


def metrics(rows):
    completed = [s for s in rows if s["status"] == "ok"]
    reviewed = [s["review"] for s in completed if s.get("review")]
    substantive = [r for r in reviewed if r["judgement"] != "abstained"]
    timings = [s["browser_timing"] for s in completed if (s.get("browser_timing") or {}).get("scope") == BROWSER_TIMING_SCOPE]
    first = [t["first_visible_ms"] for t in timings if t.get("first_visible_ms") is not None]
    visible = [t["complete_visible_ms"] for t in timings if t.get("complete_visible_ms") is not None]
    return {
        "samples": len(rows), "completed": len(completed), "failed": len(rows) - len(completed),
        "reviewed": len(reviewed), "pending": len(completed) - len(reviewed),
        "hits": sum(any(r["relevance"]) for r in reviewed),
        "relevant_slots": sum(sum(r["relevance"]) for r in reviewed), "slots": 3 * len(reviewed),
        "unsupported": sum(r["judgement"] == "hallucinated" for r in substantive),
        "substantive": len(substantive), "abstained": len(reviewed) - len(substantive),
        "mean_complete_ms": sum(s["elapsed_ms"] for s in completed) / len(completed) if completed else None,
        "browser_first_count": len(first), "browser_complete_count": len(visible),
        "mean_browser_first_ms": sum(first) / len(first) if first else None,
        "mean_browser_complete_ms": sum(visible) / len(visible) if visible else None,
    }
