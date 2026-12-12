"""Index local course transcripts and preserve the original words and time references."""

from dataclasses import dataclass, replace
from contextlib import closing
from functools import lru_cache
import hashlib
import html
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import sqlite3
import tempfile


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / "output" / "course-transcripts"
SUBTITLES = {".srt", ".vtt", ".json", ".md"}
AUDIO_MEDIA = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus"}
MEDIA = {".mp4", ".webm", ".mov", ".m4v"} | AUDIO_MEDIA


def archived_review_segments():
    """Read optional teacher-provided review ranges from the private course volume."""
    override = os.getenv("COURSE_REVIEW_INDEX")
    data = Path(os.getenv("COURSE_DATA_DIR") or DEFAULT_DIRECTORY.parent)
    path = Path(override) if override else data / "course-review" / "nyquist.json"
    if not override and not path.is_file():
        # Older local installations kept a list of individual matches beside the module.
        path = Path(__file__).with_name("data") / "nyquist_review.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if "recommendations" not in record and record.get("segments"):
        start, end = record["segments"][0][0], record["segments"][-1][1]
        record["recommendations"] = [[record["filename"], f"{start}–{end}"]]
    return record if record.get("recommendations") else None


MAX_BYTES = 12 * 1024 * 1024
CLOCK = r"(?:(?:\d{1,6}):)?(?:[0-5]\d):(?:[0-5]\d)[.,]\d{3}"
INTERVAL = re.compile(rf"({CLOCK})\s*-->\s*({CLOCK})(?:\s+[^\n]*)?")
TAGS = re.compile(r"</?(?:b|i|u|c|v|lang|ruby|rt)(?:[ .][^>]*)?>|<\d[\d:.]*>", re.I)
MARKDOWN_CLOCK = r"(?:\d{1,6}:)?[0-9]{1,6}:[0-5][0-9]"
MARKDOWN_CUE = re.compile(rf"(`?)\[视频时间\s+({MARKDOWN_CLOCK})\s*-\s*({MARKDOWN_CLOCK})\]\1\s+(.+)")


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    text: str


def _directory():
    return Path(os.environ.get("COURSE_TRANSCRIPTS_DIR") or DEFAULT_DIRECTORY).expanduser().resolve()


def _safe_name(value):
    return (isinstance(value, str) and value and len(value) <= 180 and not value.startswith(".")
            and not value.endswith((" ", ".")) and not re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
            and not PureWindowsPath(value).is_reserved() and Path(value).suffix.lower() in SUBTITLES)


def _clock_ms(value):
    parts = [int(part) for part in re.split(r"[:,.]", value)]
    if len(parts) == 3:
        parts.insert(0, 0)
    h, m, s, ms = parts
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def _label(ms):
    h, remainder = divmod(ms, 3_600_000)
    m, remainder = divmod(remainder, 60_000)
    s, milli = divmod(remainder, 1000)
    clock = f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
    return clock + (f".{milli:03d}".rstrip("0") if milli else "")


def _seconds_ms(number):
    if type(number) not in (float, int) or not 0 <= number < 360_000_000 or not math.isfinite(number):
        raise ValueError("字幕时间须为非负且有限的秒数。")
    return round(number * 1000)


def _markdown_time(clock):
    parts = [int(part) for part in clock.split(":")]
    if len(parts) == 3 and parts[1] > 59:
        raise ValueError("课堂转写的时间格式无效。")
    seconds = 0
    for part in parts:
        seconds = 60 * seconds + part
    return seconds * 1000


def _markdown_cues(contents):
    cues = []
    for number, raw in enumerate(contents.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith(("# ", "## ")):
            continue
        match = MARKDOWN_CUE.fullmatch(line)
        if not match:
            raise ValueError(f"课堂转写第 {number} 行缺少 [视频时间 起点-终点] 或原文。")
        _, start, end, text = match.groups()
        cues.append(Cue(_markdown_time(start), _markdown_time(end), text))
    return cues


def _recording_stem(path):
    # Several archived titles are generic ('video.m3u8'); only the filename
    # distinguishes the recording and can be used to pair local media.
    if path.suffix.lower() == ".md" and path.stem.lower().endswith("_mp4_script"):
        return path.stem[:-len("_mp4_script")]
    return path.stem


def _parse(name, data):
    if not _safe_name(name):
        raise ValueError("请使用普通文件名上传 SRT、VTT、Whisper JSON 或课堂转写 Markdown。")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("单个字幕文件应在 1 字节到 12 MB 之间。")
    try:
        contents = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    except UnicodeDecodeError:
        try:
            contents = data.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise ValueError("字幕编码无法读取，请另存为 UTF-8。") from exc
    contents = contents.replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    suffix = Path(name).suffix.lower()
    if suffix == ".md":
        cues = _markdown_cues(contents)
    elif suffix == ".json":
        try:
            payload = json.loads(contents)
        except (ValueError, RecursionError) as exc:
            raise ValueError("JSON 字幕格式无效。") from exc
        segments = payload.get("segments") if isinstance(payload, dict) else None
        if not isinstance(segments, list):
            raise ValueError("Whisper JSON 需要含 start、end、text 的 segments 数组。")
        for segment in segments:
            if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
                raise ValueError("Whisper 字幕缺少有效的分段文本。")
            cues.append(Cue(_seconds_ms(segment.get("start")), _seconds_ms(segment.get("end")), segment["text"].strip()))
    else:
        for block in re.split(r"\n[ \t]*\n", contents.strip()):
            lines = block.strip().split("\n")
            if re.match(r"^(WEBVTT|NOTE|STYLE|REGION)(?:\s|$)", lines[0]):
                continue
            position = 0 if "-->" in lines[0] else 1
            timing = INTERVAL.fullmatch(lines[position].strip()) if position < len(lines) else None
            if not timing:
                raise ValueError("字幕段缺少有效的起止时间，请核对原文件。")
            content = html.unescape(TAGS.sub("", " ".join(lines[position + 1:]))).strip()
            cues.append(Cue(*(_clock_ms(x) for x in timing.groups()), content))
    # The old Markdown exporter rounded times to whole seconds. Short spoken
    # phrases can therefore have equal endpoints; retain the original instant.
    if not cues or any(not c.text or c.end < c.start or (c.start == c.end and suffix != ".md") for c in cues):
        raise ValueError("字幕需包含非空文字和有效的起止时间。")
    return sorted(cues, key=lambda c: c.start)


def save_transcript(filename, data):
    """Publish a fully validated subtitle atomically without overwriting a different file."""
    cues = _parse(filename, data)
    root = _directory()
    root.mkdir(parents=True, exist_ok=True)
    target = root / filename
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as out:
            temp = Path(out.name)
            out.write(data)
        try:
            os.link(temp, target)
        except FileExistsError:
            if target.is_symlink() or target.stat().st_size != len(data) or target.read_bytes() != data:
                raise ValueError("课程目录已有同名且内容不同的字幕，请另命名后上传。") from None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return len(cues)


def _files():
    root = _directory()
    if not root.is_dir():
        return ()
    revisions = {}
    journal = root / ".subtitle-edits.sqlite3"
    if journal.is_file() and not journal.is_symlink():
        with closing(_journal(journal)) as db:
            revisions = dict(db.execute("SELECT name,MAX(id) FROM edits GROUP BY name"))
    files = []
    for path in root.iterdir():
        if _safe_name(path.name) and path.is_file() and not path.is_symlink():
            stat = path.stat()
            if 0 < stat.st_size <= MAX_BYTES:
                files.append((path, stat.st_mtime_ns, stat.st_size, revisions.get(path.name, 0)))
    return tuple(sorted(files))


def _passages(cues):
    current = cues[0]
    for following in cues[1:]:
        if (following.start - current.end <= 1500 and following.end - current.start <= 25_000
                and len(current.text) + len(following.text) <= 240):
            current = Cue(current.start, max(current.end, following.end), current.text + " " + following.text)
        else:
            yield current
            current = following
    yield current


@lru_cache(maxsize=1)
def _converter():
    from opencc import OpenCC
    return OpenCC("t2s")


def simplified(text):
    """Convert presentation text while keeping file names, hashes and timings intact."""
    return _converter().convert(text)


@dataclass(frozen=True)
class Recording:
    name: str
    title: str
    digest: str
    cues: tuple[Cue, ...]

    def source(self, cue):
        interval = _label(cue.start)
        if cue.start != cue.end:
            interval += "–" + _label(cue.end)
        return {"kind": "video", "title": self.title, "transcript": self.name,
                "digest": self.digest, "excerpt": cue.text, "start_ms": cue.start,
                "end_ms": cue.end, "time_range": interval}


@lru_cache(maxsize=64)
def _original(path, modified_ns, size):
    try:
        data = path.read_bytes()
        cues = _parse(path.name, data)
    except (OSError, ValueError):
        return None
    title = re.sub(r"__asr_[0-9a-f]{16}$", "", _recording_stem(path))
    return Recording(path.name, simplified(title), hashlib.sha256(data).hexdigest(),
                     tuple(Cue(c.start, c.end, simplified(c.text)) for c in cues))


def original_recording(name):
    if not _safe_name(name):
        return None
    path = _directory() / name
    if not path.is_file() or path.is_symlink():
        return None
    stat = path.stat()
    if not 0 < stat.st_size <= MAX_BYTES:
        return None
    return _original(path, stat.st_mtime_ns, stat.st_size)


def _journal(path):
    if path.is_symlink():
        raise ValueError("字幕校订目录无效。")
    db = sqlite3.connect(path, timeout=10)
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS edits(
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, base TEXT NOT NULL, digest TEXT NOT NULL,
            position INTEGER NOT NULL, text TEXT NOT NULL, UNIQUE(name, digest)
        )""")
    except sqlite3.Error:
        db.close()
        raise
    return db


def _apply_edits(db, raw, revision):
    # Only ever apply a correction to the exact original bytes its author saw.
    rows = db.execute("""SELECT digest,position,text FROM edits
        WHERE name=? AND base=? AND id<=? ORDER BY id""", (raw.name, raw.digest, revision))
    cues, digest = list(raw.cues), raw.digest
    for digest, index, text in rows:
        cues[index] = replace(cues[index], text=text)
    return replace(raw, cues=tuple(cues), digest=digest)


@lru_cache(maxsize=64)
def _read_recording(path, modified_ns, size, revision=0):
    raw = _original(path, modified_ns, size)
    if not revision or not raw:
        return raw
    with closing(_journal(path.parent / ".subtitle-edits.sqlite3")) as db:
        return _apply_edits(db, raw, revision)


def correct_cue(filename, digest, index, text):
    """Append one text edit. The uploaded file and every prior time interval stay intact."""
    raw = original_recording(filename)
    if not raw:
        raise ValueError("请选择一份已导入的字幕。")
    if type(index) is not int or not 0 <= index < len(raw.cues):
        raise ValueError("请重新选择要校订的字幕。")
    text = simplified(text.strip())
    if not text or len(text) > 3000:
        raise ValueError("每条字幕需包含 1 至 3000 字。")
    with closing(_journal(_directory() / ".subtitle-edits.sqlite3")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = _apply_edits(db, raw, 2**63 - 1)
        if current.digest != digest:
            raise ValueError("这份字幕刚被更新，请重新选择要校订的那一句。")
        if current.cues[index].text == text:
            return
        change = json.dumps([digest, index, text], ensure_ascii=False).encode("utf-8")
        updated = hashlib.sha256(change).hexdigest()
        db.execute("INSERT INTO edits(name,base,digest,position,text) VALUES(?,?,?,?,?)",
                   (filename, raw.digest, updated, index, text))


def course_recordings():
    """Local transcripts in natural filename order, including those without playable media."""
    def natural(file_spec):
        return [int(part) if i % 2 else part.casefold()
                for i, part in enumerate(re.split(r"(\d+)", file_spec[0].name))]

    return tuple(recording for spec in sorted(_files(), key=natural)
                 if (recording := _read_recording(*spec)) is not None)


def revision_path(root, name, digest):
    # Short file names also work under a deeply nested Windows installation.
    key = hashlib.sha256((name + ":" + digest).encode()).hexdigest()[:24]
    return root / ".asr" / (key + ".json")


def _cited_recording(source):
    name, digest = source.get("transcript"), source.get("digest")
    if not _safe_name(name) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return None
    root = _directory()
    journal = root / ".subtitle-edits.sqlite3"
    if journal.is_file() and not journal.is_symlink():
        with closing(_journal(journal)) as db:
            row = db.execute("SELECT id FROM edits WHERE name=? AND digest=?", (name, digest)).fetchone()
            if row:
                raw = original_recording(name)
                current = raw and _apply_edits(db, raw, row[0])
                return current if current and current.digest == digest else None
    # Support the original upload as well as pre-journal ASR archives.
    for path in (root / name, revision_path(root, name, digest)):
        try:
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
                continue
            stat = path.stat()
            if not 0 < stat.st_size <= MAX_BYTES:
                continue
            recording = _read_recording(path, stat.st_mtime_ns, stat.st_size)
            if recording and recording.digest == digest:
                if path.name == name:
                    return recording
                title = re.sub(r"__asr_[0-9a-f]{16}$", "", _recording_stem(Path(name)))
                return replace(recording, name=name, title=simplified(title))
        except OSError:
            continue
    return None


def adjacent_video_sources(source):
    """Step outside an exact cue or a group of indexed cues, on the same recording version."""
    recording = _cited_recording(source)
    if not recording:
        return None, None
    start, end = source.get("start_ms"), source.get("end_ms")
    if type(start) is not int or type(end) is not int or end < start:
        return None, None
    cues = recording.cues
    first = next((i for i, cue in enumerate(cues) if cue.start == start), None)
    if first is None:
        return None, None
    # Prefer the exact spoken line. Q&A citations can span multiple adjacent cues.
    exact = next((i for i in range(first, len(cues)) if cues[i].start == start and cues[i].end == end
                  and cues[i].text == source.get("excerpt")), None)
    if exact is not None:
        before, after = exact - 1, exact + 1
    else:
        before = first - 1
        after = next((i for i in range(first + 1, len(cues)) if cues[i].start >= end), len(cues))

    def lookup(index):
        return {"id": "V1", **recording.source(cues[index])} if 0 <= index < len(cues) else None

    return lookup(before), lookup(after)


@lru_cache(maxsize=1)
def _index(files):
    # Reuse the course lexical tokenizer and BM25 implementation. Transcript
    # times belong to their own records and never acquire textbook page numbers.
    from langchain_core.documents import Document
    from backend.services.course_retrieval import _BM25
    documents = []
    for spec in files:
        recording = _read_recording(*spec)
        if recording is not None:
            for cue in _passages(recording.cues):
                documents.append(Document(page_content=cue.text, metadata=recording.source(cue)))
    return _BM25(documents) if documents else None


_STOP = set("什么 哪些 怎么 为什么 为什么的 如何 怎样 这个 这些 这里 那个 是的 解释 问题 一下 关于 老师 讲解 视频 课堂 课程 给出 定义 教材 能否 请问 是什么 哪一个 的是 是否 哪个 了什么".split())


def _keywords(text):
    from backend.services.course_retrieval import _terms
    return {term for term in _terms(text) if len(term) >= 2 and term not in _STOP}


def retrieve_video_sources(query, limit=3):
    """Search installed transcripts and return grounded V-numbered time citations."""
    from backend.services.course_retrieval import topical_terms

    if limit <= 0:
        return []
    files = _files()
    if not files:
        return []
    query = _converter().convert(query)
    keywords = topical_terms(query) - _STOP
    index = _index(files) if keywords else None
    if not index:
        return []
    sources = []
    for doc in index.search(query, max(limit * 4, 12)):
        if len(keywords & _keywords(doc.page_content)) < max(1, len(keywords) * .35):
            continue
        sources.append({**doc.metadata, "id": f"V{len(sources) + 1}"})
        if len(sources) == limit:
            break
    return sources


def resolve_video_file(source):
    """Only return an unambiguous local video paired by basename with this subtitle version."""
    name = source.get("transcript")
    if not _safe_name(name):
        return None
    root = _directory()
    subtitle = root / name
    if not _cited_recording(source):
        return None
    videos = [p for p in root.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() in MEDIA
              and p.stem.casefold() == _recording_stem(subtitle).casefold()]
    return videos[0] if len(videos) == 1 else None
