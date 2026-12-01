"""Transcribe a lesson locally and publish a playable audio track with timestamped cues."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import sqlite3
import subprocess
import tempfile
from threading import Lock
from contextlib import closing

from backend.services.course_video import _directory, _parse, _safe_name, revision_path, save_transcript


DEMUXERS = {"mp3": "mp3", "wav": "wav", "flac": "flac", "m4a": "mov", "aac": "aac",
            "ogg": "ogg", "opus": "ogg", "mp4": "mov", "mov": "mov", "m4v": "mov", "webm": "matroska"}
MAX_UPLOAD = 256 * 1024 * 1024
_INFERENCE = Lock()
_SAMPLE_RATE = 16000
_WINDOW_SECONDS = 300


@dataclass(frozen=True)
class ImportedAudio:
    name: str
    subtitle: str
    count: int
    reused: bool


def model_path():
    override = os.getenv("COURSE_WHISPER_MODEL_PATH")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return Path(override).expanduser() if override else cache / "whisper" / "base.pt"


@lru_cache(maxsize=1)
def _model(checkpoint, modified):
    try:
        import whisper
    except ImportError as exc:
        raise ValueError("当前环境缺少 Whisper。请安装 requirements-transcription.txt 中的依赖。") from exc
    return whisper.load_model(str(checkpoint))


def _transcribe(source, audio, demuxer, progress):
    import numpy as np

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("本机未找到 FFmpeg，请先安装并将它加入 PATH。")
    checkpoint = model_path()
    if not checkpoint.is_file():
        raise ValueError("本机缺少 Whisper 权重。请安装 base.pt，或用 COURSE_WHISPER_MODEL_PATH 指定已有权重。")
    model = _model(checkpoint, checkpoint.stat().st_mtime_ns)
    # Decode only the selected local container. One pass writes an MP3 for playback and
    # streams bounded windows of PCM to Whisper. Both clocks start at the first sample.
    fmt = ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(_SAMPLE_RATE)]
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file,pipe",
           "-f", demuxer, "-i", str(source), *fmt, "-map_metadata", "-1", "-codec:a", "libmp3lame",
           "-b:a", "48k", str(audio), *fmt, "-codec:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
    segments = []
    samples = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
        try:
            while block := process.stdout.read(2 * _SAMPLE_RATE * _WINDOW_SECONDS):
                pcm = np.frombuffer(block, dtype="<i2").astype(np.float32) / 32768.0
                result = model.transcribe(pcm, language="zh", fp16=model.device.type == "cuda",
                                          initial_prompt="自动控制原理，传递函数、闭环系统、频率响应。", verbose=None)
                offset, duration = samples / _SAMPLE_RATE, len(pcm) / _SAMPLE_RATE
                for segment in result["segments"]:
                    start, end = max(0, segment["start"]), min(duration, segment["end"])
                    if round(start * 1000) < round(end * 1000) and segment["text"].strip():
                        segments.append({"start": round(offset + start, 3), "end": round(offset + end, 3),
                                         "text": segment["text"].strip()})
                samples += len(pcm)
                if progress:
                    progress(samples / _SAMPLE_RATE)
            if process.wait() != 0:
                raise ValueError("无法解码这份音视频，请确认能正常播放并含有音轨。")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if not segments:
        raise ValueError("录音中没有识别到可用的讲课文字。")
    return segments


def import_audio(filename, data, progress=None):
    extension = Path(filename).suffix.lower().lstrip(".")
    if (extension not in DEMUXERS or PureWindowsPath(filename).name != filename or filename.startswith(".")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', filename) or PureWindowsPath(filename).is_reserved()):
        raise ValueError("请选择普通文件名的课堂音频或视频。")
    if not data or len(data) > MAX_UPLOAD:
        raise ValueError("单份录音须在 1 字节至 256 MB 之间。")
    title = Path(filename).stem[:95]
    stem = f"{title}__asr_{hashlib.sha256(data).hexdigest()[:16]}"
    root = _directory()
    root.mkdir(parents=True, exist_ok=True)
    track, subtitle = root / (stem + ".mp3"), root / (stem + ".json")
    # Whisper is shared by classroom sessions within the Streamlit process. A retried
    # upload checks the pair again after waiting its turn and skips transcription.
    with _INFERENCE:
        if track.is_symlink() or subtitle.is_symlink():
            raise ValueError("课程音轨路径冲突，请改用其他文件名。")
        if track.is_file() and subtitle.is_file():
            count = len(_parse(subtitle.name, subtitle.read_bytes()))
            return ImportedAudio(title, subtitle.name, count, True)
        with tempfile.TemporaryDirectory(prefix=".audio-", dir=root) as tmp:
            source = Path(tmp) / ("source." + extension)
            audio = Path(tmp) / "playback.mp3"
            source.write_bytes(data)
            segments = _transcribe(source, audio, DEMUXERS[extension], progress)
            result = json.dumps({"segments": segments}, ensure_ascii=False).encode()
            _parse(subtitle.name, result)
            try:
                os.link(audio, track)
            except FileExistsError:
                if track.is_symlink() or not track.is_file():
                    raise ValueError("音轨文件名冲突。") from None
            try:
                count = save_transcript(subtitle.name, result)
            except ValueError:
                # A second process may have finished the same input first.
                if not subtitle.is_file() or subtitle.is_symlink():
                    raise
                count = len(_parse(subtitle.name, subtitle.read_bytes()))
            return ImportedAudio(title, subtitle.name, count, False)


def correct_cue(filename, digest, index, text):
    """Keep the cited revision before atomically publishing a teacher's text-only correction."""
    if not _safe_name(filename) or not re.fullmatch(r".+__asr_[a-f0-9]{16}\.json", filename):
        raise ValueError("请选择通过录音转写导入的字幕。")
    text = text.strip()
    if not text or len(text) > 3000:
        raise ValueError("每条字幕需包含 1 至 3000 字。")
    root = _directory()
    original = root / filename
    with closing(sqlite3.connect(root / ".audio-edits.sqlite3", timeout=10)) as lock, lock:
        lock.execute("BEGIN IMMEDIATE")
        if original.is_symlink() or not original.is_file():
            raise ValueError("原转写文件已不可用。")
        data = original.read_bytes()
        current_digest = hashlib.sha256(data).hexdigest()
        if current_digest != digest:
            raise ValueError("这份字幕刚被更新，请重新选择要校订的那一句。")
        doc = json.loads(data)
        segments = sorted(doc["segments"], key=lambda segment: segment["start"])
        if type(index) is not int or not 0 <= index < len(segments):
            raise ValueError("请重新选择要校订的字幕。")
        if segments[index]["text"] == text:
            return
        segments[index]["text"] = text
        revised = json.dumps(doc, ensure_ascii=False).encode()
        _parse(filename, revised)
        archived = revision_path(root, filename, current_digest)
        archived.parent.mkdir(parents=True, exist_ok=True)
        if not archived.exists():
            os.link(original, archived)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=root, delete=False, suffix=".tmp") as out:
                tmp = Path(out.name)
                out.write(revised)
            os.replace(tmp, original)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
