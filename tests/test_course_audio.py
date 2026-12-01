import io
import shutil
from types import SimpleNamespace
import wave

import pytest

from backend.services import course_audio as audio
from backend.services.course_video import adjacent_video_sources, course_recordings, resolve_video_file


def synthetic_audio():
    result = io.BytesIO()
    with wave.open(result, "wb") as track:
        track.setparams((1, 2, 16000, 0, "NONE", ""))
        track.writeframes(b"\0\0" * 36000)
    return result.getvalue()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="local audio decoding needs ffmpeg")
def test_local_decode_stitches_absolute_timestamps_and_pairs_audio(tmp_path, monkeypatch):
    lib = tmp_path / "library"
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(lib))
    model_file = tmp_path / "model.pt"
    model_file.touch()
    monkeypatch.setenv("COURSE_WHISPER_MODEL_PATH", str(model_file))
    monkeypatch.setattr(audio, "_WINDOW_SECONDS", 1)
    calls = []

    class Model:
        device = SimpleNamespace(type="cpu")
        def transcribe(self, clip, **kwargs):
            calls.append(len(clip))
            return {"segments": [{"text": "负反馈", "start": 0, "end": 1.0}]}

    monkeypatch.setattr(audio, "_model", lambda *args: Model())
    data = synthetic_audio()
    first = audio.import_audio("课间讲评.wav", data)
    assert first.count == 3 and not first.reused
    assert audio.import_audio("课间讲评.wav", data).reused
    assert calls == [16000, 16000, 4000]
    record = course_recordings()[0]
    assert record.title == "课间讲评"
    source = record.source(record.cues[-1])
    assert source["start_ms"] == 2000 and source["end_ms"] == 2250
    playable = resolve_video_file(source)
    assert playable.suffix == ".mp3" and playable.stat().st_size > 100
    assert len(list(lib.iterdir())) == 2
    old_source = record.source(record.cues[0])
    audio.correct_cue(record.name, record.digest, 1, "系统中使用负反馈。")
    revised = course_recordings()
    assert len(revised) == 1
    assert revised[0].digest != record.digest and revised[0].cues[1].text == "系统中使用负反馈。"
    assert adjacent_video_sources(old_source)[1]["excerpt"] == "负反馈"
    assert resolve_video_file(old_source) == resolve_video_file(revised[0].source(revised[0].cues[0]))
    with pytest.raises(ValueError, match="刚被更新"):
        audio.correct_cue(record.name, record.digest, 2, "过期的编辑")


@pytest.mark.parametrize("name,data", [("../a.wav", b"a"), ("dir\\a.mp3", b"a"),
                                       ("a.md", b"x"), ("AUX.WAV", b"x"), ("a.ogg", b"")])
def test_bad_upload_never_published(name, data, tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        audio.import_audio(name, data)
    assert not list(tmp_path.iterdir())


def test_transcription_failure_keeps_library_unchanged(tmp_path, monkeypatch):
    def broken(source, audio, demuxer, progress):
        audio.write_bytes(b"temporary")
        raise ValueError("没有读到文字")
    monkeypatch.setattr(audio, "_transcribe", broken)
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        audio.import_audio("原理课.m4a", b"example")
    assert not list(tmp_path.iterdir())


def test_teacher_can_correct_subsecond_cue_without_changing_its_time(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path))
    def recognized(source, track, demuxer, progress):
        track.write_bytes(b"local test audio")
        return [{"start": .3, "end": .74, "text": "负反匮"}]
    monkeypatch.setattr(audio, "_transcribe", recognized)
    audio.import_audio("随堂录音.wav", b"local test bytes")
    app = AppTest.from_string("from frontend.course_audio_import import render_audio_import\nrender_audio_import()",
                              default_timeout=25)
    app.run()
    app.toggle(key="teacher_audio_edit").set_value(True).run()
    assert not app.exception
    app.text_area[0].input("负反馈")
    next(b for b in app.button if b.label == "保存校订").click().run()
    assert not app.exception
    cue = course_recordings()[0].cues[0]
    assert (cue.start, cue.end, cue.text) == (300, 740, "负反馈")
