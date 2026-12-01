"""The student can read the teacher's published data with an empty local volume."""
import io
import wave
from urllib.parse import urlsplit
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.course_library_gate import app
from backend.services import course_materials, course_video, material_retrieval, remote_library as library
from test_chat_ui import offline_models, run_app


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    teacher_db = str(tmp_path / "teacher.sqlite")
    teacher_audio = str(tmp_path / "recordings")
    caption = "第一讲.vtt"
    source = "WEBVTT\n\n00:02.000 --> 00:03.500\n閉環反饋\n\n00:03.500 --> 00:07.000\n第二句讲解。"
    data = "第一段。\n\n闭环反馈用于控制。".encode()
    model = Mock()
    model.embed_documents.side_effect = lambda texts: [[1., 0.] for _ in texts]
    model.embed_query.return_value = [1., 0.]
    monkeypatch.setattr(material_retrieval, "encoder", lambda _: model)
    with monkeypatch.context() as env:
        env.setenv("COURSE_MATERIALS_DATABASE", teacher_db)
        env.setenv("COURSE_TRANSCRIPTS_DIR", teacher_audio)
        key, _ = course_materials.publish("讲义.md", data)
        course_video.save_transcript(caption, source.encode())
        with wave.open(str(tmp_path / "recordings/第一讲.wav"), "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(8000 * 2 * 8))
        material_retrieval.build_index()
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "empty.sqlite"))
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path / "empty"))
    monkeypatch.setenv("COURSE_LIBRARY_ORIGIN", "https://teacher.example.test/_course")
    monkeypatch.setenv("COURSE_LIBRARY_TOKEN", "synthetic-library-token")

    with TestClient(app) as client:
        def dispatch(method, url, *, headers, params, json, follow_redirects, trust_env, timeout):
            assert follow_redirects is False and trust_env is False
            parsed = urlsplit(url)
            assert parsed.netloc == "teacher.example.test" and parsed.path.startswith("/_course/")
            with monkeypatch.context() as env:
                env.setenv("COURSE_MATERIALS_DATABASE", teacher_db)
                env.setenv("COURSE_TRANSCRIPTS_DIR", teacher_audio)
                return client.request(method, parsed.path.removeprefix("/_course"), params=params, json=json,
                                      headers=headers, follow_redirects=False)
        monkeypatch.setattr(httpx, "request", dispatch)
        yield key, data, model, client


def test_published_files_search_cues_and_playback(hosted):
    key, data, model, _ = hosted
    assert not course_materials.catalog() and not course_video.course_recordings()
    assert library.catalog() == [[key, "讲义.md", ".md", 2]]
    assert library.original(key) == ("讲义.md", ".md", data)
    assert library.original("missing") is None
    assert library.unit_source(key, 2)["excerpt"] == "闭环反馈用于控制。"
    assert library.unit_source(key, 3) is None
    assert library.search_materials("闭环反馈", limit=40, semantic=False)[0]["unit"] == 2
    videos, extra = library.answer_sources("闭环反馈")
    assert videos[0]["start_ms"] == 2000 and any(row["kind"] == "material" for row in extra)
    model.embed_query.assert_called_once()
    record, = library.course_recordings()
    assert [c.text for c in record.cues] == ["闭环反馈", "第二句讲解。"]
    first = record.source(record.cues[0])
    assert first["time_range"] == "00:02–00:03.5"
    previous, following = library.adjacent_video_sources(first)
    assert previous is None and following["start_ms"] == 3500
    name, data = library.playable_media(first)
    assert name == "第一讲.wav"
    with wave.open(io.BytesIO(data)) as audio:
        assert audio.getnframes() / audio.getframerate() == 8
    assert library.playable_media({**first, "digest": "0" * 64}) is None


def test_gated_health_feedback_and_published_routes_only(hosted, monkeypatch):
    _, _, _, client = hosted
    assert library.request_json("GET", "/healthz") == {"status": "ok"}
    for path in ["/healthz", "/recordings", "/materials", "/feedback/ABCD"]:
        assert client.get(path).status_code == 401
    assert client.get("/api/tasks", headers={"Authorization": "Bearer synthetic-library-token"}).status_code == 404
    assert client.get("/openapi.json").status_code == 404
    monkeypatch.delenv("COURSE_LIBRARY_TOKEN")
    assert client.get("/healthz").status_code == 503
    with pytest.raises(library.LibraryUnavailable):
        library.course_recordings()


def test_student_workspace_opens_cited_teacher_material_from_an_empty_local_volume(offline_models, hosted, monkeypatch):
    key, _, _, _ = hosted
    monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    student = run_app()
    student.chat_input[0].set_value("闭环反馈")
    run_app(student)
    answer = student.session_state["messages"][-1]
    slide = next(s for s in answer["sources"] if s.get("material_id") == key and s["unit"] == 2)
    student.button(key="source_1_" + slide["id"]).click()
    run_app(student)
    assert any("讲义第 2 段" in c.value for c in student.caption)
    assert any("闭环反馈用于控制。" in c.value for c in student.markdown)
    student.button(key="close_reader").click().run()
    student.button(key="nav_library").click().run()
    student.radio(key="library_scope").set_value("课堂转写").run()
    student.button(key="library_cue_0").click().run()
    assert any("课堂字幕" in c.value for c in student.markdown) and student.get("audio")
    student.button(key="reader_next_cue").click().run()
    assert student.session_state["course_reader"]["excerpt"] == "第二句讲解。"


@pytest.mark.parametrize("origin", [
    "http://public.example/_course", "https://x:pass@teacher.example", "https://teacher.example/?token=x",
    "https://teacher.example/../admin", "http://teacher.railway.internal.outside.example",
])
def test_invalid_base_never_receives_a_token(origin, monkeypatch):
    monkeypatch.setenv("COURSE_LIBRARY_ORIGIN", origin)
    monkeypatch.setenv("COURSE_LIBRARY_TOKEN", "private")
    wire = Mock(side_effect=AssertionError)
    monkeypatch.setattr(httpx, "request", wire)
    with pytest.raises(library.LibraryUnavailable):
        library.course_recordings()
    wire.assert_not_called()


@pytest.mark.parametrize("origin", ["http://teacher.railway.internal/_course", "http://127.0.0.1:8100", "https://teacher.test"])
def test_redirect_never_forwards_credentials_or_falls_back(origin, monkeypatch):
    monkeypatch.setenv("COURSE_LIBRARY_ORIGIN", origin)
    monkeypatch.setenv("COURSE_LIBRARY_TOKEN", "private")
    wire = Mock(return_value=httpx.Response(307, headers={"Location": "https://elsewhere.test"}))
    monkeypatch.setattr(httpx, "request", wire)
    with pytest.raises(library.LibraryUnavailable):
        library.course_recordings()
    assert wire.call_args.args[1] == origin + "/recordings"
    assert not wire.call_args.kwargs["follow_redirects"] and wire.call_count == 1


def test_wrong_route_is_distinct_from_missing_material(monkeypatch):
    monkeypatch.setenv("COURSE_LIBRARY_ORIGIN", "https://teacher.example/wrong")
    monkeypatch.setenv("COURSE_LIBRARY_TOKEN", "private")
    monkeypatch.setattr(httpx, "request", Mock(return_value=httpx.Response(404, json={"detail": "Not Found"})))
    with pytest.raises(library.LibraryUnavailable):
        library.catalog()
    with pytest.raises(library.LibraryUnavailable):
        library.original("example")
