import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.native_teacher import router
from backend.services import classroom_feedback as feedback
from backend.services import course_audio, course_evaluation, material_retrieval


@pytest.fixture
def client(tmp_path, monkeypatch):
    for key, name in (("COURSE_FEEDBACK_DATABASE", "feedback.db"), ("COURSE_MATERIALS_DATABASE", "assets.db"),
                      ("COURSE_TRANSCRIPTS_DIR", "recordings"), ("COURSE_EVALUATION_DATABASE", "evaluations.db")):
        monkeypatch.setenv(key, str(tmp_path / name))
    app = FastAPI()
    app.include_router(router)
    with TestClient(app, base_url="http://testserver/teacher/") as browser:
        yield browser


def test_teacher_files_cues_and_index(client, monkeypatch):
    text = "闭环控制\n\n反馈会改变系统的极点。".encode()
    posted = client.post("materials", files={"file": ("讲义.txt", text)})
    assert posted.status_code == 200 and posted.json()["pages"] == 2
    doc = posted.json()["id"]
    assert client.get("materials/" + doc + "/original").content == text
    second = client.get("materials/" + doc + "/units/2").json()
    assert (second["unit"], second["excerpt"]) == (2, "反馈会改变系统的极点。")
    assert client.get("materials/" + doc + "/units/3").status_code == 404
    assert client.get("materials/missing/units/1").status_code == 404
    sub = "1\n00:00:02,000 --> 00:00:05,000\n我们来看反馈系统\n".encode()
    assert client.post("subtitles", files={"file": ("课程.srt", sub)}).json() == {"count": 1}
    listed = client.get("materials").json()
    assert listed["materials"][0]["id"] == doc and listed["recordings"][0]["name"] == "课程.srt"
    cues = client.get("recordings/课程.srt/cues").json()
    assert cues["cues"][0]["start_ms"] == 2000 and not cues["playable"] and cues["editable"]
    edit = {"digest": cues["digest"], "index": 0, "text": "反馈系统的结构"}
    assert client.post("recordings/课程.srt/correct", json=edit).json() == {"saved": True}
    revised = client.get("recordings/课程.srt/cues").json()
    cue = revised["cues"][0]
    assert cue["start_ms"] == 2000 and cue["end_ms"] == 5000
    assert cue["original"] == "我们来看反馈系统" and cue["excerpt"] == edit["text"]
    assert revised["digest"] != cues["digest"]
    assert client.post("recordings/课程.srt/correct", json=edit).status_code == 422
    assert client.get("recordings/课程.srt/media").status_code == 404
    assert client.post("subtitles", files={"file": ("坏字幕.srt", b"no time")}).status_code == 422
    monkeypatch.setattr(material_retrieval, "build_index", lambda: (3, 2))
    assert client.post("materials/index").json() == {"total": 3, "changed": 2}


def test_audio_import_and_edit_preserves_cited_revision(client, tmp_path, monkeypatch):
    name = "反馈__asr_0123456789abcdef.json"
    source = json.dumps({"segments": [{"start": 0, "end": 1, "text": "闭环戏同"}]}).encode()
    def transcribe(filename, data):
        assert filename == "课堂.mp3" and data == b"audio fixture"
        from backend.services.course_video import save_transcript
        count = save_transcript(name, source)
        return course_audio.ImportedAudio("反馈", name, count, False)
    monkeypatch.setattr(course_audio, "import_audio", transcribe)
    assert client.post("audio", files={"file": ("课堂.mp3", b"audio fixture")}).json()["subtitle"] == name
    route = "recordings/" + name
    before = client.get(route + "/cues").json()
    assert before["editable"]
    edit = {"digest": before["digest"], "index": 0, "text": "闭环系统"}
    assert client.post(route + "/correct", json=edit).status_code == 200
    assert client.post(route + "/correct", json=edit).status_code == 422
    assert client.get(route + "/cues").json()["cues"][0]["excerpt"] == "闭环系统"


def test_teacher_classroom_with_actual_student_submission(client):
    session = client.post("lessons", json={"title": "时域分析"}).json()
    code, headers = session["code"], {"X-Classroom-Owner": session["owner"]}
    assert client.get("lesson", headers={"X-Classroom-Owner": code}).status_code == 422
    assert client.get("lesson").status_code == 422
    store = feedback.ClassroomFeedback()
    store.submit(code, "classroom-student-fixture", feedback.LEVELS[1], note="希望再讲一个例子")
    data = client.get("lesson", headers=headers).json()
    assert data["lesson"]["code"] == code and data["entries"][0]["note"] == "希望再讲一个例子"
    item = data["entries"][0]
    assert client.post("lesson/mark", headers=headers, json={"entry": item["id"], "reviewed": True}).is_success
    assert client.post("lesson/publish", headers=headers, json={"action": feedback.ACTIONS[1], "announcement": "下次上课讲解"}).is_success
    assert store.student_view(code)["announcement"] == "下次上课讲解"
    assert "希望再讲一个例子" in client.get("lesson/export", headers=headers).content.decode("utf-8-sig")
    assert client.post("lesson/close", headers=headers).is_success and store.student_view(code)["closed"]


def test_evaluation_import_is_idempotent_and_review_checks_revision(client):
    item = {"id": "q-1", "question": "什么是闭环？", "answer": "系统使用反馈。", "mode": "model", "status": "ok",
            "elapsed_ms": 420, "sources": [{"title": "教材", "page": 18, "excerpt": "闭环控制"}]}
    data = json.dumps({"schema": course_evaluation.SCHEMA, "samples": [item]}).encode()
    upload = {"file": ("评测.json", data)}
    identity = client.post("evaluations", files=upload).json()["group"]
    assert client.post("evaluations", files=upload).json()["group"] == identity
    assert client.get("evaluations", params={"mode": "local"}).json()["rows"] == []
    review = {"revision": 0, "relevance": [True], "judgement": "grounded"}
    assert client.post("evaluations/q-1/review", json=review).is_success
    assert client.post("evaluations/q-1/review", json=review).status_code == 422
    metrics = client.get("evaluations", params={"group": identity, "mode": "model"}).json()["metrics"]
    assert (metrics["hits"], metrics["reviewed"], metrics["mean_complete_ms"]) == (1, 1, 420)
    assert client.get("evaluations").json()["answer_quality"]["unassessed"] == 1
    checked = {**review, "revision": 1, "correctness": "partial", "comment": "漏写条件。"}
    url = "evaluations/q-1/review"
    assert client.post(url, json={**checked, "judgement": "abstained"}).status_code == 422
    assert client.post(url, json={**checked, "correctness": "auto"}).status_code == 422
    assert client.post(url, json=checked).is_success
    assert client.post(url, json={**review,"revision": 2}).is_success
    view = client.get("evaluations").json()
    assert view["answer_quality"] == {"correct":0, "partial":1, "incorrect":0, "assessed":1, "unassessed":0}
    assert view["rows"][0]["review"]["comment"] == "漏写条件。"
    assert client.post(url, json={**review, "revision":3, "judgement":"abstained"}).is_success
    assert client.get("evaluations").json()["answer_quality"]["assessed"] == 0
