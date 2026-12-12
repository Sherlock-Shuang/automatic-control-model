import json
from io import BytesIO
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import fitz
from PIL import Image
import pytest

from backend.api import native_student as student
from backend.services import course_materials, course_video
from backend.services.classroom_feedback import ClassroomFeedback
from backend.services.course_chat import CourseChatStore


@pytest.fixture()
def classroom(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_CHAT_DATABASE", str(tmp_path / "chat.db"))
    monkeypatch.setenv("COURSE_FEEDBACK_DATABASE", str(tmp_path / "feedback.db"))
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "materials.db"))
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path / "recordings"))
    monkeypatch.delenv("COURSE_LIBRARY_ORIGIN", raising=False)
    monkeypatch.setenv("COURSE_ANSWER_MODE", "local")
    pdf = tmp_path / "book.pdf"
    with fitz.open() as document:
        for text in ["System stability", "Closed loop"]:
            document.new_page().insert_text((35, 42), text)
        document.save(pdf)
    monkeypatch.setattr(student.book, "ORIGINAL_PDF", pdf)
    monkeypatch.setattr(student.book, "course_page_text", lambda n: ["稳定性教材", "闭环控制"][n-1])
    monkeypatch.setattr(student.book, "course_outline", lambda: [])
    monkeypatch.setattr(student.book, "printed_page_number", lambda n: str(n))
    app = FastAPI()
    app.include_router(student.router)
    return TestClient(app), tmp_path


def events(response):
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def test_publish_read_cite_and_notes(classroom, monkeypatch):
    client, tmp = classroom
    name = "稳定性.srt"
    course_video.save_transcript(name, "1\n00:00:10,000 --> 00:00:15,000\n闭环系统稳定性。\n".encode())
    (tmp / "recordings" / "稳定性.mp3").write_bytes(b"test-audio")
    identity, _ = course_materials.publish("讲义.pdf", (tmp / "book.pdf").read_bytes())
    assert client.get("/student/book").json()["pages"] == 2
    for page in (1, 2):
        res = client.get(f"/student/book/pages/{page}")
        assert res.headers["content-type"] == "image/png" and res.content.startswith(b"\x89PNG")
    assert client.get("/student/book/pages/3").status_code == 404
    assert client.get("/student/materials").json()[0]["units"] == 2
    assert "Closed loop" in client.get(f"/student/materials/{identity}/units/2").json()["excerpt"]
    assert client.get(f"/student/materials/{identity}/original").content == (tmp / "book.pdf").read_bytes()
    record, = client.get("/student/recordings").json()
    params = {"name":name, "digest":record["digest"]}
    cue, = client.get("/student/recordings/cues", params=params).json()
    assert cue["start_ms"] == 10000
    assert client.get("/student/recordings/media", params=params).content == b"test-audio"
    token = client.post("/student/chats").json()["token"]
    route = "/student/chats/" + token
    monkeypatch.setattr(student.library, "answer_sources", lambda q: ([], []))
    monkeypatch.setattr(student.book, "search_book_passages", lambda q: [])
    ref = {**cue, "excerpt":"篡改的文字"}
    stream = events(client.post(route + "/answer", data={"question":"解释这句话","reference":json.dumps(ref)}))
    answer = stream[-1]["answer"]
    assert stream[0]["type"] == "status" and answer["measurement"]["status"] == "ok"
    assert answer["sources"][0]["excerpt"] == "闭环系统稳定性。"
    assert "篡改" not in str(answer)
    assert len(client.get(route).json()["messages"]) == 2
    assert client.post(route + "/notes", json={"turn":1}).json()["added"]
    assert client.post(route + "/notes", json={"source":{"turn":1, "id":"V1"}}).status_code == 200
    note = client.get(route + "/notes").json()[0]
    assert client.patch(route + "/notes/" + str(note["id"]), json={"title":"复习", "comment":"下次继续"}).is_success
    assert "下次继续" in client.get(route + "/notes/export").text
    fork = client.post(route + "/fork", json={"turn":1}).json()["token"]
    assert fork != token and len(client.get("/student/chats/" + fork).json()["messages"]) == 2
    assert client.get("/student/chats/" + fork + "/notes").json() == []
    assert client.delete(route + "/notes/" + str(note["id"])).is_success
    assert client.get("/student/chats/unknown").status_code == 404


def test_quoted_text_is_resolved_from_its_own_passage_for_chat_and_notes(classroom, monkeypatch):
    client, _ = classroom
    monkeypatch.setattr(student.book, "course_page_passages", lambda page: [
        {"page": page, "excerpt": "A closed loop has feedback.", "title": "教材", "bbox": [1, 2, 50, 60]},
        {"page": page, "excerpt": "A pole describes a mode."},
    ])
    monkeypatch.setattr(student.library, "answer_sources", lambda q: ([], []))
    monkeypatch.setattr(student.book, "search_book_passages", lambda q: [])
    route = "/student/chats/" + client.post("/student/chats").json()["token"]
    ref = {"kind": "book", "page": 2, "passage": 0, "quote": "closed loop"}
    assert client.post(route + "/notes", json={"source": ref}).json()["added"]
    assert not client.post(route + "/notes", json={"source": ref}).json()["added"]
    note, = client.get(route + "/notes").json()
    assert note["excerpt"] == "closed loop" and note["sources"][0]["page"] == 2
    answer = events(client.post(route + "/answer", data={"question": "解释所选的词", "reference": json.dumps(ref)}))
    assert answer[-1]["answer"]["sources"][0]["excerpt"] == "closed loop"
    assert client.get(route).json()["messages"][-1]["reading_source"]["quote"] == "closed loop"
    for invalid, code in [({"passage": 1}, 409), ({"quote": "unpublished"}, 409),
                          ({"quote": ""}, 422), ({"quote": "字" * 301}, 422)]:
        assert client.post(route + "/notes", json={"source": {**ref, **invalid}}).status_code == code


def test_model_tokens_vision_and_private_images(classroom, monkeypatch):
    client, _ = classroom
    monkeypatch.delenv("COURSE_ANSWER_MODE")
    monkeypatch.setattr(student, "read_question_image", lambda image, question: "图上有一个反馈回路")
    monkeypatch.setattr(student.library, "answer_sources", lambda q: ([], []))
    monkeypatch.setattr(student.book, "search_book_passages", lambda q: [
        {"page": 2, "title": "反馈", "excerpt": "闭环控制有反馈。"}])
    class Stream:
        def __or__(self, model):
            return self
        def stream(self, prompt):
            assert "图上有一个反馈回路" in prompt["question"]
            yield SimpleNamespace(content="闭环")
            yield SimpleNamespace(content="控制。")
    monkeypatch.setattr(student.course_answer, "model_components", lambda: (None, lambda role: None, Stream()))
    token = client.post("/student/chats").json()["token"]
    route = "/student/chats/" + token
    buf = BytesIO()
    Image.new("RGB", (32, 32)).save(buf, "PNG")
    answer = events(client.post(route + "/answer", data={"question":"分析图中的闭环。"},
                                files={"image":("框图.png",buf.getvalue(),"image/png")}))
    assert [x["text"] for x in answer if x["type"]=="delta"] == ["闭环","控制。"]
    preview = next(x for x in answer if x["type"] == "status" and x.get("sources"))
    assert answer.index(preview) < next(i for i, x in enumerate(answer) if x["type"] == "delta")
    assert preview["sources"][0]["page"] == 2
    assert answer[-1]["answer"]["content"] == "闭环控制。"
    saved = client.get(route).json()["messages"]
    assert saved[0]["image"] == {"name":"框图.png", "transcript":"图上有一个反馈回路"}
    assert client.get(route + "/images/1").content[:2] == b"\xff\xd8"
    other = client.post("/student/chats").json()["token"]
    assert client.get("/student/chats/" + other + "/images/1").status_code == 404
    assert client.post(route + "/answer", files={"image":("a.jpg",b"not-image","image/jpeg")}).status_code == 422


def test_feedback_and_preexisting_conversation(classroom, monkeypatch):
    client, tmp = classroom
    monkeypatch.setenv("COURSE_FEEDBACK_DATABASE", str(tmp / "feedback.db"))
    store = ClassroomFeedback()
    code, owner = store.open("频率响应")
    path = "/student/feedback/" + code
    assert client.get(path).json()["title"] == "频率响应"
    assert client.post(path, json={"receipt":"A"*30, "level":"理解了"}).is_success
    assert len(store.results(owner)[1]) == 1
    db = CourseChatStore()
    token = db.create_chat()
    db.append_turn(token, "传递函数", {"content":r"[G(s)=\frac{1}{s}]", "sources":[]})
    assert "$$" in client.get("/student/chats/" + token).json()["messages"][1]["content"]
