"""Use synthetic observations only. These checks do not measure learning gains."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import StringIO
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.api import classroom_pilot
from backend.services import pilot_analysis
from backend.services.classroom_pilot import Pilot, DEFAULT
from scripts.summarize_classroom_pilot import read_groups, summarize


def key():
    return {"X-Classroom-Owner": str(uuid4())}


@pytest.fixture()
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("COURSE_PILOT_DATABASE", str(tmp_path / "pilot.db"))
    api = FastAPI()
    api.include_router(classroom_pilot.teacher, prefix="/teacher")
    api.include_router(classroom_pilot.student, prefix="/student")
    with TestClient(api) as c:
        yield c


def create(c):
    h = key()
    info = c.get("/teacher/pilots/template").json()["info"]
    r = c.post("/teacher/pilots", headers=h, json=info)
    assert r.status_code == 200
    code = r.json()["code"]
    return h, "/teacher/pilots/" + code, "/student/pilots/" + code


def advance(c, path, h, *, status=200):
    old = c.get(path, headers=h).json()
    r = c.post(path + "/advance", headers=h, json={"current": old["stage"], "expected": old["counts"],
                                                   "notes": "掉线一人，重新连接。"})
    assert r.status_code == status, r.text
    return r.json()


def submit(c, path, h, stage, text, status=200):
    r = c.post(path + "/submit", headers=h, json={"stage": stage, "answers": text})
    assert r.status_code == status, r.text
    return r.json()


def test_both_groups_and_independent_review(app):
    h, teacher, student = create(app)
    u, v, w, gone = key(), key(), key(), key()
    public = app.get(student).json()
    assert not public["joined"] and not set(public) & {"info", "pre", "post", "pair", "references", "counts"}
    for person in (u, v, w, gone):
        first = app.post(student + "/join", headers=person, json={"consent": True}).json()
        assert first["joined"] and first["stage"] == "pre" and first["pair"] == DEFAULT["pre"]
        assert not set(first) & {"interactive", "group", "post", "answers", "reference", "references", "arm"}
        assert first["sid"] == app.post(student+"/join", headers=person, json={"consent": True}).json()["sid"]
    submit(app, student, u, "post", ["过早交卷", "", ""], 409)
    submit(app, student, u, "pre", ["", "  ", ""], 422)
    assert submit(app, student, u, "pre", ["甲前", "", ""])["submitted"]
    assert submit(app, student, u, "pre", ["甲前", "", ""])["submitted"]
    submit(app, student, u, "pre", ["覆盖", "", ""], 409)
    submit(app, student, v, "pre", ["乙前", "", ""])
    submit(app, student, w, "pre", ["丙前", "", ""])
    submit(app, student, gone, "pre", ["撤回答卷", "", ""])
    assert app.delete(student+"/participation", headers=gone).status_code == 200
    assert app.get(teacher+"/papers", headers=h).status_code == 409
    a = advance(app, teacher, h)
    assert a["stage"] == "practice" and a["counts"]["registered"] == a["counts"]["pre"] == 3
    assert a["withdrawn"] == 1 and "results" not in a
    views = [app.get(student, headers=p).json() for p in (u, v, w)]
    assert len({x["interactive"] for x in views}) == 2
    assert all(x["pair"] == pilot_analysis.PRACTICE for x in views)
    assert app.post(student+"/join", headers=gone, json={"consent": True}).status_code == 409
    submit(app, student, u, "pre", ["过期", "", ""], 409)
    submit(app, student, u, "practice", ["内容"], 422)
    for p in (u, v):
        assert submit(app, student, p, "practice", [])["submitted"]
    assert advance(app, teacher, h)["counts"]["practice"] == 2
    post = app.get(student, headers=u).json()
    assert post["pair"] == DEFAULT["post"] and "interactive" not in post
    submit(app, student, u, "post", ["甲后", "", ""])
    submit(app, student, v, "post", ["乙后", "", ""])
    review = advance(app, teacher, h)
    assert app.delete(student+"/participation", headers=w).status_code == 409
    assert app.get(teacher+"/export/csv", headers=h).status_code == 409
    assert review["counts"]["submitted"] == 5 and "results" not in review
    assert "papers" not in app.get(student, headers=u).json()
    advance(app, teacher, h, status=409)
    papers = app.get(teacher+"/papers", headers=h).json()
    assert len(papers) == 5 and len({p["id"] for p in papers}) == 5
    for p in papers:
        assert set(p) == {"stage", "answers", "scores", "id", "version"}
        assert "撤回" not in p["answers"][0]
        url = teacher+"/papers/"+p["id"]
        for bad in [[True, 1, 1], [1, 2], [1, 1, 3], [-1, 1, 1]]:
            assert app.put(url, headers=h, json={"version": 0, "scores": bad}).status_code == 422
        scores = [0, 0, 0] if p["stage"] == "pre" else [1, 1, 2]
        changes = {"version": 0, "scores": scores}
        assert app.put(url, headers=h, json=changes).json()["version"] == 1
        assert app.put(url, headers=h, json=changes).status_code == 409
        assert app.put(url, headers=h, json={**changes, "version": 1}).json()["version"] == 2
    snapshot = app.get(teacher, headers=h).json()["counts"]
    # Re-marking a paper does not change the total number marked. A second
    # teacher must still see that revision before publishing the grades.
    assert app.put(url, headers=h, json={**changes, "version": 2}).status_code == 200
    assert app.post(teacher+"/advance", headers=h, json={"current":"review", "expected":snapshot}).status_code == 409
    finished = advance(app, teacher, h)
    assert finished["stage"] == "done"
    assert app.put(url, headers=h, json={**changes, "version": 2}).status_code == 409
    assert sum(x["paired"] for x in finished["results"]["groups"]) == 2
    raw = app.get(teacher+"/export/csv", headers=h).content.decode("utf-8-sig")
    groups = read_groups(StringIO(raw))
    all_rows = groups["阅读"] + groups["实验"]
    assert all_rows.count((0, 4)) == 2 and all_rows.count((0, None)) == 1
    assert "+4.00" in summarize(groups)
    detail = app.get(teacher+"/export/detail", headers=h).content.decode("utf-8-sig")
    assert "前测峰值时间" in detail and len(detail.splitlines()) == 4
    memo = app.get(teacher+"/export/report", headers=h).content.decode("utf-8")
    assert "掉线一人" in memo and "甲" not in memo and "撤回答卷" not in memo and "+4.00" in memo
    final = app.get(student, headers=u).json()
    assert final["papers"]["post"]["scores"] == [1, 1, 2] and final["papers"]["pre"]["answers"][0] == "甲前"
    assert "乙" not in str(final)
    assert "post" not in app.get(student, headers=w).json()["papers"]
    assert not app.get(student, headers=key()).json()["joined"]
    assert app.delete(teacher, headers=h).status_code == 200
    assert app.get(student).status_code == 404
    with Pilot().connect() as db:
        assert all(db.execute("SELECT count(*) FROM "+table).fetchone()[0] == 0 for table in ("papers","people","trials"))


def test_duplicate_join_missing_capability_and_stale_counts(app):
    owner, teacher, student = create(app)
    current = app.get(teacher, headers=owner).json()
    u = key()
    assert app.post("/teacher/pilots", json=DEFAULT, headers=owner).json()["code"] == current["code"]
    assert app.get(teacher, headers=u).status_code == 404
    assert app.get(teacher+"/papers", headers=u).status_code == 404
    assert app.delete(teacher, headers=u).status_code == 404
    assert app.delete(teacher, headers={"X-Classroom-Owner": "bad"}).status_code == 403
    assert app.post(student+"/join", headers=u, json={"consent": False}).status_code == 422
    assert app.post(student+"/join", headers=u, json={"consent": "yes"}).status_code == 422
    submit(app, student, u, "pre", ["没报名", "", ""], 403)
    advance(app, teacher, owner, status=409)
    app.post(student+"/join", headers=u, json={"consent": True})
    assert app.post(teacher+"/advance", headers=owner, json={"current": "pre", "expected": current["counts"]}).status_code == 409
    for stage in ("practice", "post", "review", "done"):
        r = advance(app, teacher, owner)
        assert r["stage"] == stage
    assert r["results"]["difference"] is None
    assert all(x["change"] is None for x in r["results"]["groups"])
    assert "两组各需" in app.get(teacher+"/export/report", headers=owner).text


def test_template_parameters_and_numeric_references(app):
    for p in ({"z": 0, "w": 1}, {"z": True, "w": 1}, {"z": .6, "w": 4}, {"z": .25, "w": 2.5},
              {"z": .5, "w": 3.5}, {"z": .6, "w": 2}, {"z": .8, "w": 5.1}):
        info = deepcopy(DEFAULT)
        info["pre"][0] = p
        assert app.post("/teacher/pilots/preview", json=info).status_code == 422
    value = app.post("/teacher/pilots/preview", json=DEFAULT).json()["references"]
    assert value["pre"][0].startswith("A") and value["pre"][1].startswith("B")
    assert value["post"][0].startswith("B") and value["post"][1].startswith("A")
    assert "9.48%" in value["pre"][0] and "0.982 s" in value["pre"][1]


def test_parallel_registration_and_blinding(tmp_path):
    store = Pilot(tmp_path / "database.db")
    owner = str(uuid4())
    code = store.create(owner, DEFAULT)["code"]
    people = [str(uuid4()) for _ in range(32)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        rows = list(pool.map(lambda token: store.join(code, token), people*2))
        assert len({v["sid"] for v in rows}) == 32
        list(pool.map(lambda token: store.submit(code, token, "pre", ["A", "B", ""]), people*2))
    counts = store.dashboard(code, owner)["counts"]
    assert counts["submitted"] == 32 == counts["registered"]
    store.advance(code, owner, "pre", "", counts)
    assert sum(store.view(code, who)["interactive"] for who in people) == 16
    raw = store.path.read_bytes()
    assert all(v.encode() not in raw for v in [owner, *people])
