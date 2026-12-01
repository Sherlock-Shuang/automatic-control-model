"""Browser checks for the teacher upload sequence with an intercepted model/worker."""
import base64
import json
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pytest

playwright = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "deploy" / "native"


def test_teacher_upload_review_and_grade_export():
    tasks, reports, control, batches, dispatches, errors = [], [], {}, {}, [], []
    hold_upload = {"答卷2.png": True}
    reviewed = {"step_id": 1, "student_step_description": "写出传递函数", "points_awarded": 5}
    head = {"Access-Control-Allow-Origin": "https://teacher.test", "Access-Control-Allow-Headers": "*"}

    def reply(route):
        req, path = route.request, urlsplit(route.request.url).path
        if req.method == "OPTIONS":
            return route.fulfill(status=204, headers={**head, "Access-Control-Allow-Methods": "GET,POST,PUT"})
        if req.url.startswith("https://teacher.test/"):
            if path == "/course-entry":
                return route.fulfill(json={"token": "ui-test", "url": "https://fixture.vercel.run/course-native",
                                           "expires": 9999999999})
            if path == "/course-batches":
                payload = req.post_data_json
                batch = batches[payload["batch_id"]]
                assert req.method == "POST" and batch["task_id"] == payload["task_id"]
                assert all(i["state"] != "missing" for i in batch["items"])
                dispatches.append(payload)
                if payload["action"] == "retry":
                    assert payload["generation"] == batch["generation"]
                    batch.update(generation=batch["generation"] + 1)
                for item in batch["items"]:
                    if item["state"] != "done":
                        item.update(state="queued", error=None)
                batch.update(state="queued", queued=batch["total"]-batch["done"], failed=0)
                return route.fulfill(status=202,json={"accepted":True})
            if path == "/":
                page = (SITE / "teacher/index.html").read_text(encoding="utf-8")
                page = page.replace("<head>", '<head><base href="/teacher/"><meta name="course-role" content="teacher">')
                return route.fulfill(content_type="text/html; charset=utf-8", body=page)
            asset = SITE / path.lstrip("/")
            if asset.is_file():
                mime = "application/javascript" if asset.suffix == ".js" else "text/css"
                return route.fulfill(content_type=mime + "; charset=utf-8", body=asset.read_bytes())
            return route.fulfill(status=404)
        assert req.headers["authorization"] == "Bearer ui-test"
        route_key = path.removeprefix("/course-native/teacher")
        task_id = tasks[0]["task_id"] if tasks else ""
        if route_key == "/grading/tasks":
            data = {"tasks": tasks}
        elif route_key == "/grading/tasks/other":
            data = dict(control,task_id="other",title="另一项作业")
        elif route_key == "/grading/tasks/other/teaching-summary":
            data = {"criteria": []}
        elif route_key == "/grading/tasks/other/batches":
            data = {"batches": []}
        elif route_key in ("/grading/assignment/transcribe", "/grading/standard_answer/transcribe"):
            assert b'filename=' in req.post_data_buffer
            data = {"draft": "求闭环传递函数" if "/assignment/" in route_key else "G/(1+GH)", "page_count": 1}
        elif route_key == "/grading/assignment/rubric-draft":
            data = {"rubric": [{"step_id": 1, "description": "闭环传递函数", "points": 5}], "note": ""}
        elif route_key == "/grading/upload_task_with_files":
            from email.parser import BytesParser
            from email.policy import default
            parts = BytesParser(policy=default).parsebytes(
                b"Content-Type: " + req.headers["content-type"].encode() + b"\r\n\r\n" + req.post_data_buffer)
            fields = {p.get_param("name", header="content-disposition"): p for p in parts.iter_parts()}
            assert set(fields) == {"question", "answer", "task_json"}
            control.update(json.loads(fields["task_json"].get_payload(decode=True)))
            tasks.append({**control, "originals": {"question": "题.png", "answer": "解.png"}})
            assert req.headers["idempotency-key"]
            data = {"task_id": control["task_id"]}
        elif route_key == "/grading/tasks/" + task_id:
            data = control
        elif route_key == "/grading/tasks/" + task_id + "/teaching-summary":
            data = {"criteria": []}
        elif route_key == "/grading/reports":
            data = {"reports": reports}
        elif route_key.startswith("/grading/tasks/" + task_id + "/batches"):
            parts = route_key.split("/")
            if len(parts) == 5:
                data = {"batches": [{k:v for k,v in b.items() if k != "items"} for b in batches.values()]}
            elif len(parts) == 6 and req.method == "PUT":
                manifest = req.post_data_json
                items = [dict(m,index=i,state="missing",error=None) for i,m in enumerate(manifest["files"])]
                data = batches.setdefault(parts[5], dict(id=parts[5],task_id=task_id,generation=0,state="uploading",
                    created_at="2026-12-02T09:00:00Z",total=len(items),uploaded=0,queued=0,running=0,done=0,failed=0,items=items))
            elif len(parts) == 6:
                data = batches[parts[5]]
            else:
                data = batches[parts[5]]
                slot = data["items"][int(parts[7])]
                assert req.method == "PUT" and b'name="file"' in req.post_data_buffer
                if hold_upload.get(slot["name"]):
                    return route.fulfill(status=409,json={"detail":"模拟文件未传完"},headers=head)
                if slot["state"] == "missing":
                    slot["state"] = "uploaded"
                    data["uploaded"] += 1
        elif route_key == "/grading/reports/report1":
            data = reports[0]
        elif route_key == "/grading/reports/report1/review":
            scores = req.post_data_json["scores"]
            assert scores[0]["points_awarded"] == 4
            reports[0].update(status="reviewed", total_score=4)
            data = reports[0]
        elif route_key == "/grading/tasks/" + task_id + "/grades.csv":
            return route.fulfill(content_type="text/csv", body="成绩\n4", headers=head)
        else:
            errors.append(path)
            return route.fulfill(status=404, headers=head)
        route.fulfill(json=data, headers=head)

    poss = [shutil.which("chromium"), shutil.which("google-chrome"),
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    with playwright.sync_playwright() as runner:
        binary = next((str(p) for p in [runner.chromium.executable_path, *poss] if p and Path(p).is_file()), None)
        if not binary:
            pytest.skip("A local Chromium executable is required.")
        browser = runner.chromium.launch(executable_path=binary, headless=True)
        context = browser.new_context()
        context.route("**/*", reply)
        page = context.new_page()
        page.set_default_timeout(10000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("https://teacher.test/")
        picture = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jkV8AAAAASUVORK5CYII=")
        for selector, filename in (("#question-file", "题.png"), ("#answer-file", "解.png")):
            page.locator(selector).set_input_files({"name": filename, "mimeType": "image/png", "buffer": picture})
        page.click("#recognize")
        page.get_by_text("评分草稿已生成", exact=False).wait_for()
        page.click("#save-task")
        page.locator("#grading-area").wait_for()
        files = [{"name": f"答卷{i}.png", "mimeType": "image/png", "buffer": picture} for i in (1,2)]
        page.locator("#submissions").set_input_files(files)
        page.click("#grade")
        page.get_by_text("部分答卷未传完",exact=False).wait_for()
        assert not dispatches
        hold_upload.clear()
        page.locator("#batch-actions input[type=file]").set_input_files(files[1])
        page.get_by_text("现在可以关闭网页",exact=False).wait_for()
        page.close()
        batch = next(iter(batches.values()))
        assert len(dispatches) == 1 and dispatches[0]["action"] == "submit"
        # The durable worker advances independently while no classroom tab is open.
        batch["items"][0].update(state="done", report_id="report1")
        batch["items"][1].update(state="failed", error="测试文件处理失败")
        batch.update(state="completed",queued=0,done=1,failed=1)
        reports.append({"task_id": batch["task_id"], "report_id": "report1", "status": "graded", "total_score": 5,
                        "max_score": 5, "filename": "答卷1.png", "source_available": True, "review_reasons": [],
                        "warnings": [], "extracted_steps": [], "review_history": [], "details": [reviewed],
                        "rubric": control["rubric"]})
        page = context.new_page()
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.goto("https://teacher.test/")
        page.get_by_text("已结束，部分答卷需重试",exact=True).last.wait_for()
        assert page.locator("#tasks").input_value() == batch["task_id"]
        page.locator("#batch-details summary").click()
        page.locator("#batch-items").get_by_text("测试文件处理失败").wait_for()
        page.get_by_role("button",name="重试失败的 1 份").click()
        page.get_by_text("后台已接收重试请求",exact=False).wait_for()
        assert len(dispatches) == 2 and dispatches[-1]["generation"] == 0
        page.get_by_text("查看与复核").click()
        page.get_by_label("得分（满分 5）").fill("4")
        page.get_by_label("复核人").fill("测试教师")
        page.get_by_label("复核说明").fill("核对原卷后调整")
        page.get_by_text("确认复核成绩").click()
        page.get_by_text("复核结果已保存", exact=False).wait_for()
        with page.expect_download() as event:
            page.click("#grade-csv")
        assert event.value.suggested_filename.endswith("_成绩表.csv")
        assert event.value.path().read_text(encoding="utf-8") == "成绩\n4"
        tasks.append(dict(control,task_id="other",title="另一项作业"))
        page.click("#reload-tasks")
        page.select_option("#tasks","other")
        page.locator("#batch-empty").wait_for()
        assert page.locator("#batch-panel").is_hidden()
        assert "答卷1.png" not in page.locator("#reports").inner_text()
        page.select_option("#tasks",batch["task_id"])
        page.locator("#batch-panel").wait_for()
        assert page.locator("#batch-history").input_value() == batch["id"]
        assert not errors
        browser.close()
