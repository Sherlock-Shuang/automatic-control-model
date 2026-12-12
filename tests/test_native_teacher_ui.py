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


@pytest.mark.parametrize("width", [1440, 390])
def test_teacher_upload_review_and_grade_export(width):
    tasks, reports, control, batches, dispatches, errors = [], [], {}, {}, [], []
    hold_upload = {"答卷2.png": True}
    first_list = []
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
            if not first_list:
                first_list.append(route)
                return
            data = {"tasks": tasks}
        elif route_key == "/grading/tasks/other":
            data = dict(control,task_id="other",title="另一项作业")
        elif route_key == "/grading/tasks/other/teaching-summary":
            data = {"criteria": []}
        elif route_key == "/grading/tasks/other/batches":
            data = {"batches": []}
        elif route_key == "/grading/assignment/preview":
            return route.fulfill(body=picture,content_type="image/png",headers=head)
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
        elif route_key == "/grading/reports/check-again":
            data = reports[1]
        elif route_key == "/grading/reports/third":
            data = reports[2]
        elif route_key == "/grading/reports/report1/review":
            scores = req.post_data_json["scores"]
            assert scores[0]["points_awarded"] == 4
            assert scores[0]["feedback"] == "第一步正确。 请标注系统框图。"
            reports[0].update(status="reviewed", total_score=4,details=scores)
            data = reports[0]
        elif route_key == "/grading/reports/check-again/review":
            scores = req.post_data_json["scores"]
            reports[1].update(status="reviewed", total_score=scores[0]["points_awarded"], details=scores)
            data = reports[1]
        elif route_key == "/grading/tasks/" + task_id + "/grades.csv":
            pending = sum(b["queued"] + b["running"] for b in batches.values())
            return route.fulfill(content_type="text/csv", body="成绩\n4", headers={
                **head, "Access-Control-Expose-Headers":"X-Course-Grade-Pending, X-Course-Grade-Reports",
                "X-Course-Grade-Pending":str(pending), "X-Course-Grade-Reports":str(len(reports)),
            })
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
        context = browser.new_context(viewport={"width": width, "height": 900})
        context.route("**/*", reply)
        page = context.new_page()
        page.add_init_script("localStorage.setItem('course-teacher-last-assignment','old-class')")
        page.set_default_timeout(10000)
        page.on("pageerror", lambda e: errors.append(str(e)))
        with page.expect_request(lambda req: req.url.endswith("/teacher/grading/tasks")):
            page.goto("https://teacher.test/")
        picture = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jkV8AAAAASUVORK5CYII=")
        page.locator("#task-list-status").get_by_text("正在读取作业列表…").wait_for()
        assert page.locator("[data-step='prepare']").get_attribute("aria-current") == "step"
        assert page.locator("[data-step='batch-upload']").is_disabled()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.locator("#question-file").set_input_files({"name":"题.png","mimeType":"image/png","buffer":picture})
        page.wait_for_function("document.querySelector('#task-title').value === '题'")
        assert first_list
        first_list[0].fulfill(json={"tasks":[{"task_id":"old-class","title":"之前的作业"}]},headers=head)
        page.locator("#task-list-status").wait_for(state="hidden")
        assert page.locator("#tasks").input_value() == ""
        page.get_by_role("button", name="预览原题首页").click()
        page.get_by_role("dialog", name="题.png").wait_for()
        page.wait_for_function("document.querySelector('#original-preview-page').naturalWidth === 1")
        page.get_by_role("button", name="关闭", exact=True).click()
        page.click("#recognize")
        page.get_by_text("请先选择标准答案",exact=False).wait_for()
        page.locator("#answer-file").set_input_files({"name":"解.png","mimeType":"image/png","buffer":picture})
        page.click("#recognize")
        page.get_by_text("评分草稿已生成", exact=False).wait_for()
        assert page.locator("#question-file-label").inner_text() == "题.png"
        assert page.get_by_text("已添加 2 / 2").is_visible()
        assert page.locator(".original").first.locator(".file-size").inner_text() == str(len(picture)) + " B"
        assert page.locator("#rubric-total").inner_text() == "合计 5 分"
        page.get_by_label("满分", exact=True).fill("7")
        assert page.locator("#rubric-total").inner_text() == "合计 7 分"
        page.get_by_label("满分", exact=True).fill("5")
        page.click("#save-task")
        page.locator("#grading-area").wait_for()
        assert page.locator("[data-step='batch-upload']").get_attribute("aria-current") == "step"
        assert not page.locator(".prepare-card").is_visible() and not page.locator("#grade-review").is_visible()
        assert page.locator("#task-name").inner_text() == "题"
        page.locator("[data-step='prepare']").click()
        assert page.locator("#question-file-label").inner_text() == "题.png"
        assert page.get_by_role("button", name="下载答案").is_visible()
        page.locator("[data-step='batch-upload']").click()
        files = [{"name": f"答卷{i}.png", "mimeType": "image/png", "buffer": picture} for i in (1,2)]
        page.locator("#submissions").set_input_files([files[0], {**files[1],"name":"误选.png"}])
        page.locator("#submissions").set_input_files({**files[0],"name":"格式不符.txt"})
        page.get_by_text("格式不符.txt",exact=False).wait_for()
        page.locator("#pending-count").click()
        page.get_by_role("button",name="移除 误选.png").click()
        page.locator(".batch-picker").evaluate("""label => {
            const dt = new DataTransfer();
            dt.items.add(new File(['mock'],'答卷2.png',{type:'image/png'}));
            label.dispatchEvent(new DragEvent('drop',{bubbles:true,dataTransfer:dt}));
        }""")
        page.get_by_text("待上传 2 份答卷",exact=True).wait_for()
        page.click("#grade")
        page.get_by_text("部分答卷未传完",exact=False).wait_for()
        assert not dispatches
        hold_upload.clear()
        page.locator("#batch-actions input[type=file]").set_input_files({**files[1],"buffer":b"mock"})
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
        page.locator("[data-step='grade-review']").click()
        assert not page.locator("#batch-upload").is_visible() and page.locator("#grade-review").is_visible()
        page.get_by_role("button", name="待教师复核 0").click()
        page.get_by_text("没有符合这个状态的答卷。").wait_for()
        reports.append(dict(reports[0], report_id="check-again", filename="另份答卷.png", status="needs_review"))
        page.click("#reports-refresh")
        page.get_by_role("button", name="待教师复核 1").wait_for()
        assert page.locator("#review-needed").inner_text() == "1"
        assert page.get_by_role("button", name="待教师复核 1").get_attribute("aria-pressed") == "true"
        page.get_by_role("button", name="全部答卷 2").click()
        search_report = page.get_by_role("searchbox", name="查找答卷文件名")
        search_report.fill("另份")
        assert page.locator(".report-row").count() == 1 and "另份答卷" in page.locator(".report-row").inner_text()
        search_report.fill("名册")
        page.get_by_text("当前筛选下找不到这份答卷。").wait_for()
        search_report.fill("")
        page.get_by_role("button", name="AI 已评阅 1").click()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.get_by_text("查看与复核").click()
        page.get_by_label("得分（满分 5）").fill("4")
        page.get_by_label("复核人").fill("测试教师")
        page.get_by_label("复核说明").fill("核对原卷后调整")
        page.get_by_label("反馈", exact=True).fill("第一步正确。")
        page.locator(".comment-library summary").click()
        page.get_by_label("新常用评语").fill("请标注系统框图。")
        page.get_by_text("存到本机", exact=True).click()
        page.get_by_role("button", name="请标注系统框图。", exact=True).click()
        page.get_by_text("合计 4 / 5 分", exact=True).wait_for()
        assert reports[0]["total_score"] == 5
        page.get_by_role("button",name="返回答卷列表").click()
        page.get_by_text("查看与复核").click()
        page.get_by_text("已恢复本标签页的草稿，待确认").wait_for()
        assert page.get_by_label("得分（满分 5）").input_value() == "4"
        assert page.get_by_label("反馈", exact=True).input_value() == "第一步正确。 请标注系统框图。"
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.get_by_text("确认复核成绩").click()
        page.get_by_text("复核结果已保存", exact=False).wait_for()
        page.get_by_role("button", name="打开下一份待复核答卷").click()
        page.locator("#report-detail").get_by_role("heading", name="另份答卷.png").wait_for()
        assert page.get_by_label("反馈", exact=True).input_value() == ""
        assert page.get_by_label("复核说明").input_value() == ""
        page.locator(".comment-library summary").click()
        page.get_by_role("button", name="从常用评语移除 请标注系统框图。").click()
        assert page.get_by_role("button", name="请标注系统框图。", exact=True).count() == 0
        page.get_by_label("得分（满分 5）").fill("2")
        page.get_by_text("撤销本次修改").click()
        assert page.get_by_label("得分（满分 5）").input_value() == "5"
        assert not search_report.is_visible()
        page.get_by_role("button", name="返回答卷列表").click()
        page.get_by_role("button", name="教师已复核 1").wait_for()
        confirmations = []
        def accept_snapshot(dialog):
            confirmations.append(dialog.message)
            dialog.accept()
        page.once("dialog", accept_snapshot)
        with page.expect_download() as event:
            page.click("#grade-csv")
        assert "_处理中_" in event.value.suggested_filename and confirmations
        assert event.value.path().read_text(encoding="utf-8") == "成绩\n4"
        batch.update(state="completed", queued=0, done=2)
        with page.expect_download() as final:
            page.click("#grade-csv")
        assert "_成绩表_" in final.value.suggested_filename
        reports.append(dict(reports[1], report_id="third", filename="第三份答卷.png"))
        page.get_by_role("button",name="待教师复核 1").click()
        page.click("#reports-refresh")
        page.get_by_role("button",name="待教师复核 2").wait_for()
        page.get_by_role("button",name="查看与复核 另份答卷.png").click()
        page.get_by_label("复核说明").fill("核对原卷后调整")
        page.get_by_role("button",name="确认并复核下一份").click()
        page.locator("#report-detail").get_by_role("heading",name="第三份答卷.png").wait_for()
        assert reports[1]["status"] == "reviewed" and reports[2]["status"] == "needs_review"
        assert page.locator("#review-progress span").inner_text() == "已复核 2 / 3 份"
        tasks.append(dict(control,task_id="other",title="另一项作业"))
        tasks.extend(dict(control,task_id=f"history-{i}",title=f"历史作业 {i}") for i in range(7))
        page.click("#reload-tasks")
        search = page.get_by_role("searchbox", name="按作业名称查找")
        search.fill("找不到的标题")
        page.get_by_text("没有找到匹配的作业。").wait_for()
        assert page.locator("#tasks").input_value() == batch["task_id"]
        search.fill("另一项")
        search.press("Enter")
        page.locator("#batch-empty").wait_for()
        assert page.locator("#batch-panel").is_hidden()
        assert "答卷1.png" not in page.locator("#reports").inner_text()
        page.select_option("#tasks",batch["task_id"])
        page.locator("#batch-panel").wait_for()
        assert page.locator("#batch-history").input_value() == batch["id"]
        assert not errors
        browser.close()
