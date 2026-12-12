"""Exercise the teacher evaluation import, review, and download workflows in Chromium."""
from contextlib import contextmanager
from email.parser import BytesParser
from email.policy import default
import json
from pathlib import Path
import shutil
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.services.course_evaluation import EvaluationStore, JUDGEMENTS, MODES, SCHEMA, metrics
from deploy.native.prepare_web import prepare

playwright = pytest.importorskip("playwright.sync_api")


@contextmanager
def evaluation_page(handle):
    public = prepare("teacher") / "public"
    headers = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
               "Access-Control-Allow-Headers": "Authorization, Content-Type"}

    def serve(route):
        url = urlsplit(route.request.url)
        if url.hostname == "teacher.test":
            if url.path == "/course-entry":
                return route.fulfill(json={"token": "test", "url": "https://fixture.vercel.run/course-native", "expires": 9999999999})
            file = public / "teacher/index.html" if url.path == "/" else public / url.path.lstrip("/")
            return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)
        if route.request.method == "OPTIONS":
            return route.fulfill(status=204, headers=headers)
        if "/evaluations" in url.path:
            return handle(route, url, headers)
        if url.path.endswith("/grading/tasks"):
            return route.fulfill(headers=headers, json={"tasks": []})
        return route.fulfill(status=404, headers=headers)

    with playwright.sync_playwright() as runner:
        binary = next((p for p in (runner.chromium.executable_path, shutil.which("chromium"),
                          shutil.which("google-chrome"), r"C:\Program Files\Google\Chrome\Application\chrome.exe")
                       if p and Path(p).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium")
        browser = runner.chromium.launch(executable_path=binary)
        page = browser.new_page(locale="zh-CN")
        page.route("**/*", serve)
        page.goto("https://teacher.test/")
        page.get_by_role("button", name="问答评测", exact=True).click()
        try:
            yield page
        finally:
            browser.close()


def test_evaluation_basis_and_download(tmp_path):
    rows = [
        {"id": str(i), "revision": 1, "question": f"反馈问题 {i}", "answer": "见教材原文",
         "sources": [{"page": 3}], "answer_sources": [], "status": "ok", "elapsed_ms": 1700,
         "review": {"relevance": [True], "judgement": "grounded"} if i == 1 else None}
        for i in (1, 2, 3)
    ]
    rows[0]["browser_timing"] = {"scope": "submit-to-visible-v1", "first_visible_ms": 800, "complete_visible_ms": 2900}
    def serve(route, url, headers):
        selected = rows if parse_qs(url.query)["mode"] == ["model"] else []
        return route.fulfill(headers=headers, json={"rows": selected, "metrics": metrics(selected),
            "groups": {"class-a": "试用课次"}, "modes": MODES, "judgements": JUDGEMENTS})

    with evaluation_page(serve) as page:
        page.get_by_text("100%", exact=True).wait_for()
        page.get_by_text("2.90 秒", exact=True).wait_for()
        assert page.get_by_label("选择问答").input_value() == "2"
        page.get_by_role("button", name="下一条待核对").click()
        assert page.get_by_label("选择问答").input_value() == "3"
        page.get_by_label("前三条相关性的统计口径").select_option("precision")
        page.get_by_text("33.3%", exact=True).wait_for()
        with page.expect_download() as download:
            page.get_by_role("button", name="下载评测小结").click()
        file = tmp_path / "summary.md"
        download.value.save_as(file)
        report = file.read_text(encoding="utf-8")
        assert "33.3% | ≥ 90%" in report and "有 1 条相关出处" in report
        assert "100%（1 / 1 道）" in report and "1.70 秒" in report and "还有 2 道待核对" in report
        assert "2.90 秒 | ≤ 3 秒" in report and "0.80 秒" in report and "1 道有前台读数" in report
        page.get_by_label("回答模式").select_option("local")
        page.get_by_text("当前筛选下没有问答样本。").wait_for()
        assert page.get_by_role("button", name="下载评测小结").is_disabled()
        assert page.locator(".eval-value").count() == 0


def test_evaluation_imports_selected_files_as_one_batch(tmp_path):
    store = EvaluationStore(tmp_path / "evaluation.sqlite3")
    uploads = []

    def serve(route, url, headers):
        request = route.request
        if request.method == "POST":
            envelope = b"Content-Type: " + request.headers["content-type"].encode() + b"\r\n\r\n"
            message = BytesParser(policy=default).parsebytes(envelope + request.post_data_buffer)
            parts = list(message.iter_parts())
            assert len(parts) == 1 and parts[0].get_param("name", header="content-disposition") == "file"
            file = parts[0]
            group = store.import_file(file.get_payload(decode=True), file.get_filename())
            uploads.append(group)
            return route.fulfill(json={"group": group}, headers=headers)
        params = parse_qs(url.query)
        samples = [r for r in store.rows(params.get("group", [None])[0]) if r["mode"] == params["mode"][0]]
        return route.fulfill(headers=headers, json={"rows": samples, "groups": store.groups(),
                             "metrics": metrics(samples), "modes": MODES, "judgements": JUDGEMENTS})

    def student_file(sid, question):
        sample = {"id": sid, "question": question, "answer": "参考教材第 3 页", "mode": "model",
                  "status": "ok", "elapsed_ms": 1200, "sources": [{"page": 3}]}
        return {"name": sid + ".json", "mimeType": "application/json",
                "buffer": json.dumps({"schema": SCHEMA, "samples": [sample]}).encode("utf-8-sig")}

    with evaluation_page(serve) as page:
        upload = page.get_by_label("学生端导出的评测样本")
        submit = page.get_by_role("button", name="导入本批样本")
        page.get_by_text("当前筛选下没有问答样本。").wait_for()
        upload.set_input_files([student_file("first", "什么是负反馈？"), student_file("second", "如何判断系统稳定？")])
        page.get_by_text("给这批样本命名").click()
        page.get_by_label("批次名称").fill("第三讲")
        submit.click()
        page.get_by_text("本批样本已导入", exact=False).wait_for()
        assert len(uploads) == 1
        group = uploads[0]
        assert store.groups() == {group: "第三讲.json"}
        assert [r["id"] for r in store.rows(group)] == ["first", "second"]
        assert page.get_by_label("评测批次").input_value() == group
        assert page.locator("#sample-list option").count() == 2

        # Keep an existing teacher judgement as well as both questions intact.
        store.review("first", 0, [True], "grounded")
        page.locator("#eval-refresh").click()
        page.get_by_text("100%", exact=True).wait_for()
        saved = store.rows(group)
        summary = page.locator("#metrics").inner_text()
        selection = page.get_by_label("选择问答").input_value()
        upload.set_input_files([student_file("third", "如何读取根轨迹？"),
                                {"name": "损坏.json", "mimeType": "application/json", "buffer": b"{"}])
        submit.click()
        page.get_by_text("无法读取文件：损坏.json", exact=True).wait_for()
        assert uploads == [group] and store.groups() == {group: "第三讲.json"} and store.rows() == saved
        assert page.locator("#metrics").inner_text() == summary
        assert page.get_by_label("选择问答").input_value() == selection
