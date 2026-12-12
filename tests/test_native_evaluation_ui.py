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
        if "/evaluations" in url.path or "/guides" in url.path:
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

def test_independent_answer_check_renders_math_and_exports(tmp_path):
    from backend.services.course_evaluation import CORRECTNESS, answer_quality
    sample = {"id":"answer-1","question":"峰值时间 $t_p$？","answer":r"$t_p=\pi/\omega_n$ [S1]",
              "status":"ok","mode":"model","elapsed_ms":980,
              "sources":[{"page":69,"excerpt":r"$$t_p=\frac{\pi}{\omega_d}$$"}]}
    store = EvaluationStore(tmp_path/"pilot.sqlite3")
    store.import_file(json.dumps({"schema":SCHEMA,"samples":[sample]}).encode(), "练习.json")

    def serve(route, url, headers):
        if route.request.method=="POST":
            store.review("answer-1",**route.request.post_data_json)
            return route.fulfill(headers=headers,json={"saved":True})
        rows=store.rows()
        return route.fulfill(headers=headers, json={"rows":rows,"metrics":metrics(rows),
            "groups":{},"modes":MODES,"judgements":JUDGEMENTS,"correctness":CORRECTNESS,
            "answer_quality":answer_quality(rows)})

    with evaluation_page(serve) as page:
        page.locator("#sample-review h3 math").first.wait_for()
        assert page.locator("#sample-review math").count()>=3
        page.get_by_label("回答是否有据").select_option("abstained")
        quality=page.get_by_label("对照参考解法判正误")
        assert quality.is_disabled()
        page.get_by_label("回答是否有据").select_option("hallucinated")
        page.locator("#sample-review label select").first.select_option("yes")
        quality.select_option("incorrect")
        page.get_by_label("核对说明").fill("应使用阻尼振荡频率")
        page.get_by_role("button",name="保存本题评价").click()
        page.locator(".eval-quality",has_text="错误 1 道").wait_for()
        assert store.rows()[0]["review"]["comment"]=="应使用阻尼振荡频率"
        assert page.locator(".eval-grid .eval-value").first.inner_text()=="100%"
        with page.expect_download() as download:
            page.get_by_role("button",name="下载评测小结").click()
        out = tmp_path/"accuracy.md"
        download.value.save_as(out)
        assert "答案正确率　0%" in out.read_text("utf8")

@pytest.mark.parametrize("width", [1440, 390])
def test_curated_teacher_explanation_is_previewed_before_publishing(width):
    import os
    writes = []
    item = {"id": "peak", "title": "峰值时间", "section": "3.1.3", "question": "怎样求峰值时间？",
            "page": 69, "excerpt": r"教材公式 $$t_p=\pi/\omega_d$$", "version": "", "evidence": "c"*64,
            "answer": "这是供教师核对的草稿。", "base": "这是供教师核对的草稿。", "state": "draft", "aliases": []}
    version = "1"*32

    def serve(route, url, headers):
        path = url.path.rsplit("/", 1)[-1]
        if path == "evaluations":
            return route.fulfill(headers=headers, json={"rows": [], "metrics": metrics([]),
                "groups": {}, "modes": MODES, "judgements": JUDGEMENTS})
        if path == "guides":
            return route.fulfill(headers=headers, json=[item, {**item,"id":"damping","title":"阻尼比"}])
        incoming = route.request.post_data_json
        writes.append(incoming)
        if path == "withdraw":
            assert incoming == {"version": version}
            return route.fulfill(headers=headers, json=item)
        assert path == "peak" and incoming["confirmed"] and incoming["evidence"] == "c"*64
        return route.fulfill(headers=headers, json={**item, **incoming, "version": version, "state":"active"})

    with evaluation_page(serve) as p:
        p.set_viewport_size({"width":width, "height":880})
        p.get_by_text("核对并发布教师讲解", exact=True).click()
        text = r"标准欠阻尼二阶系统，先取 $\omega_d$，再算 $t_p=\pi/\omega_d$。"
        answer = p.get_by_label("教师讲解",exact=True)
        assert answer.input_value() == item["base"]
        answer.fill(text)
        p.get_by_label("相同问题的其他问法",exact=False).fill("怎样计算第一次达到峰值的时间？")
        picker = p.get_by_label("选择要核对的知识点")
        picker.select_option("damping")
        picker.select_option("peak")
        assert answer.input_value() == text
        p.get_by_role("button", name="预览讲解").click()
        p.locator(".guide-preview math").first.wait_for()
        assert not writes
        assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        if os.getenv("PILOT_SCREENSHOTS"):
            p.locator("#teacher-guides").screenshot(path=Path(os.environ["PILOT_SCREENSHOTS"])/f"guide-editor-{width}.png")
        answer.fill(text+"请注意单位。")
        assert p.get_by_role("button",name="已核对，发布给学生").count() == 0
        p.get_by_role("button",name="预览讲解").click()
        p.get_by_role("button",name="已核对，发布给学生").click()
        p.get_by_role("button",name="撤下讲解").wait_for()
        assert len(writes) == 1 and writes[0]["answer"].endswith("单位。")
        p.once("dialog",lambda d:d.accept())
        p.get_by_role("button",name="撤下讲解").click()
        p.locator("#guide-editor .guide-state",has_text="已撤下").wait_for()
        assert len(writes) == 2 and answer.input_value() == item["base"]
