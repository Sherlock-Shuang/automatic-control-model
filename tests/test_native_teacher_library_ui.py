"""The teacher reader must keep the selected document when requests finish out of order."""
from pathlib import Path
from urllib.parse import unquote, urlsplit
import shutil

import pytest
from deploy.native.prepare_web import prepare

playwright = pytest.importorskip("playwright.sync_api")


def test_teacher_library_reads_units_and_corrects_timestamp():
    public = prepare("teacher") / "public"
    held, errors = [], []
    title = "闭环反馈与稳定性"
    cues = [
        {"time_range": "01:20–01:33", "start_ms": 80000, "end_ms": 93000, "excerpt": "我们先从系统框图开始。"},
        {"time_range": "01:33–01:50", "start_ms": 93000, "end_ms": 110000, "excerpt": "看一下闭环极点的位置。"},
    ]
    pages = ["负反馈系统的组成\n输入、比较点、控制器、被控对象和反馈环节。", "闭环传递函数\n令反馈通道为 H(s)，前向通道为 G(s)。"]
    headers = {"Access-Control-Allow-Origin":"*", "Access-Control-Allow-Methods":"GET, POST, OPTIONS",
               "Access-Control-Allow-Headers":"Authorization, Content-Type"}
    def serve(route):
        url = urlsplit(route.request.url)
        path = unquote(url.path)
        if url.hostname == "teacher.test":
            if path == "/course-entry":
                return route.fulfill(json={"token":"teacher-test","url":"https://fixture.vercel.run/course-native","expires":9999999999})
            file = public / "teacher/index.html" if path == "/" else public / path.lstrip("/")
            return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)
        path = path.removeprefix("/course-native/teacher")
        if route.request.method == "OPTIONS":
            return route.fulfill(status=204, headers=headers)
        assert route.request.headers["authorization"] == "Bearer teacher-test"
        if path == "/grading/tasks": data = {"tasks":[]}
        elif path == "/materials":
            data = {"materials":[{"id":"abcd","title":"第二讲 反馈控制.pptx","ext":".pptx","pages":2}],
                    "recordings":[{"name":"lecture.json","title":title,"count":2,"digest":"tag"}],"indexed":4}
        elif path.startswith("/materials/abcd/units/"):
            page = int(path.rsplit("/",1)[1])
            if page == 1 and not held:
                held.append(route)
                return
            data = {"unit":page,"excerpt":pages[page-1]}
        elif path == "/recordings/lecture.json/cues":
            data = {"digest":"tag","editable":True,"playable":False,"cues":cues}
        elif path == "/recordings/lecture.json/correct":
            change = route.request.post_data_json
            assert change["digest"] == "tag" and change["index"] == 1
            cues[1]["excerpt"] = change["text"]; data = {"saved":True}
        else: return route.fulfill(status=404,headers=headers)
        return route.fulfill(json=data,headers=headers)

    with playwright.sync_playwright() as runner:
        choices = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                   r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((p for p in choices if p and Path(p).is_file()),None)
        if not binary: pytest.skip("Requires local Chromium")
        browser = runner.chromium.launch(executable_path=binary)
        page = browser.new_page(viewport={"width":1440,"height":900})
        page.set_default_timeout(8000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("**/*", serve)
        page.goto("https://teacher.test/")
        page.get_by_role("button",name="课程资料",exact=True).click()
        page.get_by_role("button",name="下一张").click()
        page.get_by_text(pages[1],exact=True).wait_for()
        held[0].fulfill(json={"unit":1,"excerpt":pages[0]},headers=headers)
        assert page.locator(".material-page").inner_text() == pages[1]
        page.get_by_role("button",name="录音与字幕",exact=True).click()
        page.get_by_role("searchbox",name="查找字幕文字或时间").fill("01:33–01:50")
        assert page.locator(".cue-row").count() == 1
        page.get_by_text("校订本句字幕",exact=True).click()
        page.get_by_label("字幕文字",exact=True).fill("闭环极点都在左半平面。")
        page.get_by_text("保存本句校订",exact=True).click()
        page.locator(".cue-detail p").get_by_text("闭环极点都在左半平面。").wait_for()
        assert page.get_by_role("button",name="播放选中片段").count() == 0
        page.set_viewport_size({"width":390,"height":844})
        page.locator(".catalog-row").first.click()
        page.locator(".cue-row").first.click()
        assert page.locator(".cue-detail p").inner_text() == cues[0]["excerpt"]
        assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
        page.get_by_role("button",name="返回目录",exact=False).click()
        page.get_by_role("button",name="全部",exact=True).click()
        page.get_by_placeholder("查找资料名称").fill("没有这份资料")
        page.get_by_text("没有匹配的资料。",exact=True).wait_for()
        page.get_by_role("button",name="添加资料").click()
        assert page.get_by_role("dialog").is_visible()
        page.get_by_role("button",name="发布课件").click()
        page.get_by_text("请选择要添加的文件。",exact=True).wait_for()
        page.keyboard.press("Escape")
        assert not errors
        browser.close()
