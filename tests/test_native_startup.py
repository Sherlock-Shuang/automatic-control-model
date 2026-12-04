"""Exercise classroom navigation while the main JavaScript module is still downloading."""
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pytest

from deploy.native import prepare_web

playwright = pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize("role", ["student", "teacher"])
def test_classroom_navigation_before_and_after_module_start(role, tmp_path, monkeypatch):
    source = prepare_web.ROOT / "deploy/native"
    shutil.copytree(source, tmp_path / "deploy/native")
    monkeypatch.setattr(prepare_web, "ROOT", tmp_path)
    public = prepare_web.prepare(role) / "public"
    module_path = f"/{role}/{role}.js"
    held = []

    def serve(route):
        url = urlsplit(route.request.url)
        if url.path == module_path:
            held.append(route)
            return
        if url.path == "/course-entry":
            return route.fulfill(json={"token": "test", "url": "https://fixture.vercel.run/course-native",
                                       "expires": 9999999999})
        if url.hostname == "fixture.vercel.run":
            headers = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, OPTIONS",
                       "Access-Control-Allow-Headers": "Authorization, Content-Type"}
            if route.request.method == "OPTIONS":
                return route.fulfill(status=204, headers=headers)
            if url.path.endswith("/evaluations"):
                return route.fulfill(headers=headers, json={"groups": {}, "modes": {}, "metrics": {}, "rows": []})
            return route.fulfill(status=404, headers=headers)
        file = public / role / "index.html" if url.path == "/" else public / url.path.lstrip("/")
        if file.is_file():
            return route.fulfill(path=file)
        return route.fulfill(status=404)

    with playwright.sync_playwright() as runner:
        choices = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                   r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((p for p in choices if p and Path(p).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium.")
        browser = runner.chromium.launch(executable_path=binary)
        page = browser.new_page()
        page.set_default_timeout(8000)
        page.route("**/*", serve)
        page.goto(f"https://{role}.test/", wait_until="commit")
        if role == "student":
            page.get_by_role("textbox", name="课程问题").fill("闭环极点如何影响稳定性？")
        heading = page.get_by_role("heading", level=1)
        library = page.get_by_role("button", name="课程资料", exact=True)
        library.click()
        assert heading.inner_text() == "课程资料"
        last_title = "课堂反馈" if role == "student" else "问答评测"
        tab = page.get_by_role("button", name=last_title, exact=True)
        tab.click()
        assert heading.inner_text() == last_title
        assert tab.get_attribute("aria-current") == "page"

        assert len(held) == 1
        held.pop().fulfill(path=public / module_path.lstrip("/"))
        page.wait_for_load_state("load")
        if role == "student":
            page.get_by_placeholder("请输入老师提供的课堂码").wait_for()
        else:
            page.get_by_text("当前筛选下没有问答样本。", exact=True).wait_for()
        assert heading.inner_text() == last_title
        assert tab.get_attribute("aria-current") == "page"
        if role == "student":
            page.get_by_role("button", name="课程答疑", exact=True).click()
            assert page.get_by_role("textbox", name="课程问题").input_value() == "闭环极点如何影响稳定性？"
        page.keyboard.press("Control+k")
        finder = page.get_by_role("dialog", name="快速查找")
        query = finder.get_by_role("combobox")
        query.fill("没有这个栏目")
        assert finder.get_by_role("status").is_visible()
        query.fill("课堂 反馈")
        assert finder.get_by_role("option").count() == 1
        query.dispatch_event("keydown", {"key":"Enter", "isComposing":True})
        assert finder.is_visible()
        query.press("Enter")
        assert finder.is_hidden()
        assert heading.inner_text() == "课堂反馈"

        rail = page.locator("#course-rail")
        page.get_by_role("button", name="收起侧栏").click()
        assert round(rail.bounding_box()["width"]) == 56
        assert tab.is_visible()
        page.set_viewport_size({"width":390, "height":844})
        assert rail.is_hidden()
        menu = page.get_by_role("button", name="打开导航")
        menu.click()
        assert page.locator("#course-drawer").evaluate("d => d.matches(':modal')")
        rail.get_by_role("button", name="快速查找").click()
        assert finder.is_visible()
        assert not page.locator("#course-drawer").evaluate("d => d.open")
        query.fill("课程资料")
        query.press("Enter")
        assert heading.inner_text() == "课程资料"
        menu.click()
        page.keyboard.press("Escape")
        assert rail.is_hidden()
        assert menu.evaluate("b => document.activeElement === b")
        menu.click()
        page.set_viewport_size({"width":1280, "height":820})
        page.wait_for_function("!document.querySelector('#course-drawer').open")
        assert round(rail.bounding_box()["width"]) == 56
        page.get_by_role("button", name="展开侧栏").click()
        assert round(rail.bounding_box()["width"]) == 240
        browser.close()
