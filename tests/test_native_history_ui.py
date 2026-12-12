"""Check browser-local chat organization without any live classroom data."""
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pytest

from deploy.native.prepare_web import prepare

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def site():
    public = prepare("student") / "public"
    headers = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, OPTIONS",
               "Access-Control-Allow-Headers": "Authorization, Content-Type"}

    def serve(route):
        url = urlsplit(route.request.url)
        if url.path == "/course-entry":
            return route.fulfill(json={"token": "student-test", "expires": 9999999999,
                                       "url": "https://fixture.vercel.run/course-native"})
        if url.hostname == "fixture.vercel.run":
            if route.request.method == "OPTIONS":
                return route.fulfill(status=204, headers=headers)
            assert route.request.method == "GET" and url.path.endswith("/chats/older")
            return route.fulfill(headers=headers, json={"messages": [
                {"role": "user", "content": "闭环极点怎样决定稳定性？"},
                {"role": "assistant", "content": "考察闭环极点的实部。", "sources": []}]})
        file = public / "student/index.html" if url.path == "/" else public / url.path.lstrip("/")
        return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)

    with playwright.sync_playwright() as runner:
        options = (runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                   r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        exe = next((p for p in options if p and Path(p).is_file()), None)
        if not exe:
            pytest.skip("Needs Chromium")
        browser = runner.chromium.launch(executable_path=exe)
        yield browser, serve
        browser.close()


def test_browser_chat_organization_and_restore(site, tmp_path):
    browser, serve = site
    context = browser.new_context(viewport={"width": 1440, "height": 940})
    context.route("**/*", serve)
    page, sibling = context.new_page(), context.new_page()
    page.set_default_timeout(8000)
    sibling.set_default_timeout(8000)
    page.goto("https://student.test/")
    page.evaluate("""() => {
        localStorage.setItem('ac.student.recents', JSON.stringify([
            {token:'older',title:'闭环极点怎样决定稳定性？'},
            {token:'newer',title:'旧标题'}
        ]));
        localStorage.setItem('ac.student.history.newer', JSON.stringify({
            token:'newer',title:'阶跃响应的峰值时间',updated:100
        }));
    }""")
    page.reload()
    sibling.goto("https://student.test/")
    rail = page.locator("#recent-list")
    assert rail.locator("button").first.inner_text() == "阶跃响应的峰值时间"
    rail.get_by_role("button", name="整理对话 闭环极点怎样决定稳定性？").click()
    page.get_by_role("button", name="置顶", exact=True).click()
    sibling.locator("#recent-list .history-pin").wait_for()
    assert rail.locator("button").first.inner_text() == "闭环极点怎样决定稳定性？"
    rail.locator(".history-title").first.click()
    page.get_by_text("考察闭环极点的实部。").wait_for()
    rail.locator(".history-more").first.click()
    page.get_by_label("对话标题").fill("极点专题 <img src=x onerror=alert()>")
    page.get_by_role("button", name="保存标题").click()
    page.reload()
    page.get_by_text("考察闭环极点的实部。").wait_for()
    assert page.locator("h1").inner_text() == "极点专题 <img src=x onerror=alert()>"
    assert rail.locator("img").count() == 0
    rail.locator(".history-more").first.click()
    page.get_by_label("对话标题").fill("极点与稳定性")
    page.get_by_role("button", name="保存标题").click()
    page.get_by_role("button", name="新建对话", exact=True).click()
    page.screenshot(path=tmp_path / "history-sidebar.png")
    for _ in range(2):
        rail.locator(".history-more").first.click()
        page.get_by_role("button", name="归档", exact=True).click()
    assert rail.locator(".history-title").count() == 0
    assert rail.get_by_role("button", name="管理对话").inner_text() == "查看归档"
    page.keyboard.press("Control+k")
    page.get_by_role("combobox").fill("已归档")
    page.get_by_role("option", name="已归档对话，整理").click()
    dialog = page.get_by_role("dialog", name="管理对话")
    dialog.get_by_role("searchbox").fill("闭环 决定")
    assert dialog.locator(".history-title").count() == 1
    dialog.locator(".history-title").click()
    page.get_by_text("考察闭环极点的实部。").wait_for()
    assert rail.locator(".history-title").count() == 0
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("button", name="打开导航").click()
    rail.get_by_role("button", name="管理对话").click()
    assert dialog.get_by_role("button", name="已归档").get_attribute("aria-pressed") == "true"
    assert dialog.evaluate("d => d.scrollWidth <= d.clientWidth")
    page.screenshot(path=tmp_path / "history-phone.png")
    dialog.get_by_role("button", name="整理对话 极点与稳定性").click()
    page.get_by_role("button", name="恢复到对话列表").click()
    sibling.locator("#recent-list .history-title").filter(has_text="极点与稳定性").wait_for()
    page.keyboard.press("Escape")
    page.get_by_role("button", name="打开导航").click()
    assert rail.locator(".history-title").inner_text() == "极点与稳定性"
    rail.locator(".history-more").click()
    page.get_by_role("button", name="取消置顶").click()
    sibling.locator("#recent-list .history-pin").wait_for(state="detached")
    context.close()
