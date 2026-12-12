"""Review a saved answer independently of the conversation that created it."""
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pytest

from deploy.native.prepare_web import prepare

playwright = pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize("width", [1440, 390])
def test_review_card_from_history_and_reschedule(width, tmp_path):
    public = prepare("student") / "public"
    token = "a" * 43
    question = "二阶系统的阻尼比对超调有什么影响？"
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": r"当 $0 < \zeta < 1$ 时，阻尼比越大，超调量越小。[S1]",
         "sources": [{"id": "S1", "page": 70, "title": "自动控制原理", "excerpt": "欠阻尼系统的阶跃响应。"}]},
    ]

    def serve(route):
        uri = urlsplit(route.request.url)
        if uri.path == "/course-entry":
            return route.fulfill(json={"token": "test", "url": "https://fixture.vercel.run/course-native",
                                       "expires": 9999999999})
        if uri.hostname == "fixture.vercel.run":
            headers = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, OPTIONS",
                       "Access-Control-Allow-Headers": "Authorization, Content-Type"}
            if route.request.method == "OPTIONS":
                return route.fulfill(status=204, headers=headers)
            if uri.path.endswith("/chats/" + token):
                return route.fulfill(json={"messages": messages}, headers=headers)
            if uri.path.endswith("/book/pages/70"):
                headers.update({"Access-Control-Expose-Headers": "X-Course-Pages", "X-Course-Pages": "395"})
                return route.fulfill(body='<svg xmlns="http://www.w3.org/2000/svg" width="100" height="120"/>',
                                     content_type="image/svg+xml", headers=headers)
            return route.fulfill(status=404, headers=headers)
        file = public / "student/index.html" if uri.path == "/" else public / uri.path.lstrip("/")
        return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)

    with playwright.sync_playwright() as runner:
        browsers = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((name for name in browsers if name and Path(name).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium")
        browser = runner.chromium.launch(executable_path=binary)
        page = browser.new_page(viewport={"width": width, "height": 900}, has_touch=width < 768)
        page.set_default_timeout(8000)
        page.route("**/*", serve)
        page.clock.install()

        def navigate():
            if not page.locator("#course-rail").is_visible():
                page.get_by_role("button", name="打开导航").click()
            page.locator('nav [data-view="review"]').click()

        page.goto("https://student.test/?chat=" + token)
        page.get_by_role("button", name="制成复习卡", exact=True).click()
        editor = page.get_by_role("dialog", name="制成复习卡")
        assert editor.get_by_label("问题").input_value() == question
        editor.get_by_label("问题").fill("为什么阻尼越大，超调越小？")
        editor.get_by_role("button", name="保存复习卡").click()
        page.get_by_role("button", name="编辑复习卡", exact=True).wait_for()
        assert page.locator("#due-count").inner_text() == "1"
        page.goto("https://student.test/")
        navigate()
        assert page.locator(".review-prompt").inner_text() == "为什么阻尼越大，超调越小？"
        assert page.locator(".review-result").count() == 0
        page.get_by_role("button", name="显示答案").click()
        page.locator(".review-result math").wait_for(state="attached")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.screenshot(path=tmp_path / f"review-{width}.png", full_page=True)
        page.locator(".review-result .cite").click()
        page.get_by_role("img", name="教材 PDF 第 70 页").wait_for()
        page.locator("#close-reader").click()
        page.get_by_role("button", name="回到原对话").click()
        page.get_by_role("button", name="编辑复习卡", exact=True).wait_for()
        assert token in page.url
        navigate()
        page.get_by_role("button", name="显示答案").click()
        page.get_by_role("button", name="记住了").click()
        page.get_by_text("今天的卡片已复习完", exact=False).wait_for()
        assert page.locator("#due-count").is_hidden()
        page.get_by_role("button", name="撤销", exact=True).click()
        page.get_by_role("button", name="显示答案").click()
        page.get_by_role("button", name="忘了").click()
        page.reload()
        navigate()
        page.get_by_text("今天的卡片已复习完", exact=False).wait_for()
        page.clock.fast_forward(601_000)
        page.get_by_role("button", name="显示答案").wait_for()
        page.get_by_role("button", name="编辑", exact=True).click()
        editor = page.get_by_role("dialog", name="编辑复习卡")
        editor.get_by_label("答案").fill("再检查闭环极点位置。")
        editor.get_by_role("button", name="保存复习卡").click()
        page.get_by_role("button", name="显示答案").click()
        page.get_by_text("再检查闭环极点位置。", exact=True).wait_for()
        page.once("dialog", lambda dialog: dialog.accept())
        page.get_by_role("button", name="删除", exact=True).click()
        page.locator(".review-empty").wait_for()
        assert not page.evaluate("Object.keys(localStorage).some(key => key.startsWith('ac.student.review.v1.'))")
        browser.close()
