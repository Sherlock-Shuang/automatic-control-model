"""Check a saved answer and its sources through the real student page in Chromium."""
from io import BytesIO
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pytest
from PIL import Image

from deploy.native import prepare_web

playwright = pytest.importorskip("playwright.sync_api")


def serve_reader(page, public, image):
    book = {"id": "S1", "page": 81, "title": "自动控制原理", "bbox": [19, 190, 936, 228]}
    clip = {"kind": "video", "title": "反馈控制与稳定性", "transcript": "lecture", "digest": "test",
            "start_ms": 12000, "end_ms": 18000, "time_range": "00:12–00:18", "excerpt": "闭环系统的稳定性取决于闭环极点的位置。"}
    additional = {**clip, "start_ms": 18000, "end_ms": 27000, "time_range": "00:18–00:27", "excerpt": "我们可以从系统的自然响应来理解这个结论。"}
    messages = [{"role": "user", "content": "闭环极点的位置，为什么会影响系统稳定性？"},
                {"role": "assistant", "content": "对连续时间线性系统，闭环极点决定自然响应中各项随时间的变化。 [S1]\n\n当所有极点的实部都为负时，每一项都会逐渐衰减。因此，即使初始状态偏离平衡位置，系统也能逐步回到平衡状态。老师在课堂上用一个例子解释了这一点。 [V1]",
                 "reading_source": {**book, "passage": 0, "quote": "闭环系统"},
                 "sources": [book, {**clip, "id": "V1"}, {**book,"id":"S2","page":82}]}]
    gets = []

    def route_request(route):
        url = urlsplit(route.request.url)
        if url.path == "/course-entry":
            return route.fulfill(json={"token": "test", "url": "https://fixture.vercel.run/course-native", "expires": 9999999999})
        if url.hostname == "fixture.vercel.run":
            headers = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                       "Access-Control-Allow-Headers": "Authorization, Content-Type", "Access-Control-Expose-Headers": "X-Course-Pages"}
            if route.request.method == "OPTIONS":
                return route.fulfill(status=204, headers=headers)
            path = url.path.removeprefix("/course-native/student")
            gets.append((path, url.query))
            if path == "/chats/sample":
                return route.fulfill(headers=headers, json={"messages": messages})
            if path == "/recordings/cues":
                return route.fulfill(headers=headers, json=[clip, additional])
            if path.endswith("/text"):
                n = int(path.split("/")[-2])
                return route.fulfill(headers=headers, json={"page": n, "printed": n - 8,
                    "passages": [{"page": n, "excerpt": "闭环系统的稳定性。"},
                                 {"page": n, "excerpt": "极点 $s=-2$ 对应的响应会衰减。"}]})
            if path == "/chats/sample/notes" and route.request.method == "POST":
                return route.fulfill(headers=headers, json={"added": True})
            if path.startswith("/book/pages/"):
                return route.fulfill(headers={**headers, "X-Course-Pages": "321"}, content_type="image/png", body=image)
            return route.fulfill(status=404, headers=headers)
        file = public / "student/index.html" if url.path == "/" else public / url.path.lstrip("/")
        return route.fulfill(path=file) if file.is_file() else route.fulfill(status=404)

    page.route("**/*", route_request)
    page.goto("https://student.test/?chat=sample")
    return gets


@pytest.mark.parametrize("width", [1440, 390])
def test_ask_beside_source_or_return_from_mobile(width, tmp_path, monkeypatch):
    shutil.copytree(prepare_web.ROOT / "deploy/native", tmp_path / "deploy/native")
    monkeypatch.setattr(prepare_web, "ROOT", tmp_path)
    public = prepare_web.prepare("student") / "public"
    image = BytesIO()
    Image.new("RGB", (120, 210), "white").save(image, format="PNG")
    with playwright.sync_playwright() as runner:
        binaries = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((p for p in binaries if p and Path(p).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium.")
        browser = runner.chromium.launch(executable_path=binary)
        page = browser.new_page(viewport={"width": width, "height": 820})
        page.set_default_timeout(8000)
        gets = serve_reader(page, public, image.getvalue())
        field = page.locator("#question")
        cite = page.locator('.answer-body .cite[data-source-id="S1"]')
        more = page.locator(".more-sources")
        more.wait_for()
        assert more.locator("button").is_hidden()
        more.locator("summary").click()
        assert "82" in more.get_by_role("button").inner_text()
        more.locator("summary").click()
        field.fill("想再看一个例子")
        cite.click()
        reader = page.locator("#reader")
        reader.get_by_role("img", name="教材 PDF 第 81 页").wait_for()
        assert reader.evaluate("el=>el.matches(':modal')") == (width < 1080)
        if width >= 1080:
            assert field.bounding_box()["x"] + field.bounding_box()["width"] <= reader.bounding_box()["x"]
            field.fill("实部为零时呢？")
            page.set_viewport_size({"width": 880, "height": 820})
            page.wait_for_function("document.querySelector('#reader').matches(':modal')")
            page.set_viewport_size({"width": width, "height": 820})
            page.wait_for_function("document.body.classList.contains('reader-docked')")
        reader.get_by_role("button", name="下一页").click()
        reader.get_by_role("img", name="教材 PDF 第 82 页").wait_for()
        reader.get_by_role("button", name="回到引用页").click()
        reader.get_by_role("img", name="教材 PDF 第 81 页").wait_for()
        assert [url for path, url in gets if path == "/book/pages/81"] == ["bbox=19,190,936,228"]
        assert not any(path.endswith("/text") for path, _ in gets)
        reader.get_by_role("button", name="放大原页").click()
        assert reader.locator(".page-viewport").evaluate("el=>el.scrollWidth > el.clientWidth")
        reader.get_by_role("button", name="适应宽度").click()
        if width >= 1080:
            reader.get_by_role("button", name="框选题图").click()
            frame = reader.locator(".crop-frame").bounding_box()
            x, y = frame["x"] + 10, frame["y"] + 20
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 100, y + 85, steps=6)
            page.mouse.up()
            reader.get_by_role("button", name="把选区加入提问").click()
            page.wait_for_function("document.querySelector('#question-image').files.length===1")
            assert reader.is_visible()
            # The subsequent Escape should return to a still-mounted source trigger.
            cite.click()
            reader.get_by_role("img", name="教材 PDF 第 81 页").wait_for()
        reader.get_by_role("button", name="段落精读").click()
        reader.get_by_text("闭环系统的稳定性。", exact=True).wait_for()
        def select_words(quote, start, end):
            quote.evaluate("""(node, offsets) => {
              const range = document.createRange();
              range.setStart(node.firstChild, offsets[0]); range.setEnd(node.firstChild, offsets[1]);
              const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
            }""", [start, end])
        first = reader.locator(".reading-passage").first
        select_words(first, 0, 4)
        reader.get_by_text("已选 4 字").wait_for()
        with page.expect_request(lambda req: req.method == "POST" and req.url.endswith("/notes")) as saved:
            reader.get_by_role("button", name="存为笔记", exact=True).click()
        assert saved.value.post_data_json["source"] == {"kind":"book","page":81,"passage":0,"quote":"闭环系统"}
        reader.get_by_role("button", name="下一页").click()
        page.wait_for_function("localStorage.getItem('ac.student.book.page')==='82'")
        assert reader.locator("#reader-selection").is_hidden()
        assert reader.get_by_role("button", name="段落精读").get_attribute("aria-pressed") == "true"
        reader.locator(".reading-passage").nth(1).locator("math").wait_for()
        reader.locator(".passage-math").evaluate("""node => {
           const r=document.createRange(); r.selectNodeContents(node.querySelector('math'));
           const sel=getSelection(); sel.removeAllRanges(); sel.addRange(r);
        }""")
        reader.get_by_text("已选 6 字").wait_for()
        reader.get_by_role("button", name="带入提问", exact=True).click()
        assert "$s=-2$" in page.locator("#attachments").inner_text()
        assert "82" in page.locator("#attachments").inner_text()
        assert reader.is_visible() == (width >= 1080)
        cite.click()
        reader.get_by_role("img", name="教材 PDF 第 81 页").wait_for()
        reader.locator("#close-reader").focus()
        page.keyboard.press("Escape")
        reader.wait_for(state="hidden")
        page.wait_for_function("document.activeElement.matches('.answer-body button')")
        page.locator('.answer-body .cite[data-source-id="V1"]').click()
        reader.locator(".cue-list .source-row").nth(1).click()
        reader.locator(".cue").get_by_text("我们可以从系统的自然响应来理解这个结论。").wait_for()
        assert sum(path == "/recordings/cues" for path, _ in gets) == 1
        reader.get_by_role("button", name="引用这段提问").click()
        assert field.input_value() == ("实部为零时呢？" if width >= 1080 else "想再看一个例子")
        assert "00:18" in page.locator("#attachments").inner_text()
        assert field.evaluate("el=>el===document.activeElement")
        assert reader.is_visible() == (width >= 1080)
        if reader.is_visible():
            reader.locator("#close-reader").click()
        page.locator(".message.user .asked-passage").click()
        assert reader.locator("mark.linked-text").inner_text() == "闭环系统"
        assert reader.get_by_role("button", name="段落精读").get_attribute("aria-pressed") == "true"
        browser.close()
