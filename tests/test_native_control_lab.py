"""Exercise the local step-response experiment through the shipped student site."""
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pytest

from deploy.native.prepare_web import prepare

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def lab_browser():
    public = prepare("student") / "public"
    with playwright.sync_playwright() as runner:
        binaries = (runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        binary = next((name for name in binaries if name and Path(name).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium")
        browser = runner.chromium.launch(executable_path=binary)
        yield browser, public
        browser.close()


def open_page(browser, public, width, path="/"):
    context = browser.new_context(viewport={"width": width, "height": 860}, has_touch=width < 768)
    requests = []

    def serve(route):
        uri = urlsplit(route.request.url)
        if uri.hostname != "student.test" or uri.path == "/course-entry":
            requests.append(uri.path)
            return route.fulfill(status=503)
        path = public / "student/index.html" if uri.path == "/" else public / uri.path.lstrip("/")
        return route.fulfill(path=path) if path.is_file() else route.fulfill(status=404)

    context.route("**/*", serve)
    page = context.new_page()
    page.set_default_timeout(8000)
    page.goto("https://student.test" + path)
    page.locator(".quick-dialog").wait_for(state="attached")
    return context, page, requests


def navigate(page, name):
    if not page.locator("#course-rail").is_visible():
        page.get_by_role("button", name="打开导航").click()
    page.get_by_role("button", name=name, exact=True).click()
    assert page.locator("main h1").inner_text() == name


def test_step_response_matches_independent_integrator(lab_browser):
    """Use SciPy's state-space simulation of the transfer function as reference."""
    signal = pytest.importorskip("scipy.signal")
    import numpy as np

    context, page, requests = open_page(*lab_browser, width=1440, path="/?lab=step")
    try:
        page.get_by_role("heading", name="二阶系统的阶跃响应").wait_for()
        assert page.locator("main h1").inner_text() == "控制实验"
        t = np.linspace(0, 12, 241)
        for z, w in [(0.1, 5), (.35, 2), (.95, 1), (1, 2), (1.05, 2), (2, .5)]:
            _, expected = signal.step(([w * w], [1, 2 * z * w, w * w]), T=t)
            actual = page.evaluate("""async ({z,w,t}) => {
              const {responseAt} = await import('/student/control-lab.js');
              return t.map(seconds => responseAt({z,w}, seconds));
            }""", {"z": z, "w": w, "t": t.tolist()})
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)
        navigate(page, "课程答疑")
        assert "lab=step" not in page.url
        page.reload()
        page.get_by_role("textbox", name="课程问题").wait_for()
        assert page.locator("main h1").inner_text() == "课程答疑"
        assert not requests
    finally:
        context.close()


@pytest.mark.parametrize("width", [1440, 390])
def test_experiment_draft_persistence_comparison_and_export(lab_browser, width, tmp_path):
    context, page, requests = open_page(*lab_browser, width=width)
    try:
        draft = page.get_by_role("textbox", name="课程问题")
        draft.fill("我的问题先保留")
        draft.evaluate("field=>field.setSelectionRange(1, 4)")
        assert page.locator("#lab-preview polyline").count() > 1
        if width < 768:
            page.get_by_role("button", name="二阶响应实验").click()
        else:
            navigate(page, "控制实验")
        page.get_by_role("heading", name="二阶系统的阶跃响应").wait_for()
        plot = page.get_by_role("img", name="单位阶跃响应对照图", exact=False)
        requests.clear()  # The draft composer is allowed to prewarm before the lab opens.
        assert plot.is_visible()
        page.evaluate("() => document.fonts.ready")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=tmp_path / f"control-lab-{width}.png", full_page=True)
        slider = page.get_by_role("slider", name="阻尼比")
        frequency = page.get_by_role("slider", name="自然频率")
        table = page.locator(".lab-readings")

        def row(name):
            return table.get_by_role("row").filter(has=page.get_by_role("rowheader", name=name, exact=True))

        def set_value(control, value):
            control.evaluate("""(slider, value) => {
              slider.value = value; slider.dispatchEvent(new Event('input', {bubbles:true}));
            }""", value)

        probe = page.get_by_role("slider", name="对比时刻（秒）")
        assert page.locator("[data-time]").inner_text() == "1.68 s"
        assert page.locator("[data-current]").inner_text() == "1.309"
        assert page.locator("[data-reference]").inner_text() == "0.849"
        probe.press("Home")
        assert page.locator("[data-current]").inner_text() == "0.000"
        assert page.locator("[data-reference]").inner_text() == "0.000"
        probe.click(position={"x": probe.bounding_box()["width"] / 2, "y": 6})
        assert float(probe.input_value()) == pytest.approx(5, abs=.05)
        assert row("超调量").get_by_role("cell").first.inner_text() == "30.9%"
        assert row("阻尼状态").get_by_role("cell").first.inner_text() == "欠阻尼"
        assert row("峰值时间").get_by_role("cell").first.inner_text() == "1.68 秒"
        set_value(slider, 1)
        assert row("阻尼状态").get_by_role("cell").first.inner_text() == "临界阻尼"
        assert row("闭环极点").get_by_role("cell").first.inner_text() == "-2.00（重根）"
        page.get_by_role("button", name="将当前曲线设为对照").click()
        pinned = plot.locator(".lab-base").get_attribute("points")
        set_value(slider, 1.5)
        set_value(frequency, 3)
        assert plot.locator(".lab-current").get_attribute("points") != pinned
        assert plot.locator(".lab-base").get_attribute("points") == pinned
        assert row("闭环极点").get_by_role("cell").first.inner_text() == "-1.15，-7.85"
        assert row("阻尼状态").get_by_role("cell").all_inner_texts() == ["过阻尼", "临界阻尼"]
        assert row("峰值时间").get_by_role("cell").first.inner_text() == "无有限峰值"
        page.get_by_label("观察时长").select_option("20")
        probe.press("End")
        assert page.locator("[data-time]").inner_text() == "20.00 s"
        observation = page.get_by_role("textbox", name="我的预测与观察")
        observation.fill("提高阻尼后，原来的峰值消失。")
        navigate(page, "课程答疑")
        navigate(page, "控制实验")
        assert slider.input_value() == "1.5" and frequency.input_value() == "3"
        assert observation.input_value() == "提高阻尼后，原来的峰值消失。"
        assert page.get_by_label("观察时长").input_value() == "20"
        with page.expect_download() as artifact:
            page.get_by_role("button", name="导出实验记录").click()
        file = tmp_path / "experiment.md"
        artifact.value.save_as(file)
        content = file.read_text("utf-8")
        for expected in ("0–20 秒", "ζ = 1.50", "ωₙ = 3.0 rad/s", "ζ = 1.00",
                         "-1.15，-7.85", "-2.00（重根）", "过阻尼 | 临界阻尼", observation.input_value()):
            assert expected in content
        page.get_by_role("button", name="带着参数问助教").click()
        assert page.locator("main h1").inner_text() == "课程答疑"
        question = draft.input_value()
        assert "我的问题先保留" in question and "ζ = 1.50" in question and "提高阻尼后" in question
        assert all(path == "/course-entry" for path in requests)  # The prepared question is not sent.
        page.reload()
        navigate(page, "控制实验")
        assert slider.input_value() == "1.5" and frequency.input_value() == "3"
        page.get_by_role("button", name="恢复初始参数").click()
        assert slider.input_value() == "0.35" and frequency.input_value() == "2"
        assert probe.input_value() == "1.68"
        assert page.get_by_label("观察时长").input_value() == "10"
        assert observation.input_value() == "提高阻尼后，原来的峰值消失。"
    finally:
        context.close()


@pytest.mark.parametrize("width", [1440, 390])
def test_empty_study_pages_keep_the_draft(lab_browser, width):
    context, page, _ = open_page(*lab_browser, width=width)
    try:
        question = page.get_by_role("textbox", name="课程问题")
        question.fill("阻尼比与峰值时间有什么关系？")
        for title in ("学习笔记", "复习卡"):
            navigate(page, title)
            page.get_by_role("button", name="去提问", exact=True).click()
            assert question.input_value() == "阻尼比与峰值时间有什么关系？"
            assert question.evaluate("field => document.activeElement === field")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    finally:
        context.close()
