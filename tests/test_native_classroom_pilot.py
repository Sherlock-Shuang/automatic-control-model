"""Two shipped frontends, two browser profiles and the real pilot API, with a temporary DB."""
from pathlib import Path
import os
import shutil
from urllib.parse import urlsplit
import time

import pytest

from deploy.native.prepare_web import prepare
from backend.api import classroom_pilot

playwright = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def pilot_chrome():
    sites = {role: prepare(role) / "public" for role in ("student", "teacher")}
    with playwright.sync_playwright() as runner:
        candidates = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                      r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((v for v in candidates if v and Path(v).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium")
        browser = runner.chromium.launch(executable_path=binary)
        yield browser, sites
        browser.close()


@pytest.fixture()
def sites(pilot_chrome, tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from fastapi.middleware.cors import CORSMiddleware

    monkeypatch.setenv("COURSE_PILOT_DATABASE", str(tmp_path / "database.sqlite3"))
    app = FastAPI()
    app.include_router(classroom_pilot.student, prefix="/student")
    app.include_router(classroom_pilot.teacher, prefix="/teacher")
    app.add_middleware(CORSMiddleware, allow_origins=["https://student.test", "https://teacher.test"],
                       allow_headers=["Authorization", "Content-Type", "X-Classroom-Owner"],
                       allow_methods=["GET", "POST", "PUT", "DELETE"])
    browser, hosted = pilot_chrome
    errors, profiles = [], []
    with TestClient(app) as client:
        def site(role, width, path):
            origin = "https://" + role + ".test"
            context = browser.new_context(viewport=dict(width=width, height=860), has_touch=width < 768,
                                          accept_downloads=True)
            profiles.append(context)
            public = hosted[role]

            def route_handler(route):
                req = route.request
                uri = urlsplit(req.url)
                if uri.hostname == role + ".test":
                    if uri.path == "/course-entry":
                        return route.fulfill(json=dict(url="https://fixture.vercel.run/course-native", token=role,
                                                       expires=int(time.time())+300))
                    asset = public / (role+"/index.html" if uri.path == "/" else uri.path.lstrip("/"))
                    return route.fulfill(path=asset) if asset.is_file() else route.fulfill(status=404)
                assert uri.hostname == "fixture.vercel.run"
                op = uri.path.removeprefix("/course-native")
                assert op.startswith("/"+role+"/") and "pilot_manage" not in req.url
                if req.method != "OPTIONS":
                    assert req.headers["authorization"] == "Bearer "+role
                if "/pilots" not in op:
                    errors.append(op)
                    return route.fulfill(status=404)
                r = client.request(req.method, op, headers=req.headers, content=req.post_data_buffer)
                return route.fulfill(status=r.status_code, headers=dict(r.headers), body=r.content)

            context.route("**/*", route_handler)
            p = context.new_page()
            p.on("pageerror", lambda exc: errors.append(str(exc)))
            p.on("dialog", lambda dialog: dialog.accept())
            p.set_default_timeout(6500)
            p.goto(origin+path)
            return p
        yield site
        for profile in profiles:
            profile.close()
        assert not errors


def screenshot(page, name):
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    assert not page.locator(".trial-dialog[open]").evaluate_all("ds=>ds.some(d=>d.scrollWidth>d.clientWidth+1)")
    if os.getenv("PILOT_SCREENSHOTS"):
        page.evaluate("document.fonts.ready")
        page.screenshot(path=Path(os.environ["PILOT_SCREENSHOTS"]) / (name+"-"+str(page.viewport_size["width"])+".png"))


def click(p, text):
    p.get_by_role("button", name=text, exact=True).click()


def fill(p, title):
    for i, field in enumerate(p.locator(".trial-dialog textarea").all()):
        field.fill(title+str(i))
    click(p, "提交"+title)
    p.locator(".trial-saved").wait_for()


@pytest.mark.parametrize("width", [1440,390])
def test_classroom_flow_reconnect_blind_review_and_export(sites, width, tmp_path):
    t = sites("teacher", width, "/?pilot=1")
    t.get_by_role("button", name="生成试点码").wait_for()
    screenshot(t, "create")
    t.get_by_text("调整课次与前后测参数", exact=False).click()
    t.get_by_label("前测 A ζ").fill("0.4")
    assert t.get_by_role("button", name="生成试点码").is_disabled()
    click(t, "更新预览")
    t.locator(".pilot-guide[open]").first.wait_for()
    click(t, "生成试点码")
    code=t.locator(".pilot-code strong").inner_text()
    assert code.startswith("P-")
    screenshot(t, "code")
    one = sites("student", width, "/?pilot="+code)
    two = sites("student", width, "/?pilot="+code)
    screenshot(one,"consent")
    for p in (one,two):
        click(p,"同意并参加前测")
        p.locator(".trial-dialog textarea").first.wait_for()
        assert p.locator(".trial-dialog .trial-pair").inner_text().find("0.4") >= 0
    screenshot(one,"test")
    one.locator(".trial-dialog textarea").first.fill("保留的草稿")
    click(one,"返回课程")
    one.reload()
    if width < 768:
        click(one,"打开导航")
    click(one,"课堂反馈")
    click(one,"回到试点 "+code)
    assert one.locator(".trial-dialog textarea").first.input_value()=="保留的草稿"
    fill(one, "前测")
    fill(two, "前测")
    t.reload()
    click(t,"随机分组，开始练习")
    t.get_by_role("button",name="开始后测").wait_for()
    for p in (one,two):
        click(p,"刷新进度")
        p.locator(".trial-dialog .lab-plot").wait_for()
    assert one.locator(".trial-dialog input[type=range]").count()+two.locator(".trial-dialog input[type=range]").count()==2
    for p in (one,two):
        interactive=p.locator(".trial-dialog input[type=range]").count()
        screenshot(p, "interactive" if interactive else "fixed")
        if interactive:
            curve=p.locator(".trial-dialog .lab-current")
            before=curve.get_attribute("points")
            p.get_by_label("阻尼比 ζ",exact=True).press("ArrowRight")
            assert curve.get_attribute("points")!=before
            click(p,"恢复初始曲线")
            assert curve.get_attribute("points")==before
        click(p,"我已完成练习")
        p.get_by_text("已确认练习。",exact=False).wait_for()
    for move, label in [("开始后测", "收卷，匿名评分"), ("收卷，匿名评分", "逐卷评分")]:
        click(t,"刷新进度")
        t.wait_for_function("() => !Array.from(document.querySelectorAll('#pilot button')).find(b=>b.textContent==='刷新进度')?.disabled")
        click(t, move)
        t.get_by_text(label, exact=True).first.wait_for()
        if move=="开始后测":
            for p in (one,two):
                click(p,"刷新进度")
                p.locator(".trial-dialog textarea").first.wait_for()
                fill(p, "后测")
    t.locator(".pilot-student-answer").first.wait_for()
    assert t.get_by_role("button", name="确认成绩，生成报告").is_disabled()
    screenshot(t,"review")
    for k in range(4):
        for i in range(3):
            t.locator(".pilot-rubric").nth(i).locator("button").nth(i).click()
        click(t,"保存并继续")
        t.wait_for_function("(k)=>document.querySelector('#pilot .pilot-counts strong').textContent===String(k)",arg=k+1)
    click(t,"确认成绩，生成报告")
    t.get_by_text("前后测配对结果",exact=True).wait_for()
    screenshot(t,"report")
    for name, content in [("下载试点报告","两组"),("导出配对成绩","试点编号"),("导出分项成绩","后测峰值时间")]:
        with t.expect_download() as pending:
            click(t,name)
        artifact=tmp_path / pending.value.suggested_filename
        pending.value.save_as(artifact)
        assert content in artifact.read_text("utf-8-sig")
    click(one,"刷新进度")
    one.locator(".trial-recap").first.wait_for()
    assert one.locator(".trial-scores").inner_text().count("3 / 6")==2
    screenshot(one,"myresult")
    click(one,"回到学习地图练习「超调量」")
    one.locator(".study-quiz").wait_for()
    assert "超调" in one.locator(".study-route h3").inner_text()
