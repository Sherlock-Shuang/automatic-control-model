"""Student practice works without a server. Opening sources and submitting feedback are explicit."""
from pathlib import Path
import json
import os
import shutil
from urllib.parse import urlsplit

import pytest

from deploy.native.prepare_web import prepare

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def shipped_map():
    public=prepare("student")/"public"
    with pw.sync_playwright() as runner:
        candidates=(runner.chromium.executable_path,shutil.which("chromium"),shutil.which("google-chrome"),
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        binary=next((p for p in candidates if p and Path(p).is_file()),None)
        if not binary:
            pytest.skip("Requires local Chromium")
        browser=runner.chromium.launch(executable_path=binary)
        yield browser,public
        browser.close()


def setup(shipped_map,width,query):
    browser,public=shipped_map
    ctx=browser.new_context(viewport={"width":width,"height":850},has_touch=width<768)
    seen,errors=[],[]
    def serve(route):
        req=route.request
        u=urlsplit(req.url)
        if u.path=="/course-entry":
            return route.fulfill(json={"url":"https://fixture.vercel.run/course-native","token":"test","expires":9999999999})
        if u.hostname=="student.test":
            path=public / ("student/index.html" if u.path=="/" else u.path.lstrip("/"))
            return route.fulfill(path=path) if path.is_file() else route.fulfill(status=404)
        h={"Access-Control-Allow-Origin":"*","Access-Control-Allow-Headers":"Content-Type, Authorization",
           "Access-Control-Allow-Methods":"GET,POST,OPTIONS","Access-Control-Expose-Headers":"X-Course-Chat"}
        if req.method=="OPTIONS":
            return route.fulfill(status=204,headers=h)
        op=u.path.removeprefix("/course-native/student")
        seen.append((req.method,op))
        clip=dict(kind="video",id="V1",digest="rev",title="第 3 讲",transcript="demo.md",time_range="02:01–02:10",
                  start_ms=121000,end_ms=130000,excerpt="峰值时间由阻尼振荡频率决定。",playable=False)
        sources=[dict(kind="book",page=69,id="S1",title="自动控制原理",excerpt="峰值时间"),clip]
        if op=="/topics/peak/resources":
            return route.fulfill(headers=h,json={"partial":False,"sources":sources,
                                                  "teacher_guide":r"老师核对过的讲解，先计算 $\omega_d$。"})
        if op=="/recordings/cues":
            return route.fulfill(headers=h,json=[clip])
        if op=="/feedback/ASK":
            if req.method=="POST":
                item=req.post_data_json
                if seen.count(("POST",op))==1:
                    assert item["example"] and not item["evaluation"]
                else:
                    assert item["evaluation"]["consent"] and item["evaluation"]["turn"]==1
                return route.fulfill(headers=h,json={"saved":True})
            return route.fulfill(headers=h,json={"title":"随堂反馈","closed":False})
        if op=="/feedback/DEMO":
            if req.method=="POST":
                payload=req.post_data_json
                assert payload["location"].startswith("知识点 3.1.3 峰值时间") and not payload["example"]
                assert "check" not in str(payload)
                return route.fulfill(headers=h,json={"saved":True})
            return route.fulfill(headers=h,json={"title":"随堂反馈","closed":False})
        if op=="/chats":
            assert b'name="first"' in req.post_data_buffer and b'true' in req.post_data_buffer
            answer={"content":r"先算 $\omega_d$。[S1] 再对照课堂片段 [V1]。","guide":True,
                    "topic_ids":["peak"],"role":"assistant","sources":sources,
                    "measurement":{"id":"a"*32,"mode":"guide","elapsed_ms":10,"status":"ok"}}
            return route.fulfill(headers={**h,"X-Course-Chat":"newtoken"},content_type="application/x-ndjson",
                                 body=json.dumps({"type":"result","answer":answer})+"\n")
        errors.append(op)
        return route.fulfill(status=404,headers=h)
    ctx.route("**/*",serve)
    p=ctx.new_page()
    p.on("pageerror",lambda exc:errors.append(str(exc)))
    p.set_default_timeout(6500)
    p.goto("https://student.test/"+query)
    return ctx,p,seen,errors


def press(p,label):
    p.get_by_role("button",name=label,exact=True).click()


def check(p,name):
    assert p.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
    if os.getenv("PILOT_SCREENSHOTS"):
        p.evaluate("document.fonts.ready")
        p.screenshot(path=Path(os.environ["PILOT_SCREENSHOTS"])/(name+"-"+str(p.viewport_size["width"])+".png"))


@pytest.mark.parametrize("width",[1440,390,320])
def test_plan_attempt_undo_and_check_sources(shipped_map,width,tmp_path):
    ctx,p,seen,errors=setup(shipped_map,width,"?topic=peak")
    try:
        press(p,"设为学习目标")
        assert p.locator(".study-plan li [aria-current]").count()==1
        assert p.locator(".study-plan li").count()>=5
        check(p,"goal")
        p.locator(".study-plan summary").click()
        p.locator(".study-choice").first.click()
        p.locator(".study-result .katex").wait_for()
        assert p.locator(".study-choice.is-wrong").count()==1
        check(p,"result")
        press(p,"学习诊断")
        p.locator(".study-miss summary").first.click()
        assert "上次选了" in p.locator(".study-miss").inner_text()
        check(p,"practice")
        with p.expect_download() as result:
            press(p,"导出记录")
        out=tmp_path/"record.json"
        result.value.save_as(out)
        data=json.loads(out.read_text("utf-8"))
        assert len(data["data"])==1 and not data["data"][0]["events"][0]["correct"]
        p.reload()
        p.locator(".study-tag.state-retry").first.wait_for(state="attached")
        assert p.locator(".study-plan").count()==1
        press(p,"学习诊断")
        press(p,"回练错题")
        p.locator(".study-choice").nth(2).click()
        press(p,"再练一题")
        positions=p.evaluate("""async()=>{
          const {curriculum,progress}=await import('/student/study-map.js');
          const topic=(await curriculum()).byId.get('peak'), stat=progress(topic);
          return {wrong:stat.wrong.length, next:topic.checks[stat.next].correct}
        }""")
        assert positions["wrong"]==0
        p.locator(".study-choice").nth(positions["next"]).click()
        assert p.locator(".study-route .study-tag").inner_text()=="连对两题"
        assert p.evaluate("""async()=>{
          const {curriculum,progress}=await import('/student/study-map.js');
          return progress((await curriculum()).byId.get('peak'),undefined,Date.now()+8*86400000).state
        }""")=="later"
        assert not seen
        press(p,"对照原文")
        p.locator(".study-guide",has_text="老师核对过的讲解").wait_for()
        assert p.locator(".study-guide summary").inner_text()=="教师讲解与出处"
        press(p,"课堂 02:01–02:10")
        p.locator(".cue-list").wait_for()
        assert "峰值时间" in p.locator("#reader .cue").first.inner_text()
        check(p,"map-with-reader")
        press(p,"关闭阅读面板")
        press(p,"反馈这个难点")
        p.get_by_label("课堂码",exact=True).fill("DEMO")
        press(p,"进入课堂")
        assert "PDF 第 69 页" in p.get_by_label("反馈对应的课程位置").input_value()
        assert not [x for x in seen if x[0]=="POST"]
        press(p,"提交反馈")
        p.get_by_text("课堂反馈已提交。").wait_for()
        assert seen.count(("POST","/feedback/DEMO"))==1 and not errors
    finally:
        ctx.close()


def test_one_turn_can_open_practice_and_keep_draft(shipped_map):
    ctx,p,seen,errors=setup(shipped_map,1440,"")
    try:
        p.locator("#question").fill("二阶系统的峰值时间怎么计算？")
        press(p,"发送")
        p.locator(".answer-body .katex").first.wait_for()
        assert "chat=newtoken" in p.url and seen==[("POST","/chats")]
        assert p.locator(".answer-body .cite").count()==2
        p.locator("#question").fill("原来写的问题")
        p.locator("#question").evaluate("x=>x.setSelectionRange(0,3)")
        p.locator(".study-from-answer button").first.click()
        press(p,"带着问题问助教")
        assert p.locator("#question").input_value().startswith("原来写的问题\n")
        press(p,"课堂反馈")
        p.get_by_label("课堂码",exact=True).fill("ASK")
        press(p,"进入课堂")
        p.get_by_label("附上本条对话中的一组问答").check()
        choice=p.get_by_label("同意把这道题用于问答评测")
        assert not choice.is_checked()
        press(p,"提交反馈")
        p.get_by_text("本次反馈未授权",exact=False).wait_for()
        choice.check()
        press(p,"提交反馈")
        p.get_by_text("已同意本题评测",exact=False).wait_for()
        assert seen.count(("POST","/feedback/ASK"))==2
        assert not errors
    finally:
        ctx.close()
