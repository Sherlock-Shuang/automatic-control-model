"""Exercise the student composer in Chromium, using a controlled answer stream."""
from pathlib import Path
import shutil
from urllib.parse import urlsplit

import pytest

playwright = pytest.importorskip("playwright.sync_api")
SITE = Path(__file__).resolve().parents[1] / "deploy/native"


def serve(route):
    path = urlsplit(route.request.url).path
    if path == "/course-entry":
        return route.fulfill(json={"token": "test", "url": "https://fixture.vercel.run/course-native",
                                   "expires": 9999999999})
    if path == "/student/":
        content = (SITE/"student/index.html").read_text(encoding="utf-8")
        content = content.replace("<head>", '<head><meta name="course-role" content="student">')
        return route.fulfill(body=content, content_type="text/html; charset=utf-8")
    file = SITE/path.lstrip("/")
    if not file.is_file():
        return route.fulfill(status=404)
    return route.fulfill(path=file)


@pytest.mark.parametrize("width", [390, 1440])
def test_search_textbook_from_draft_and_quote_result(width):
    with playwright.sync_playwright() as runner:
        choices = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                   r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((p for p in choices if p and Path(p).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium.")
        browser = runner.chromium.launch(executable_path=binary)
        page = browser.new_page(viewport={"width": width, "height": 844}, has_touch=width < 760)
        page.set_default_timeout(8000)
        page.route("**/*", serve)
        page.add_init_script("""const original=window.fetch;
          window.fetch=(url, opts) => {
            if(!String(url).startsWith('https://fixture.vercel.run')) return original(url,opts);
            const path=new URL(url);
            if(path.pathname.endsWith('/book/search')){
              if(path.searchParams.get('q')==='反馈')return new Promise(done=>{
                window.finishOldQuery=()=>done(Response.json([]));
              });
              return Promise.resolve(Response.json(Array.from({length:7},(_,i)=>({
                page:20+i,excerpt:'用稳态误差衡量系统的稳态精度。',title:'自动控制原理'
              }))));
            }
            if(path.pathname.endsWith('/pages/25')){
              const png=atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+yXGQAAAAASUVORK5CYII=');
              return Promise.resolve(new Response(Uint8Array.from(png,c=>c.charCodeAt(0)),
                {headers:{'Content-Type':'image/png','X-Course-Pages':'30'}}));
            }
            return Promise.resolve(Response.json({}));
          };""")
        page.goto("https://student.test/student/")
        question = page.get_by_role("textbox", name="课程问题")
        question.fill("这个结论对斜坡输入成立吗？")
        page.get_by_role("button", name="搜教材", exact=True).click()
        field = page.get_by_role("searchbox", name="在教材内搜索")
        field.fill("反馈")
        field.press("Enter")
        page.wait_for_function("Boolean(window.finishOldQuery)")
        field.fill("稳态误差")
        field.press("Enter")
        page.get_by_text("找到 7 个相关页").wait_for()
        page.evaluate("window.finishOldQuery()")
        assert page.locator(".search-hit mark").count() == 5
        page.get_by_role("button", name="查看更多结果").click()
        assert page.locator(".search-hit:focus strong").inner_text() == "教材 PDF 第 25 页"
        page.locator(".search-hit:focus").press("Enter")
        page.get_by_role("button", name="引用这段提问").click()
        assert question.input_value() == "这个结论对斜坡输入成立吗？"
        assert "25" in page.locator("#attachments").inner_text()
        assert page.locator("#reader").is_visible() == (width >= 1080)
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        browser.close()



def test_new_draft_survives_stream_and_failed_question_can_be_restored():
    with playwright.sync_playwright() as runner:
        choices = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                   r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((p for p in choices if p and Path(p).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium.")
        browser = runner.chromium.launch(executable_path=binary)
        page = browser.new_page(viewport={"width": 1000, "height": 820})
        page.set_default_timeout(8000)
        page.route("**/*", serve)
        page.add_init_script("""const original=window.fetch;
          window.accepted=[];
          window.fetch=(url, opts) => {
            if(!String(url).startsWith('https://fixture.vercel.run')) return original(url,opts);
            if(url.endsWith('/student/chats'))return new Promise(done=>{
              window.createChat=()=>done(Response.json({token:'testchat'}));
            });
            if(url.endsWith('/answer')){
              window.accepted.push([opts.body.get('question'),opts.body.get('image')?.name]);
              return Promise.resolve(new Response(new ReadableStream({start(c){window.answerStream=c;}})));
            }
            return Promise.resolve(Response.json({messages:[]}));
          };
          window.emitEvent = data => window.answerStream.enqueue(new TextEncoder().encode(JSON.stringify(data)+'\\n'));
        """)
        page.goto("https://student.test/student/")
        assert page.evaluate("performance.getEntriesByType('resource').every(r=>!r.name.endsWith('/katex.min.js'))")
        question = page.locator("#question")
        question.fill("第一行")
        question.dispatch_event("keydown", {"key":"Enter", "isComposing":True})
        assert page.evaluate("window.accepted.length") == 0
        question.press("Shift+Enter")
        question.press("A")
        assert question.input_value() == "第一行\nA"
        question.evaluate("""field=>{
          const data=new DataTransfer();
          data.items.add(new File(['sample'],'题图.png',{type:'image/png'}));
          field.dispatchEvent(new ClipboardEvent('paste',{bubbles:true,cancelable:true,clipboardData:data}));
        }""")
        assert "题图.png" in page.locator("#attachments").inner_text()
        question.press("Enter")
        page.wait_for_function("typeof window.createChat === 'function'")
        assert question.input_value() == ""
        question.fill("我正在写追问")
        page.evaluate("window.createChat()")
        page.wait_for_function("window.accepted.length===1")
        assert page.evaluate("window.accepted[0]") == ["第一行\nA","题图.png"]
        page.locator('[data-view="feedback"]').click()
        page.get_by_placeholder("请输入老师提供的课堂码").wait_for()
        page.locator('[data-view="chat"]').click()
        assert question.input_value() == "我正在写追问"
        page.evaluate("window.emitEvent({type:'delta',text:'公式 $x'})")
        page.evaluate("window.emitEvent({type:'delta',text:'$。'})")
        page.wait_for_selector(".answer-body math")
        assert page.evaluate("performance.getEntriesByType('resource').filter(r=>r.name.endsWith('/katex.min.js')).length") == 1
        page.evaluate("window.originalMath=document.querySelector('.answer-body math')")
        page.evaluate("window.emitEvent({type:'delta',text:'继续讲解。'})")
        page.get_by_text("继续讲解。", exact=False).last.wait_for()
        assert page.evaluate("window.originalMath===document.querySelector('.answer-body math')")
        page.evaluate(r"""window.emitEvent({type:'delta',text:'\n\n### 劳斯表\n- **参数 $K>0$**\n\n| 行 | 值 |\n|---|---|\n| 一 | $|s|$ |\n'})""")
        page.get_by_role("heading", name="劳斯表").wait_for()
        page.locator(".answer-body li strong math").wait_for()
        page.locator(".answer-body td math").wait_for()
        assert page.locator(".answer-body tr").count() == 2
        assert page.evaluate("window.originalMath===document.querySelector('.answer-body math')")
        page.evaluate("window.emitEvent({type:'delta',text:'补充说明。\\n'.repeat(70)})")
        page.wait_for_function("document.documentElement.scrollHeight > innerHeight*2 && scrollY > 600")
        page.evaluate("scrollTo(0,350)")
        page.locator('[data-view="feedback"]').click()
        assert page.evaluate("scrollY") == 0
        page.locator('[data-view="chat"]').click()
        assert abs(page.evaluate("scrollY") - 350) <= 1
        page.evaluate("scrollTo(0,0);window.emitEvent({type:'delta',text:'再补充一句。'})")
        page.wait_for_function("document.querySelector('.answer-body').textContent.includes('再补充一句')")
        assert page.evaluate("window.scrollY") == 0
        page.evaluate("""() => {window.emitEvent({type:'result',answer:{role:'assistant',content:'公式 $x$。继续讲解。'}});
                                 window.answerStream.close();}""")
        page.wait_for_function("!document.querySelector('#send').disabled")
        assert question.input_value() == "我正在写追问"
        bottom_gap = page.locator("#composer").evaluate("node=>innerHeight-node.getBoundingClientRect().bottom")
        assert 0 <= bottom_gap < 45
        question.press("Enter")
        page.wait_for_function("window.accepted.length===2")
        page.evaluate("window.answerStream.close()")
        page.get_by_text("已恢复本次提问", exact=False).wait_for()
        assert question.input_value() == "我正在写追问"
        question.press("Enter")
        page.wait_for_function("window.accepted.length===3")
        question.fill("准备接着问的新问题")
        page.evaluate("window.answerStream.close()")
        restore = page.get_by_role("button", name="恢复本次提问", exact=True)
        restore.click()
        assert question.input_value() == "准备接着问的新问题"
        question.fill("")
        restore.click()
        assert question.input_value() == "我正在写追问"
        page.reload()
        assert question.input_value() == "我正在写追问"
        page.locator("#new-chat").click()
        assert question.input_value() == ""
        page.get_by_role("button", name="举例理解稳态误差").click()
        assert question.input_value() == "什么是稳态误差？能举一个例子吗？"
        page.reload()
        assert question.input_value() == "什么是稳态误差？能举一个例子吗？"
        page.locator("#recent-list button").first.click()
        assert question.input_value() == "我正在写追问"
        question.fill("")
        page.reload()
        assert question.input_value() == ""

        mobile = browser.new_context(is_mobile=True,has_touch=True,viewport={"width":390,"height":844})
        mobile.route("**/*",serve)
        phone = mobile.new_page()
        phone.goto("https://student.test/student/")
        phone.locator("#question").fill("手机第一行")
        phone.locator("#question").press("Enter")
        assert phone.locator("#question").input_value() == "手机第一行\n"
        browser.close()


def test_three_tabs_keep_all_questions_in_search_after_refresh():
    import json

    chats = {}
    headers = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
               "Access-Control-Allow-Headers": "Authorization,Content-Type"}

    def site(route):
        req, url = route.request, urlsplit(route.request.url)
        if url.hostname != "fixture.vercel.run":
            return serve(route)
        if req.method == "OPTIONS":
            return route.fulfill(status=204, headers=headers)
        if url.path.endswith("/chats"):
            identity = f"qa-{len(chats)}"
            chats[identity] = []
            return route.fulfill(headers=headers, json={"token": identity})
        identity = url.path.split("/chats/")[1].split("/")[0]
        if url.path.endswith("/answer"):
            question = req.post_data_buffer.decode("utf-8").split('\r\n\r\n')[1].split('\r\n')[0]
            answer = {"role":"assistant", "content":question + "的回答", "sources":[]}
            chats[identity] = [{"role":"user", "content":question}, answer]
            return route.fulfill(headers=headers, content_type="application/x-ndjson",
                                 body=json.dumps({"type":"result", "answer":answer}) + "\n")
        return route.fulfill(headers=headers, json={"messages":chats[identity]})

    with playwright.sync_playwright() as runner:
        choices = [runner.chromium.executable_path, shutil.which("chromium"), shutil.which("google-chrome"),
                   r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
        binary = next((p for p in choices if p and Path(p).is_file()), None)
        if not binary:
            pytest.skip("Requires local Chromium.")
        browser = runner.chromium.launch(executable_path=binary)
        ctx = browser.new_context()
        ctx.route("**/*", site)
        tabs = [ctx.new_page() for _ in range(3)]
        questions = []
        for tab in tabs:
            tab.goto("https://student.test/student/")
        for batch in range(4):
            for column, tab in enumerate(tabs):
                question = f"回归 {batch + 1}-{column + 1}"
                questions.append(question)
                tab.locator("#new-chat").click()
                tab.locator("#question").fill(question)
                tab.locator("#composer").evaluate("form => form.requestSubmit()")
            for tab in tabs:
                tab.locator(".answer-body").filter(has_text="的回答").wait_for()
        tab = tabs[0]
        tab.reload()
        for question in questions:
            tab.locator("#quick-find").click()
            tab.get_by_role("combobox").fill(question)
            tab.get_by_role("option", name=question + "，对话").click()
            tab.locator(".answer-body").get_by_text(question + "的回答", exact=True).wait_for()
        assert len(chats) == 12
        browser.close()
