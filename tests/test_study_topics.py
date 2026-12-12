"""Catalog invariants, evidence checks, adaptive follow-ups and first-turn streaming."""
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.api import native_student, native_teacher
from backend.services import course_answer, course_evaluation, course_materials, course_video
from backend.services import study_topics as study


def test_catalog_is_a_connected_prerequisite_dag():
    data=json.loads(study.CATALOG.read_text("utf-8"))
    topics=study.topics()
    assert len(data["chapters"])==10
    assert len(data["topics"])==len(topics)>=35
    assert len(study._guide_questions())==len(topics)
    visited, active, prompts=set(), set(), set()
    def visit(key):
        assert key not in active
        if key in visited:
            return
        active.add(key)
        for dep in topics[key]["needs"]:
            visit(dep)
        active.remove(key)
        visited.add(key)
    for key, t in topics.items():
        visit(key)
        assert t["id"] == key and t["title"] and t["anchor"] and t["guide"] and t["ask"]
        assert key=="feedback" or t["needs"]
        assert len(t["checks"])==3
        for q in t["checks"]:
            assert q["q"] not in prompts and q["why"] and len(set(q["choices"]))==3
            assert q["correct"] in range(3)
            prompts.add(q["q"])
    assert len(prompts)>=105
    assert set(int(t["section"].split(".")[0]) for t in topics.values())==set(range(1,11))
    assert sum(len(t["needs"]) for t in topics.values())>=34


@pytest.fixture
def client(tmp_path,monkeypatch):
    for k,v in [("COURSE_MATERIALS_DATABASE","materials.db"),("COURSE_TRANSCRIPTS_DIR","clips"),
                ("COURSE_FEEDBACK_DATABASE","feedback.db"),("COURSE_CHAT_DATABASE","chat.db"),
                ("COURSE_EVALUATION_DATABASE","evaluation.db"),("COURSE_GUIDES_DATABASE","guides.db")]:
        monkeypatch.setenv(k,str(tmp_path/v))
    monkeypatch.delenv("COURSE_LIBRARY_ORIGIN",raising=False)
    monkeypatch.setenv("COURSE_ANSWER_MODE","model")
    topic=study.topics()["peak"]
    monkeypatch.setattr(study.course_sources, "course_page_passages", lambda page:
        [{"page":page, "title":"自动控制原理", "excerpt":"第一次峰值时间与阻尼振荡频率成反比。"}] if page==topic["page"] else [])
    course_video.save_transcript("课堂.md",("[视频时间 00:08-00:12] 峰值时间的定义\n"
                                           "[视频时间 00:12-00:22] 第一个峰值出现的时间").encode())
    course_materials.publish("第3讲.txt","二阶系统的峰值时间与阻尼振荡频率".encode())
    app=FastAPI()
    app.include_router(native_student.router)
    app.include_router(native_teacher.router)
    with TestClient(app) as api:
        yield api


def test_citation_requires_real_anchor_and_keeps_exact_clip(client,monkeypatch):
    data=client.get("/student/topics/peak/resources").json()
    assert [s["id"] for s in data["sources"]]==["S1","V1","P1"]
    assert data["sources"][1]["time_range"]=="00:08–00:22"
    v=data["sources"][1]
    verified=native_student._reference({**v,"excerpt":"学生修改的原话"},[])
    assert verified["excerpt"]==v["excerpt"]
    assert client.get("/student/topics/not-here/resources").status_code==404
    assert study.guide_answer("什么是传递函数？") is None
    assert study.guide_answer("二阶系统的峰值时间怎么计算？换成 2 rad/s 呢？") is None
    monkeypatch.setattr(study.course_sources,"course_page_passages",lambda page:[])
    assert study.guide_answer("二阶系统的峰值时间怎么计算？") is None
    assert not any(s["kind"]=="book" for s in client.get("/student/topics/peak/resources").json()["sources"])


def test_single_round_trip_saves_chat_and_still_differentiates_guide_from_generation(client,monkeypatch):
    def should_not_generate():
        raise AssertionError("the verified short guide must not call a provider")
    monkeypatch.setattr(course_answer,"model_components",should_not_generate)
    response=client.post("/student/chats",data={"question":"请问 二阶系统的峰值时间怎么计算?", "first":"true"})
    assert response.status_code==200 and response.headers["content-type"].startswith("application/x-ndjson")
    token=response.headers["x-course-chat"]
    events=[json.loads(line) for line in response.text.splitlines()]
    assert [e["type"] for e in events]==["status","delta","result"]
    answer=events[-1]["answer"]
    assert answer["guide"] and answer["topic_ids"]==["peak"] and answer["measurement"]["mode"]=="guide"
    assert "[S1]" in answer["content"] and "[V1]" in answer["content"] and "[P1]" in answer["content"]
    assert "guide" in course_evaluation.MODES
    saved=client.get("/student/chats/"+token).json()["messages"]
    assert len(saved)==2 and saved[1]["topic_ids"]==["peak"]
    assert client.post("/student/chats",data={"first":"true"}).status_code==422
    assert client.post("/student/chats").status_code==201
    assert client.post("/student/chats",data={"first":"true", "question":"思考", "reference":"{}"}).status_code==404


def test_explicit_context_and_followup_do_not_become_a_guide(client,monkeypatch):
    calls=[]
    monkeypatch.setattr(study,"guide_answer",lambda q:calls.append(q))
    monkeypatch.setattr(native_student.library,"answer_sources",lambda query:([],[]))
    monkeypatch.setattr(native_student.book,"search_book_passages",lambda query:[])
    def offline():
        raise RuntimeError("no external services in test")
    q=study.topics()["peak"]["ask"]
    for ctx in [{"attached_source":{"page":69,"excerpt":"例题"}},{"image_context":"题图"}, {"previous":[
            {"role":"user","content":"前面的问题"},{"role":"assistant","content":"上次的讲解"}]}]:
        row=list(course_answer.answer_events(q,ctx.pop("previous",[]),components=offline,**ctx))[-1]
        assert not row["answer"].get("guide")
    assert calls==[]


def test_course_location_summary_requires_exact_opt_in(client):
    teacher=client.post("/teacher/lessons",json={"title":"第三讲"}).json()
    path="/student/feedback/"+teacher["code"]
    t=study.topics()["peak"]
    location=f"知识点 {t['section']} {t['title']} · 教材 PDF 第 {t['page']} 页"
    for i,level in enumerate(["想再看一个例题","需要重新讲解","理解了","需要重新讲解"]):
        r=client.post(path,json={"receipt":str(i)*33,"level":level,"location":location if i<3 else "随便填的课程位置"})
        assert r.status_code==200
    view=client.get("/teacher/lesson",headers={"X-Classroom-Owner":teacher["owner"]}).json()
    assert len(view["entries"])==4 and len(view["topics"])==1
    result=view["topics"][0]
    assert result["id"]=="peak" and (result["repeat"],result["examples"],result["total"])==(1,1,3)
    assert "topics" not in client.get(path).json()


def test_only_use_meaningful_recording_matches():
    assert study._resource_weight({"kind":"video","excerpt":"离散系统的劳斯判据"},"routh",["劳斯判据"])==0
    assert study._resource_weight({"kind":"video","excerpt":"风执时间等于 OmigaD 分之派"},"peak",["峰值时间"])>0
    assert study._resource_weight({"kind":"video","excerpt":"别处也有时间"},"peak",["峰值时间"])==0
    assert study.related_topics("怎样计算二阶系统的峰值时间？", [{"page":69}])[0]=="peak"
    assert not study.related_topics("今天天气怎么样", [{"page":69}])


def test_checked_equation_is_exact_and_keeps_the_original(tmp_path, monkeypatch):
    book = study.course_sources
    bad = (r"$$\sigma_{\mathrm{p}}\% = \mathrm{e}^{-\frac{\zeta\mathrm{x}}{\sqrt{1-\mathrm{x}^{2}}}}"
           r"\times 100\% \tag{3 - 38}$$")
    fixed = book.checked_math(bad)
    assert r"\zeta\pi" in fixed and r"\sqrt{1-\zeta^2}" in fixed and r"\mathrm{x}" not in fixed
    assert book.checked_math(fixed) == fixed
    for other in [bad.replace("x", "y"), bad.replace("38", "39"), r"$\sigma=x$"]:
        assert book.checked_math(other) == other
    path = tmp_path / "list.json"
    raw = json.dumps([{"page_idx": 68, "type": "equation", "text": bad}])
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setattr(book, "CONTENT_LIST", path)
    assert fixed in book.course_page_text(69)
    row, = book.course_page_passages(69)
    assert row["checked_math"] and row["excerpt"] == fixed
    source, = book.build_course_sources([{"content": bad}])
    assert source["excerpt"] == fixed and source["page"] == 69
    assert path.read_text(encoding="utf-8") == raw


def test_parameter_lookup_does_not_narrow_down_other_requests():
    eligible = course_answer._formula_lookup
    match = [{"topic": "overshoot"}]
    assert eligible("标准欠阻尼二阶系统增大阻尼比，超调怎么变？", match)
    assert not eligible("标准欠阻尼二阶系统增大阻尼比，超调怎么变？", [])
    for query in ("阶跃响应的最大超调量按什么基准用百分比表示？", "二阶系统超调量的定义是什么？",
                  "视频里二阶系统的超调量例题", "如何从二阶系统的脉冲响应提取峰值时间？",
                  "请推导二阶系统峰值时间公式", "二阶系统有零点时，超调量如何变化？"):
        assert not eligible(query, match)
    assert not eligible("二阶系统临界阻尼下的峰值时间怎么求？", match)
    qualify = course_answer._qualify_step_formula
    qualified = qualify("峰值时间减半。")
    assert "零点" in qualified and "初始状态为零" in qualified and qualify(qualified) == qualified
    assert qualify("还缺少输入条件。") == "还缺少输入条件。"


def test_teacher_guide_is_exact_separate_and_withdrawable(client, monkeypatch):
    def forbid():
        raise AssertionError("approved exact questions do not go to a provider")
    monkeypatch.setattr(course_answer, "model_components", forbid)
    item = next(t for t in client.get("/teacher/guides").json() if t["id"] == "peak")
    assert item["state"] == "draft" and item["excerpt"] and len(item["evidence"]) == 64
    alias = "该怎样计算二阶系统的峰值时间？"
    text = r"欠阻尼二阶系统的单位阶跃先算 $\omega_d$，再求 $t_p=\pi/\omega_d$。"
    body = {"version": "", "evidence": item["evidence"], "answer": text, "aliases": [alias],
            "confirmed": True}
    url = "/teacher/guides/peak"
    for change in [{"confirmed":False}, {"aliases":[item["question"]]}, {"aliases":[alias,alias]},
                   {"evidence":"0"*64}, {"answer":"答案 [S2] 没核对。"}, {"answer":"不要发出 ?chat=private"},
                   {"aliases":["零初始条件下，什么是传递函数？"] * 5}]:
        assert client.post(url,json={**body,**change}).status_code == 422
    assert client.post("/student/guides/peak",json=body).status_code == 404
    active = client.post(url, json=body).json()
    assert active["state"]=="active" and len(active["version"])==32
    assert client.post(url,json=body).status_code == 422
    visible = client.get("/student/topics/peak/resources").json()
    assert visible["teacher_guide"] == text
    assert "aliases" not in visible and active["version"] not in str(visible)
    assert study.guide_answer(item["question"])["teacher_guide"]
    assert not study.guide_answer(alias+"换作三阶呢？")
    result = client.post("/student/chats",data={"question":alias,"first":"true"})
    answer = json.loads(result.text.splitlines()[-1])["answer"]
    assert answer["teacher_guide"] and answer["measurement"]["mode"] == "teacher"
    assert text in answer["content"] and "[V1]" in answer["content"] and "[S1]" in answer["content"]
    monkeypatch.setattr(study.course_sources,"course_page_passages",lambda p:[
        {"page":p,"title":"新版","excerpt":"峰值时间与振荡频率的关系在新版换了个说法。"}])
    assert "teacher_guide" not in client.get("/student/topics/peak/resources").json()
    assert study.guide_answer(alias) is None
    stale = next(t for t in client.get("/teacher/guides").json() if t["id"] == "peak")
    assert stale["state"] == "stale" and stale["answer"] == text
    again = {**body, "version": active["version"]}
    assert client.post(url, json=again).status_code == 422
    updated = client.post(url, json={**again,"evidence": stale["evidence"]}).json()
    assert updated["state"] == "active" and updated["version"] != active["version"]
    assert client.post(url+"/withdraw",json={"version":active["version"]}).status_code == 422
    assert client.post(url+"/withdraw",json={"version":updated["version"]}).json()["state"] == "draft"
    assert study.guide_answer(alias) is None and not study.guide_answer(item["question"])["teacher_guide"]
    saved=client.get("/student/chats/"+result.headers["x-course-chat"]).json()["messages"][-1]
    assert text in saved["content"]


def test_same_question_does_not_normalize_distinct_units_or_math():
    key = study._question
    assert key("请问 二 阶系统的静差？") == key("二阶系统的静差")
    assert key("增益为 1 2") != key("增益为 12")
    assert key("时间是 2 ms") != key("时间是 2 Ms")
    assert key("极点为 +1") != key("极点为 -1")


def test_only_promote_verified_joint_context_and_retain_formulas(client, monkeypatch):
    from langchain_core.runnables import RunnableLambda
    from langchain_core.messages import AIMessageChunk
    t = study.topics()["peak"]
    rows = ["到达第一峰", r"$$t_p=\pi/\omega_d$$", "峰值时间与振荡频率有关",
            "最大百分比超调量", r"$$M_p=e^{-a}$$", "超调量随阻尼变化"]
    monkeypatch.setattr(study.course_sources, "course_page_passages", lambda page: [
        {"page":page, "title":"自动控制原理", "excerpt":text} for text in rows] if page==t["page"] else [])
    monkeypatch.setattr(study.course_sources, "search_book_passages", lambda query: [
        {"id":"S1", "page":269, "excerpt":"相平面法可以分析二阶系统的性能指标。"}])
    def no_embeddings(*args, **kwargs):
        raise AssertionError("a verified joint formula lookup must not query an encoder")
    monkeypatch.setattr(study.remote_library, "answer_sources", no_embeddings)
    def materials(q, limit, semantic):
        assert not semantic
        return []
    monkeypatch.setattr(study.remote_library, "search_materials", materials)
    calls=[]
    def components():
        def forbid():
            calls.append("embedding")
            raise AssertionError("The verified evidence is sufficient")
        return forbid, lambda _: RunnableLambda(lambda i: AIMessageChunk(content="从公式可得 [S1]。")), \
            RunnableLambda(lambda i: calls.append(i["context"]) or i)
    q = "二阶系统在自然频率改变后，峰值时间和最大超调量如何变化？"
    answer = list(course_answer.answer_events(q, [], components=components))[-1]["answer"]
    assert len(calls)==1 and "t_p" in calls[0] and "M_p" in calls[0]
    assert not answer.get("guide") and not answer.get("extractive") and not answer.get("error")
    assert [s["id"] for s in answer["sources"]]==["S1","V1"]
    assert answer["sources"][0]["page"]==69
    assert answer["sources"][1]["time_range"]=="00:08–00:22"
    assert study.matched_sections("正反馈系统怎样判断实轴上的根轨迹？")==[]
    assert study.matched_sections("含零点系统如何计算峰值时间？")==[]
    assert study.matched_sections("三阶系统最大超调量怎样算？")==[]
    assert study.matched_sections("劳斯表出现全零行如何处理？")==[]
    assert study.matched_sections("离散系统的劳斯判据怎么用？")==[]


def test_reject_directory_and_domain_mismatch():
    ok=course_answer._eligible_source
    wrong={"kind":"video","excerpt":"对于采样系统，也可以用劳斯判据分析其稳定性，但稳定区域是单位原类。"}
    assert not ok(wrong,"怎样用劳斯判据找右半平面的根？")
    assert ok(wrong,"对比离散和连续系统，如何使用劳斯判据？")
    assert not ok({"excerpt":"3.3.1 稳态误差的概念 66  3.3.2 稳态误差的计算 67  3.3.3 主扰动 70"},"稳态误差是什么")
    assert ok({"excerpt":"见 3.3.1 的定义和 3.3.2 的计算，稳态误差为零。"},"稳态误差是什么")


def test_sampling_bridge_and_consecutive_samples_are_not_continuous_only():
    ok = course_answer._eligible_source
    q = "零阶保持器在采样系统中起什么作用？"
    assert ok({"excerpt":"零阶保持器恢复连续信号，将采样值保持至下一时刻。"},q)
    assert ok({"kind":"video","topic":"hold","excerpt":"在两个连续彩样时刻之间保持长量"},q)
    assert ok({"excerpt":"连续两次检测间隔为一个周期。"},q)
    assert not ok({"excerpt":"左半平面是连续系统的稳定区域。"},q)
    assert not ok({"excerpt":"采样系统的极点位于单位圆内。"},"怎样判断连续系统的稳定性？")
    assert ok({"excerpt":"采样后用单位圆判稳。"},"连续系统经采样后怎样判断稳定性？")


def test_qualifier_spelling_adds_chinese_phrases_without_rewriting_math():
    terms = study.course_sources._prose_terms
    assert "全可控" in terms("状态（完全）可控")
    assert "全可观" in terms("系统为(完全)可观测的")
    assert "完全" in terms("系统为(完全)可观测的")
    assert "gs" not in terms("G(s)的幅值")
    assert "稳定性" not in terms("稳定（注）性")


def test_learning_objectives_are_searchable_without_using_stored_answers(monkeypatch):
    def section(t):
        return {"page": t["page"], "kind":"book", "excerpt": t["anchor"]}
    monkeypatch.setattr(study,"book_source",section)
    for key, item in study.topics().items():
        blocks = study.matched_sections(item["ask"])
        assert blocks and blocks[0]["topic"] == key, key
    for query, topic in [("非线性系统中用描述函数法要满足哪些条件？","describing"),
                         ("在工作点做小偏差线性化，有什么限制？","linear"),
                         ("用 Z 变换分析离散系统有什么好处？","ztransform"),
                         ("闭环系统的极点配置条件是什么？","placement"),
                         ("奈奎斯特采样定理的条件是什么？","sampling")]:
        assert study.matched_sections(query)[0]["topic"] == topic
    for query in ["两个系统有什么区别？","非线性系统的闭环极点和稳定性是什么关系？",
                  "PID 控制中微分项怎么选？","逆 Z 变换分析过程是什么？","单位圆内的极点能用劳斯表吗？"]:
        assert not study.matched_sections(query)
    monkeypatch.setattr(study,"book_source",lambda t:None)
    assert not study.matched_sections("零阶保持器在采样系统中起什么作用？")


def test_opt_in_one_turn_only_withdrawal_and_closed_round_import(client):
    lesson=client.post("/teacher/lessons",json={"title":"课堂复习"}).json()
    h={"X-Classroom-Owner":lesson["owner"]}
    question=study.topics()["peak"]["ask"]
    response=client.post("/student/chats",data={"first":"true","question":question})
    key=response.headers["x-course-chat"]
    answer=json.loads(response.text.splitlines()[-1])["answer"]
    native_student.CourseChatStore().append_turn(key,{"content":"不允许分享的另一题"},{"content":"单独的回答"})
    path="/student/feedback/"+lesson["code"]
    sample={"consent":True,"chat":key,"turn":1,"measurement":answer["measurement"]["id"],
            "browser_timing":{"scope":"submit-to-visible-v1","first_visible_ms":180,"complete_visible_ms":400}}
    item={"level":"理解了","rating":"回答有帮助","receipt":"receipt-one"*3,"example":[question,answer["content"]]}
    assert client.post(path,json=item).is_success
    def saved():
        return client.get("/teacher/lesson",headers=h).json()["entries"][0]
    assert saved()["shared"]==0
    assert client.post(path,json={**item,"evaluation":sample}).is_success
    assert saved()["shared"]==1 and key not in str(saved()) and "measurement" not in str(saved())
    assert client.post("/teacher/lesson/evaluations",headers=h).status_code==422
    assert client.post(path,json={**item,"evaluation":{**sample,"consent":False}}).is_success
    assert not saved()["shared"]
    for change in [{"measurement":"b"*32},{"turn":2},{"chat":"a"*43},{"browser_timing":{"scope":"other"}}]:
        assert client.post(path,json={**item,"evaluation":{**sample,**change}}).status_code==422
    assert client.post(path,json={**item,"evaluation":sample,"example":[question,"伪造回答"]}).status_code==422
    assert client.post(path,json={**item,"evaluation":sample}).is_success
    assert client.post(path,json={**item,"receipt":"another student receipt"}).is_success
    assert "shared" not in client.get(path).text
    assert client.post("/teacher/lesson/close",headers=h).is_success
    assert client.post("/teacher/lesson/evaluations",headers={"X-Classroom-Owner":"a"*43}).status_code==422
    group=client.post("/teacher/lesson/evaluations",headers=h).json()
    assert group["total"]==1 and group["mode"]=="guide"
    assert group==client.post("/teacher/lesson/evaluations",headers=h).json()
    view=client.get("/teacher/evaluations",params={"group":group["group"]}).json()
    assert view["metrics"]["mean_browser_complete_ms"]==400 and len(view["rows"])==1
    row=view["rows"][0]
    assert row["answer"]==answer["content"] and row["question"]==question and len(row["sources"])==3
    for private in (key,lesson["owner"],item["receipt"],"不允许分享","transcript","material_id"):
        assert private not in str(view)

def test_short_model_has_scope_limits_and_falls_back_only_before_text(monkeypatch):
    from langchain_core.runnables import RunnableLambda
    from langchain_core.messages import AIMessageChunk

    sections = [{"topic": "peak"}]
    query = "改变自然频率时，峰值时间怎样变化？"
    monkeypatch.delenv("COURSE_SHORT_ANSWERS",raising=False)
    assert not course_answer._brief_question(query, sections)
    monkeypatch.setenv("COURSE_SHORT_ANSWERS", "1")
    assert course_answer._brief_question(query, sections)
    assert not course_answer._brief_question(query, [])
    for q in ["请详细推导峰值时间公式", "老师在视频里怎么解释超调？", "计算阻尼比", "当输入为 32 时峰值时间是多少？"]:
        assert not course_answer._brief_question(q,sections)
    calls = []
    payload = {"context":"[S1] 教材片段","question":query,"calculation":"无","history":""}
    prompt = RunnableLambda(lambda data: data)
    def ordinary(role):
        calls.append(role)
        if role == "course_short":
            raise RuntimeError("unavailable")
        return RunnableLambda(lambda _: AIMessageChunk(content="常规讲解"))
    answer = {}
    assert list(course_answer._stream_model(ordinary,prompt,payload,True,answer)) == ["常规讲解"]
    assert calls == ["course_short","logic"] and answer["model_route"] == "regular"
    def partial(_):
        yield AIMessageChunk(content="已看见的内容")
        raise RuntimeError("interrupted")
    def broken(role):
        calls.append(role)
        return RunnableLambda(partial)
    calls.clear()
    answer = {}
    stream = course_answer._stream_model(broken,prompt,payload,True,answer)
    assert next(stream) == "已看见的内容"
    with pytest.raises(RuntimeError,match="interrupted"):
        next(stream)
    assert calls == ["course_short"] and answer["model_route"] == "qwen-flash"


def test_short_model_route_survives_evaluation_and_no_state_leak(client,monkeypatch):
    from langchain_core.runnables import RunnableLambda
    from langchain_core.messages import AIMessageChunk
    monkeypatch.setenv("COURSE_SHORT_ANSWERS","1")
    calls=[]
    def model(role):
        calls.append(role)
        return RunnableLambda(lambda _:AIMessageChunk(content="峰值时间与阻尼振荡频率成反比。[S1]"))
    monkeypatch.setattr(course_answer,"model_components",lambda:(None,model,RunnableLambda(lambda i:i)))
    monkeypatch.setattr(study.remote_library,"answer_sources",lambda query:([],[]))
    q="二阶系统的峰值时间与阻尼振荡频率是什么关系？"
    def ask(path, **extra):
        reply=client.post(path,data={"question":q,**extra})
        return reply.headers.get("x-course-chat"), json.loads(reply.text.splitlines()[-1])["answer"]
    key,answer=ask("/student/chats",first="true")
    assert calls==["course_short"] and "初始状态为零" in answer["content"]
    sample={**answer["measurement"],"question":q,"answer":answer["content"],"sources":[]}
    loaded=course_evaluation.read_samples(json.dumps({"schema":course_evaluation.SCHEMA,"samples":[sample]}).encode())[0]
    assert loaded["mode"]=="model" and loaded["model_route"]=="qwen-flash"
    _, followup=ask("/student/chats/"+key+"/answer")
    assert calls==["course_short","logic"] and followup["measurement"]["model_route"]=="regular"

def test_prepare_readers_only_constructs_client(monkeypatch):
    from backend.services import ai_pipeline
    calls=[]
    def build(role):
        calls.append(role)
        return object()  # No invoke/stream method. This cannot run a model request.
    monkeypatch.setattr(study.course_sources,"course_page_passages",lambda p:calls.append(p))
    monkeypatch.setattr(course_video,"course_recordings",lambda:calls.append("clips"))
    monkeypatch.setattr(ai_pipeline,"_get_llm",build)
    course_answer.prepare_question_resources()
    assert calls==[1,"clips","course_short"]


def test_formulas_require_correct_book_block_and_are_appended_exactly_once():
    early = (r"t_{\mathrm{p}}=\frac{\pi}{\omega_{\mathrm{d}}}"
             r"=\frac{\pi}{\omega_{\mathrm{n}}\sqrt{1-\zeta^{2}}}\tag {3 - 37}")
    peak = {"kind":"book", "id":"S2", "topic":"peak", "excerpt":early}
    both = {**peak,"also":"overshoot","excerpt":early + "\n" + study.course_sources._CHECKED_OVERSHOOT}
    assert not course_answer._verified_formulas([{**both,"kind":"video"}])
    assert not course_answer._verified_formulas([{**peak,"excerpt":early.replace("37","39")}])
    assert list(course_answer._verified_formulas([peak])) == ["peak"]
    equations=course_answer._verified_formulas([both])
    assert list(equations)==["peak","overshoot"]
    compose=course_answer._add_verified_formulas
    first=compose("峰值时间减半，超调比不变。",equations)
    assert first.count("[S2]")==2 and "t_p=" in first and "M_p=" in first
    assert compose(first,equations)==first
    assert compose("无法判断，请补充输入。",equations)=="无法判断，请补充输入。"


def test_step_comparison_requires_clear_question_and_all_relevant_equations():
    from backend.services.control_calculations import step_comparison
    eq = {"overshoot":"超调比 [S1]", "peak":"峰值时间 [S2]"}
    q = "如果阻尼比不变，自然频率变为原来的1.5倍，峰值时间和最大超调量怎么变化？"
    result = step_comparison(q, eq)
    assert "2/3" in result and "最大超调比不变" in result and "[S1]" in result and "[S2]" in result
    assert not step_comparison(q, {"peak":eq["peak"]})
    assert "峰值时间加倍" in step_comparison("阻尼比固定，自然频率减半，峰值时间怎么变？",eq)
    assert "峰值时间减半" in step_comparison("阻尼比不变，无阻尼自然频率增加一倍，峰值时间如何变化？",eq)
    assert "峰值时间变长" in step_comparison("保持自然频率不变，增大阻尼比对峰值时间有什么影响？",eq)
    assert "减小时，最大超调比增大" in step_comparison("自然频率固定时，阻尼比减小会增大超调量吗？",eq)
    assert "单调下降" in step_comparison("超调量与阻尼比成反比吗？",eq)
    assert "最大超调比不变" in step_comparison("阻尼比保持不变，超调量会改变吗？",eq)
    assert not step_comparison("二阶系统的阻尼比和最大超调量是什么？",eq)
    for other in ["阻尼比增大，峰值时间如何变化？", "阻尼比和自然频率同时改变，峰值时间怎么变化？",
                  "阻尼比为0.6时的超调量是多少？", "阻尼比固定，改变自然频率，峰值时间和调节时间呢？",
                  "含有零点时阻尼比与超调成反比吗？", "推导阻尼比与超调量的关系", "自然频率固定，阻尼比翻倍，超调多少？",
                  "阻尼比固定，自然频率变成0倍，峰值时间怎么变化？", "过阻尼二阶系统的阻尼比如何影响超调量？"]:
        assert not step_comparison(other,eq),other


def test_verified_trend_has_a_separate_calculation_record(client,monkeypatch):
    def no_generation():
        raise AssertionError("a verified comparison does not spend a language-model call")
    monkeypatch.setattr(course_answer, "model_components", no_generation)
    monkeypatch.setattr(study.course_sources,"course_page_passages",lambda page:[
        {"page":page,"title":"公式","excerpt":study.topics()["overshoot"]["anchor"]+"\n"+
         study.course_sources._CHECKED_OVERSHOOT}] if page==69 else [])
    monkeypatch.setattr(study,"topic_clip",lambda key:{"kind":"video","start_ms":100,"end_ms":900,
        "title":"示范","time_range":"00:00–00:01","excerpt":"超调比随阻尼比下降"} if key=="overshoot" else None)
    q="标准欠阻尼二阶系统，固定自然频率时，为什么提高阻尼比通常会减小超调？"
    res=client.post("/student/chats",data={"question":q,"first":"true"})
    events=[json.loads(row) for row in res.text.splitlines()]
    result=events[-1]["answer"]
    assert result.get("calculated") and result["measurement"]["mode"]=="calculated"
    assert "model_route" not in result["measurement"]
    assert all(x in result["content"] for x in ("初始状态为零","单调下降","[S1]","[V1]","不能写成"))
    assert "".join(r["text"] for r in events if r["type"]=="delta")==result["content"]
    assert "error" not in result and not result.get("guide")


def test_step_trends_agree_with_the_time_domain_response():
    import math
    from backend.services.control_calculations import step_comparison

    def first_peak(zeta, wn):
        wd = wn * math.sqrt(1 - zeta**2)
        t = math.pi / wd
        excess = -math.exp(-zeta*wn*t) * (math.cos(wd*t) + zeta*wn/wd * math.sin(wd*t))
        return t, excess

    eq = {"peak":"峰值 [S1]", "overshoot":"超调 [S1]"}
    direction = step_comparison("自然频率固定，阻尼比增大，峰值时间和最大超调量如何变化？",eq)
    assert "峰值时间变长" in direction and "最大超调比减小" in direction
    factors = {0.25:"变为原来的 $4$ 倍", 0.5:"加倍", 1.5:"变为原来的 $2/3$ 倍",
               2:"减半", 3:"变为原来的 $1/3$ 倍", 6:"变为原来的 $1/6$ 倍"}
    for factor, phrase in factors.items():
        result = step_comparison(f"固定阻尼比，自然频率变成{factor}倍时，峰值时间和最大超调量怎么变？",eq)
        assert "峰值时间" + phrase in result and "超调比不变" in result
    for wn in (0.2, 1, 3, 7, 100):
        for i in range(1,99):
            time, excess = first_peak(i/100,wn)
            later, smaller = first_peak((i+1)/100,wn)
            assert later > time and smaller < excess
            for factor in factors:
                scaled, same = first_peak(i/100,wn*factor)
                assert math.isclose(scaled/time,1/factor) and math.isclose(same,excess)
