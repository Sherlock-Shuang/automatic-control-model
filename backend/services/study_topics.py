"""Course-authored objectives. Resolve evidence against the installed course, never a guessed location."""
from functools import lru_cache
import json
from pathlib import Path
import re

from backend.services import course_guides, course_materials, course_sources, course_video, remote_library

CATALOG = Path(__file__).resolve().parents[2] / "deploy/native/student/study-topics.json"


@lru_cache(maxsize=1)
def topics():
    if not CATALOG.is_file():  # A standalone Streamlit checkout may not include the native UI.
        return {}
    data = json.loads(CATALOG.read_text("utf-8"))
    return {item["id"]: item for item in data["topics"]}


def _compact(text):
    return re.sub(r"\s+", "", text).casefold()


def _anchor(blocks, topic):
    needle = _compact(topic["anchor"])
    matches = [(i, len(block["excerpt"])) for i, block in enumerate(blocks)
               if needle in _compact(block["excerpt"])]
    if not matches:
        return None
    # Prefer prose over a section title or caption repeating the same term.
    return next((i for i, length in matches if length >= 28), matches[0][0])


def book_source(topic, also=None):
    blocks = course_sources.course_page_passages(topic["page"])
    index = _anchor(blocks, topic)
    if index is None:
        return None
    source = blocks[index]
    start, end = index, index+1
    if len(source["excerpt"]) > 3500:
        return None
    if also and also["page"] == topic["page"]:
        other = _anchor(blocks, also)
        if other is None:
            return None
        start, end = min(other, index), max(other, index)+1
        if sum(len(b["excerpt"])+1 for b in blocks[start:end]) > 3501:
            return None
    first, last = start, end-1
    # Include whole neighboring blocks only. Never truncate a formula or drop the anchor.
    for shift in [-1, 1, -2, 2, 3, 4]:
        pos = (first if shift < 0 else last)+shift
        if not 0 <= pos < len(blocks) or pos not in (start-1, end):
            continue
        left, right = min(start, pos), max(end, pos+1)
        if sum(len(b["excerpt"])+1 for b in blocks[left:right]) <= 3501:
            start, end = left, right
    context = "\n".join(b["excerpt"] for b in blocks[start:end])
    return {**source, "kind": "book", "id": "S1", "excerpt": context,
            "focus_start": sum(len(b["excerpt"])+1 for b in blocks[start:index]),
            "chapter": topic["section"] + " " + topic["title"]}


def _weight(text, terms):
    words = _compact(text)
    hits = [term for term in terms if term in words]
    if not hits:
        return 0
    return sum(min(words.count(t), 3) * len(t) for t in hits) + 5 * (terms[0] in hits)


# "相关" means a usable place to review, not an isolated occurrence of a
# weak word such as 工作点 or 不确定性. Some legacy ASR mistakes are useful
# for locating the passage. They are never substituted into the transcript.
_SPECIFIC = {
    "performance": ["稳定性快速性", "控制性能", "控制系统的基本要求"],
    "linear": ["线性化", "小偏差", "工作点处切线"],
    "first": ["时间常数", "阶跃响应达到", "0.632"],
    "realaxis": ["实轴根轨迹", "实轴上的根轨迹", "奇数规则"],
    "locus": ["根轨迹的", "根轨迹图", "绘制根轨迹"],
    "steady": ["稳态误差", "终值定理"],
    "routh": ["劳斯表第一列", "劳斯判据", "劳斯阵列", "劳斯表首列"],
    "sampling": ["采样定理", "奈奎斯特采样", "混叠"],
    "nonlinear": ["饱和特性", "死区"],
    "robust": ["鲁棒稳定", "鲁棒性", "稳定鲁棒"],
    "state": ["状态变量", "状态向量", "状态方程"],
    "frequency": ["幅频特性", "相频特性", "频率响应的定义", "正弦稳态"],
    "circle": ["单位圆内", "单位圆内部", "极点的模"],
}
_ASR_ANCHORS = {
    "transfer": ("传电寒数", "零出式"),
    "loop": ("反亏连接", "前向通路"),
    "peak": ("风执时间", "omigad"),
    "first": ("时间长数", "0.632"),
    "damping": ("zeta", "共恶富根"),
    "circle": ("单位原类", "模小于1"),
    "sampling": ("彩样频率", "两倍"),
    "hold": ("迎接保持器", "保持长量"),
    "ztransform": ("引入自变换", "副变量z"),
}


def _resource_weight(source, key, terms):
    excerpt = _compact(source["excerpt"])
    if key in ("steady", "routh", "stability") and re.search("离散|理散|理善|离战|理赞|采样系统|单位圆|单位原类", excerpt):
        return 0
    if key == "steady" and source["kind"] == "video" and "终值定理" not in excerpt:
        return 0
    if key == "frequency" and re.search("迎接保持器|零阶保持|数字控制", excerpt):
        return 0
    score = _weight(excerpt, terms)
    if source["kind"] == "video":
        if key in _ASR_ANCHORS and all(t in excerpt for t in _ASR_ANCHORS[key]):
            score += 14
        if score and "__asr_" in (source.get("transcript") or ""):
            score += 8
    return score


# A specific course concept can disambiguate the question even when the OCR uses
# different symbols. A common noun such as "系统" or a generic "增益" is not enough.
_FOCUS = {
    "feedback": r"开环(?:控制|系统|结构)?(?:与|和|跟|、|相对|区别于)闭环|闭环(?:控制|系统|结构)?(?:与|和|跟|、|相对|区别于)开环",
    "performance": r"控制系统.{0,9}(?:基本要求|基本性能指标)|稳定性.{0,3}快速性.{0,3}准确性",
    "linear": r"(?:小偏差|小扰动|工作点).{0,12}线性化|线性化.{0,12}(?:工作点|小偏差|小扰动)",
    "stateTransfer": r"状态(?:方程|空间|变量).{0,16}传递函数|传递函数.{0,12}状态(?:方程|空间)",
    "transfer": r"传递函数.{0,22}(?:零初始|初始条件|定义|拉氏变换|拉普拉斯变换)|(?:初始条件|零初始|定义).{0,16}传递函数|(?:什么是|何为|怎么理解)传递函数",
    "loop": r"负反馈.{0,12}(?:闭环传递函数|等效变换)|闭环传递函数.{0,12}负反馈",
    "overshoot": r"超调(?!节)|超越量",
    "peak": r"峰值时间|峰值时刻|第一次峰值|首次峰值",
    "damping": r"阻尼比|欠阻尼|阻尼振荡频率",
    "first": r"一阶.{0,9}时间常数|时间常数.{0,9}一阶",
    "steady": r"稳态误差|静态误差|终值定理",
    "routh": r"劳[斯思]|routh",
    "stability": r"闭环极点.{0,14}(?:稳定|实部)|渐近稳定.{0,12}极点|特征根.{0,8}左半平面",
    "realaxis": r"实轴.{0,10}根轨迹|根轨迹.{0,10}实轴",
    "locus": r"根轨迹.{0,8}(?:含义|画的|定义|是什么|随|起点|终点)|(?:什么是|理解|增益变化).{0,6}根轨迹",
    "frequency": r"频率特性.{0,8}(?:含义|定义|什么|正弦)|(?:什么是|理解|定义|正弦输入).{0,12}频率特性",
    "bode": r"(?:波[德特]|bode)图.{0,10}(?:两条|曲线|含义|横轴|纵轴|是什么|表示)|(?:什么是|怎么看|如何读).{0,5}(?:波[德特]|bode)图",
    "nyquist": r"(?:奈奎斯特|奈氏|nyquist)(?:稳定性?)?判据",
    "margin": r"相[角位]裕度|相角余量|相位余量",
    "pi": r"(?<![a-z])pi(?:控制|调节|校正)|比例积分(?:控制|调节|校正)",
    "lead": r"(?:串联)?超前校正|相角超前网络",
    "lag": r"(?:串联)?滞后校正|相角滞后网络",
    "sampling": r"采样定理|采样频率.{0,12}(?:混叠|最高频率)",
    "hold": r"零阶保持器",
    "ztransform": r"(?<![a-z逆])z变换.{0,10}(?:作用|分析|意义|离散|差分)|(?:差分方程|有什么用|为什么|为何).{0,10}z变换",
    "circle": r"单位圆.{0,12}稳定|离散.{0,10}(?:稳定|单位圆)|稳定.{0,10}单位圆",
    "nonlinear": r"饱和.{0,10}死区|死区.{0,10}饱和|死区特性",
    "describing": r"描述函数(?:法|的定义|是什么|为什么|.{0,8}基波)|什么是描述函数",
    "phase": r"相平面.{0,12}(?:轨迹|意义|含义|表示)|相轨迹.{0,8}(?:表示|特点|相交|含义)",
    "state": r"(?:什么是|怎么选|何谓|理解).{0,8}状态(?:变量|向量)|状态(?:变量|向量).{0,8}(?:定义|是什么|怎么选)",
    "controllable": r"(?:可控|能控)性(?:矩阵|判据|.{0,6}判断)|判断.{0,10}(?:能控性|可控性)",
    "observable": r"(?:可观测|可观|能观)性(?:矩阵|判据|.{0,6}判断)|判断.{0,10}(?:能观性|可观测性)",
    "placement": r"状态反馈.{0,14}(?:配置|移动).{0,6}极点|极点配置.{0,12}(?:条件|可控|能控)",
    "robust": r"鲁棒稳定|稳定鲁棒|鲁棒性能|性能鲁棒",
    "interval": r"kharitonov|哈里托诺夫|区间多项式",
}


def matched_sections(question):
    """Return verified real blocks for focused questions, never a generated or canned answer."""
    query = _compact(question)
    if len(query) > 240 or re.search("非标准|高阶|时滞|(?:增加|添加|含有?|有)零点|零点影响|超调为零的反例|正反馈|广义根轨迹", query):
        return []
    keys = [k for k,pattern in _FOCUS.items() if re.search(pattern,query)]
    if "非线性" in query:
        keys = [k for k in keys if k in ("linear", "nonlinear", "describing", "phase")]
    if re.search("离散|采样系统|单位圆|z平面|z域|[a-z]\\(z\\)",query):
        keys = [k for k in keys if k in ("sampling", "hold", "ztransform", "circle")]
    if "stateTransfer" in keys or "loop" in keys:
        keys = [k for k in keys if k != "transfer"]
    if "pi" in keys and "steady" in keys:
        keys.remove("steady")
        keys.append("steady")
    if "realaxis" in keys:
        keys = [k for k in keys if k != "locus"]
    if "nyquist" in keys and re.search("采样|抽样|混叠",query):
        keys.remove("nyquist")
    if any(k in keys for k in ("peak", "overshoot", "damping")) and re.search("一阶|三阶|四阶",query):
        return []
    if "routh" in keys and re.search("整行|全零|辅助多项式|零行|首项为零|第一列.{0,8}(?:等于|为|出现)0",query):
        return []
    if "steady" in keys and re.search("误差系数|系统型别|误差常数|型系统",query):
        return []
    if "interval" in keys or "realaxis" in keys:
        keys = [key for key in keys if key not in ("stability","routh")]
    candidates = []
    for key in keys[:2]:
        topic = topics().get(key)
        block = topic and book_source(topic)
        if not block:
            continue
        # Peak time and overshoot share a page. Keep both equations without
        # duplicating the page or treating two overlapping passages as two hits.
        if candidates and candidates[0]["page"] == block["page"]:
            first = candidates[0]["topic"]
            merged = book_source(topics()[first], topic)
            if merged:
                candidates[0] = {**merged, "topic": first, "also": key}
                continue
        candidates.append({**block, "topic": key})
    return candidates


def topic_clip(key):
    if remote_library.enabled():
        return None
    topic = topics()[key]
    terms = [_compact(t) for t in _SPECIFIC.get(key, [topic["title"], *topic["terms"]])]
    videos = (r.source(cue) for r in course_video.course_recordings()
              if r.cues for cue in course_video._passages(r.cues))
    score, best = max(((_resource_weight(s, key, terms), s) for s in videos), key=lambda row:row[0], default=(0,None))
    return best if score else None


def section_sources(sections, books, videos):
    """Keep other evidence when it speaks to the selected concept, not just '系统'."""
    pages = {s["page"] for s in sections}
    keys = [k for s in sections for k in (s["topic"], s.get("also")) if k]
    supplemental = []
    for row in books:
        if row.get("page") in pages:
            continue
        text = _compact(row["excerpt"])
        if keys[0] in ("peak", "overshoot"):
            if not (re.search(_FOCUS[keys[0]], text) and re.search("阻尼|振荡频率|稳态值|第一峰|zeta", text)):
                continue
        if keys[0] == "routh" and not re.search("第一列|首列|右半平面|变号|符号改变", text):
            continue
        if any(re.search(_FOCUS[k], text) or _compact(topics()[k]["anchor"]) in text
               or (k == "routh" and "右半平面" in text)
               or (k == "stability" and "左半平面" in text)
               or (k == "realaxis" and "实轴" in text and "奇数" in text)
               for k in keys):
            supplemental.append(row)
    clips = []
    for key in keys:
        clip = topic_clip(key)
        if clip:
            clips.append({**clip, "topic": key})
    return [*sections, *supplemental], [*clips, *videos]


def _extra(topic):
    key = topic["id"]
    terms = [_compact(term) for term in _SPECIFIC.get(key, [topic["title"], *topic["terms"]])]
    if remote_library.enabled():
        videos, other = remote_library.answer_sources(topic["title"])
        materials = [s for s in other if s["kind"] == "material"]
    else:
        clip = topic_clip(key)
        if clip:
            yield {**clip, "id":"V1"}
        videos = ()
        materials = (s for _, s in course_materials.material_chunks())
    for code, candidates in (("V1", videos), ("P1", materials)):
        ranked = ((_resource_weight(s, key, terms), s) for s in candidates)
        score, best = max(ranked, key=lambda row: row[0], default=(0, None))
        if score:
            yield {**best, "id": code}


def resources(topic, approvals=None):
    page = book_source(topic)
    matches = [page] if page else []
    data = {"sources": matches, "partial": False}
    if page:
        entries = course_guides.available() if approvals is None else approvals
        published = entries.get(topic["id"])
        if published and published["evidence"] == course_guides.evidence_id(topic, page):
            data["teacher_guide"] = published["answer"]
    try:
        matches.extend(_extra(topic))
    except remote_library.LibraryUnavailable:
        data["partial"] = True
    return data


def _question(text):
    # Keep all mathematical signs and numbers. "Similar" questions can have different answers.
    return course_guides.question_key(text)


@lru_cache(maxsize=1)
def _guide_questions():
    return {_question(topic["ask"]): topic for topic in topics().values()}


def guide_answer(question):
    key = _question(question)
    topic = _guide_questions().get(key)
    approvals = course_guides.available()
    from_alias = topic is None
    if from_alias:
        topic = next((topics().get(t) for t, entry in approvals.items()
                      if any(_question(q) == key for q in entry["aliases"])), None)
    if not topic:
        return None
    material = resources(topic, approvals)
    approved = material.get("teacher_guide")
    if from_alias and not approved:
        return None
    sources = material["sources"]
    if not sources or sources[0]["id"] != "S1":
        return None
    # Never attribute the authored explanation to a lecture merely mentioning the term.
    related = [("课堂片段" if s["kind"] == "video" else "配套课件") + " [" + s["id"] + "]"
               for s in sources[1:]]
    content = (approved or topic["guide"]) + " [S1]"
    if related:
        content += "\n\n" + "　".join(related)
    return {"content": content, "role": "assistant", "sources": sources, "guide": True, "teacher_guide": bool(approved),
            "topic_ids": [topic["id"]]}


def related_topics(question, sources):
    """Explain an association using the question and the retrieved page, never infer mastery here."""
    text = _compact(question)
    pages = {s.get("page") for s in sources[:3]}
    ranked = []
    for topic in topics().values():
        terms = [_compact(term) for term in [topic["title"], *topic["terms"]]]
        score = _weight(text, terms)
        if score:
            ranked.append((score + 8 * (topic["page"] in pages), topic["id"]))
    return [key for _, key in sorted(ranked, reverse=True)[:2]]


def feedback_summary(entries):
    """Only count explicitly shared locations matching the current catalog. Never count page visits."""
    lookup = {f"知识点 {t['section']} {t['title']} · 教材 PDF 第 {t['page']} 页": t for t in topics().values()}
    summary = {}
    for entry in entries:
        topic = lookup.get(entry.get("location"))
        if topic is None:
            continue
        row = summary.setdefault(topic["id"], {**{k: topic[k] for k in ("id", "title", "section", "page")},
                                               "total": 0, "examples": 0, "repeat": 0})
        row["total"] += 1
        row["examples"] += int(entry.get("level") == "想再看一个例题")
        row["repeat"] += int(entry.get("level") == "需要重新讲解")
    return sorted(summary.values(), key=lambda r: (r["repeat"]+r["examples"], r["repeat"], r["total"]), reverse=True)
