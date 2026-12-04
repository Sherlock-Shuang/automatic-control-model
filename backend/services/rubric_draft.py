"""Prepare an editable, uncommitted marking scheme from a teacher's materials."""
from collections import Counter
from decimal import Decimal
import re
from unicodedata import normalize

from pydantic import BaseModel, Field, StrictBool

from backend.models.schemas import RubricDraftResponse, RubricItem
from backend.services.ai_pipeline import suggest_rubric_async
from backend.services.grading import parse_model_json


_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
# Exclude units and mathematical expressions such as 5 分钟 and 3 分之 2.
_MARK = re.compile(rf"(?<![0-9.])({_NUMBER})\s*分(?!钟|贝|米|秒|之|量|频|辨|压|析)")
_PAPER = r"(?:本次作业|本作业|本次测试|本试卷|本卷|全卷|本套题|试卷|作业)"
# In contrast to a question subtotal ("第 2 题满分 ..."), a whole-paper total
# can be used even when the model is unavailable.
_TOTAL = re.compile(
    rf"(?:{_PAPER}\s*"
    rf"(?:(?:共计|共)(?=\s*{_NUMBER}\s*分(?!钟|之))|总分|满分)"
    rf"|(?:^|[。;,(\[])\s*[*#]*(?:总分|满分))\s*[*：:为是\s]*({_NUMBER})(?![0-9.])", re.M,
)
_UNIFORM = re.compile(rf"(?:\A|{_PAPER})\s*共\s*([1-9][0-9]?)\s*(?:道|个)?(?:小题|题|小问)\s*[,;。]?\s*"
                      rf"每(?:道)?(?:小题|题|小问)\s*({_NUMBER})\s*分(?!钟|之)")
_QUESTION_MARK = re.compile(rf"第\s*([0-9一二三四五六七八九十百]+)\s*题\s*[:(]?\s*(?:满分\s*)?({_NUMBER})\s*分")
_MAX_POINTS = 10_000
_QUESTION_LABEL = re.compile(r"第\s*([0-9一二三四五六七八九十百]+)\s*题")
_ITEM_CONTEXT = re.compile(r"第.{0,8}[题问]|本[题问]|(?:^|\s)[0-9一二三四五六七八九十]+[.、)]")


class _DraftItem(BaseModel):
    description: str = Field(min_length=1, max_length=1500)
    points: float = Field(gt=0, le=_MAX_POINTS, allow_inf_nan=False, strict=True)
    source_quote: str = Field(max_length=2000)


class _Plan(BaseModel):
    conflict: StrictBool
    items: list[_DraftItem] = Field(max_length=100)


def _one_item(total, reason, *, subtotal=None):
    if total:
        scale = f"按原文总分 {total:g} 分"
    elif subtotal:
        scale = f"已标注题目合计 {subtotal:g} 分，请确认是否覆盖整份作业"
    else:
        scale = "暂按建议满分 100 分"
    item = RubricItem(step_id=1, description="对照原题与标准答案，按各问的作答过程和结果综合给分。",
                      points=float(total or subtotal or 100))
    return RubricDraftResponse(rubric=[item], note=f"{reason}。{scale}。已列为一项，可调整。", confirm_total=total is None)


async def prepare_rubric(question_text, standard_answer):
    documents = [normalize("NFKC", text) for text in (question_text, standard_answer)]
    totals = set()
    expected_marks = Counter()
    uniform_marks = Counter()
    for document in documents:
        matches = [
            match for match in _TOTAL.finditer(document)
            if not _ITEM_CONTEXT.search(document[document.rfind("\n", 0, match.start()) + 1:match.start()])
        ]
        totals.update(Decimal(match[1]) for match in matches)
        total_positions = {match.start(1) for match in matches}
        for match in _UNIFORM.finditer(document):
            count, each = int(match[1]), Decimal(match[2])
            totals.add(count * each)
            uniform_marks[each] = max(uniform_marks[each], count)
            total_positions.add(match.start(2))
        counts = Counter(Decimal(m[1]) for m in _MARK.finditer(document) if m.start(1) not in total_positions)
        # A mark printed in both the question and the answer is counted once.
        # Two separate 5-point questions in either document must both survive.
        expected_marks |= counts
    expected_marks |= uniform_marks
    materials = "\n".join(documents)
    if len(totals) > 1 or any(not 0 < value <= _MAX_POINTS for value in totals):
        return _one_item(None, "材料中的满分标注不一致或超出草稿范围，请核对原件")
    explicit_total = next(iter(totals), None)
    question_marks = {}
    for match in _QUESTION_MARK.finditer(materials):
        number, mark = match[1], Decimal(match[2])
        if question_marks.setdefault(number, mark) != mark:
            return _one_item(explicit_total, f"第{number}题出现不同配分，请核对原件")
    subtotal = None
    if (explicit_total is None and question_marks and all(mark > 0 for mark in question_marks.values())
            and set(_QUESTION_LABEL.findall(materials)) == set(question_marks)
            and expected_marks == Counter(question_marks.values())):
        subtotal = sum(question_marks.values())
        if subtotal > _MAX_POINTS:
            subtotal = None
    try:
        response = await suggest_rubric_async(question_text, standard_answer)
    except Exception:
        return _one_item(explicit_total, "未能生成分项评分建议，请核对原件配分", subtotal=subtotal)
    try:
        plan = _Plan.model_validate(parse_model_json(response))
        if plan.conflict:
            return _one_item(explicit_total, "材料配分不完整或存在冲突，请核对原件")
        if not plan.items:
            raise ValueError("Empty grading plan")
        items = []
        source_labels = {}
        quoted_marks = Counter()
        evidence = Counter()
        for step_id, row in enumerate(plan.items, 1):
            quote = normalize("NFKC", row.source_quote).strip()
            if quote:
                points = Decimal(str(row.points))
                permitted_repeats = uniform_marks[points] if "每" in quote and uniform_marks[points] else 1
                if (quote not in materials or evidence[quote] >= permitted_repeats
                        or points not in {Decimal(m[1]) for m in _MARK.finditer(quote)}):
                    raise ValueError("Unsupported or repeated source allocation")
                quoted_marks[points] += 1
                evidence[quote] += 1
                labels = [label for document, label in zip(documents, ("原题", "标准答案")) if quote in document]
                source_labels[step_id] = "、".join(labels) + "「" + quote + "」"
            items.append(RubricItem(step_id=step_id, description=row.description, points=row.points))
        if expected_marks - quoted_marks:
            raise ValueError("The draft omitted a mark visible in the materials")
        total = sum(Decimal(str(item.points)) for item in items)
        suggested = sum(quoted_marks.values()) < len(items)
        if (total > _MAX_POINTS or (explicit_total is not None and explicit_total != total)
                or (suggested and explicit_total is None and (total != 100 or evidence))):
            raise ValueError("Unreconciled grading scale")
    except ValueError:
        return _one_item(explicit_total, "未能核实自动拆分的分值，请核对原件配分", subtotal=subtotal)

    if not suggested:
        note = "评分草稿采用材料中标注的分值，请核对后确认。"
    elif explicit_total:
        note = f"原文总分为 {explicit_total:g} 分，分项含自动分配的建议分值，可调整。"
    else:
        note = "本草稿建议满分 100 分，各项配分可调整。"
    if explicit_total is None and not suggested:
        note += f"各项合计 {total:g} 分，请确认是否覆盖整份作业。"
    return RubricDraftResponse(rubric=items, note=note, confirm_total=explicit_total is None, evidence=source_labels)
