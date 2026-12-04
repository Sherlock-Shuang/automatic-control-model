"""Safety regressions for grading, with synthetic work and no model requests."""

import asyncio
import base64
from copy import deepcopy
import io
import json

from PIL import Image
from pydantic import ValidationError
import pytest

from backend.models.schemas import TaskCreateRequest
from backend.services import grading


@pytest.fixture
def task():
    return TaskCreateRequest(
        task_id="test-stability",
        title="离散系统稳定性",
        question_text="已知特征方程 z²-0.5z+0.06=0，判断系统是否稳定。",
        standard_answer="根为 0.2、0.3，均在单位圆内，因此稳定。",
        rubric=[
            {"step_id": 1, "description": "正确求根", "points": 4},
            {"step_id": 2, "description": "根据单位圆给出稳定性结论", "points": 6},
        ],
    )


@pytest.fixture
def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (24, 24), "white").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def extraction():
    return {
        "steps": [
            {"step_id": 1, "content": "z1=0.2, z2=0.3"},
            {"step_id": 2, "content": "两根均在单位圆内，系统稳定"},
        ],
        "needs_review": False,
        "review_reasons": [],
        "teacher_annotations_present": False,
    }


@pytest.fixture
def scores():
    return [
        {
            "step_id": 1,
            "is_correct": True,
            "points_awarded": 4,
            "student_step_ids": [1],
            "student_step_description": "求根正确",
            "error_type": None,
            "feedback": "两个根计算正确。",
            "needs_review": False,
            "review_reason": "",
        },
        {
            "step_id": 2,
            "is_correct": True,
            "points_awarded": 6,
            "student_step_ids": [2],
            "student_step_description": "稳定性判断正确",
            "error_type": None,
            "feedback": "稳定性判断有依据。",
            "needs_review": False,
            "review_reason": "",
        },
    ]


@pytest.fixture
def pipeline(monkeypatch, extraction, scores):
    """Stub every external node and retain call arguments for assertions."""
    calls = {"extract": [], "match": [], "rag": [], "rag_context": [], "rag_callbacks": []}

    async def extract(*args, **kwargs):
        calls["extract"].append((args, kwargs))
        return json.dumps(extraction, ensure_ascii=False)

    async def match(*args, **kwargs):
        calls["match"].append((args, kwargs))
        return json.dumps(scores, ensure_ascii=False)

    async def rag(results, *args, **kwargs):
        calls["rag"].append(deepcopy(results))
        calls["rag_context"].append(deepcopy(kwargs))
        calls["rag_callbacks"].append(args[0])
        return {"enhanced_results": results, "overall": "请由教师核对建议评分。"}

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    monkeypatch.setattr(grading, "node_b_logic_matcher_async", match)
    monkeypatch.setattr(grading, "node_c_rag_feedback_async", rag)
    return calls


def grade(task, file_bytes, filename="synthetic.png"):
    return asyncio.run(grading.grade_submission(task, file_bytes, filename, "test-student"))


def assert_needs_review(report):
    assert report.status == "needs_review"
    assert report.total_score is None
    assert report.review_reasons or report.warnings


@pytest.mark.parametrize("same_copy", [True, False])
def test_legible_mathematical_disagreement_rechecked_without_overriding_uncertain_text(
        monkeypatch, task, png_bytes, extraction, scores, pipeline, same_copy):
    extraction["steps"][1]["content"] = "两根均在单位圆内，所以系统不稳定。"
    first = dict(extraction, needs_review=True, review_reasons=["结论与根的位置矛盾"])
    second = deepcopy(extraction)
    if not same_copy:
        second["steps"][1]["content"] = "两根均在单位圆内，所以系统稳定。"
    async def extract(_image, mime_type, *, verify_legibility=False):
        return json.dumps(second if verify_legibility else first, ensure_ascii=False)
    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    scores[1].update(is_correct=False, points_awarded=0, feedback="稳定性结论有误")
    report = grade(task, png_bytes)
    if same_copy:
        assert report.status == "graded" and report.total_score == 4
    else:
        assert_needs_review(report)
        assert not pipeline["match"]


def test_valid_grading_preserves_evidence_and_passes_question(task, png_bytes, pipeline):
    report = grade(task, png_bytes)
    assert report.status == "graded"
    assert report.total_score == 10
    assert report.max_score == 10
    assert report.student_id == "test-student"
    assert len(report.extracted_steps) == 2
    assert len(report.rubric) == 2
    assert [row.student_step_ids for row in report.details] == [[1], [2]]
    assert pipeline["match"][0][1]["question_text"] == task.question_text


@pytest.mark.parametrize("raw", [
    '{"review_reasons": ["公式看不清"], "review_reasons": []}',
    '{"steps": [{"step_id": 1, "content": "s+1", "content": "s+2"}]}',
    '[{"result": {"needs_review": true, "needs_review": false}}]',
    '{"teacher_annotations_present": true, "teacher_annotations_present": false}',
])
def test_model_json_rejects_duplicate_keys_at_every_depth(raw):
    with pytest.raises(ValueError, match="重复字段"):
        grading.parse_model_json(raw)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_model_json_rejects_nonstandard_numbers_even_in_unused_fields(constant):
    with pytest.raises(ValueError, match="非标准数值"):
        grading.parse_model_json('{"metadata": [{"confidence": ' + constant + '}]}')


def test_fenced_json_keeps_escaped_formulas_and_normal_grading(
    task, png_bytes, pipeline, monkeypatch, extraction,
):
    formula = r"\frac{1}{s+1}"
    extraction["steps"][0]["content"] = formula
    raw = "```json\n" + json.dumps(extraction, ensure_ascii=False) + "\n```"

    async def extract(*args, **kwargs):
        return raw

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    report = grade(task, png_bytes)
    assert report.status == "graded"
    assert report.total_score == 10
    assert report.extracted_steps[0].content == formula


@pytest.mark.parametrize("duplicate", [
    # The first case reproduces the live model's repeated review_reasons field.
    '"review_reasons": ["检测到教师批注"], "review_reasons": []',
    '"needs_review": true, "needs_review": false',
    '"teacher_annotations_present": true, "teacher_annotations_present": false',
])
def test_duplicate_quality_field_cannot_erase_uncertainty_and_reach_grading(
    task, png_bytes, pipeline, monkeypatch, extraction, duplicate,
):
    field = duplicate.split('"')[1]
    extraction.pop(field)
    raw = json.dumps(extraction, ensure_ascii=False)[:-1] + ", " + duplicate + "}"

    async def extract(*args, **kwargs):
        return raw

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert any("重复字段" in reason for reason in report.review_reasons)
    assert pipeline["match"] == []
    assert pipeline["rag"] == []


@pytest.mark.parametrize("quality_field,value,reason_fragment", [
    ("teacher_annotations_present", True, "检测到教师批注"),
    ("review_reasons", ["无法区分系数 1 和 7"], "给出了复核理由"),
])
def test_conflicting_quality_flags_keep_readable_steps_for_teacher_review(
    task, png_bytes, pipeline, extraction, quality_field, value, reason_fragment,
):
    extraction[quality_field] = value
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert [step.content for step in report.extracted_steps] == [item["content"] for item in extraction["steps"]]
    assert any("状态矛盾" in reason and reason_fragment in reason for reason in report.review_reasons)
    assert pipeline["match"] == []


def test_consistent_teacher_annotation_flag_still_requires_review(
    task, png_bytes, pipeline, extraction,
):
    extraction.update(needs_review=True, teacher_annotations_present=True,
                      review_reasons=["含教师批注"])
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert len(report.extracted_steps) == 2
    assert any("含教师批注" in reason for reason in report.review_reasons)
    assert not any("状态矛盾" in reason for reason in report.review_reasons)
    assert pipeline["match"] == []


def test_duplicate_grading_field_cannot_override_a_review_decision(
    task, png_bytes, pipeline, monkeypatch, scores,
):
    raw = json.dumps(scores).replace('"needs_review": false',
                                    '"needs_review": true, "needs_review": false', 1)

    async def match(*args, **kwargs):
        return raw

    monkeypatch.setattr(grading, "node_b_logic_matcher_async", match)
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert any("重复字段" in reason for reason in report.review_reasons)
    assert report.details == []
    assert pipeline["rag"] == []


def test_png_is_converted_to_actual_jpeg_before_vision(task, png_bytes, pipeline):
    grade(task, png_bytes)
    args, kwargs = pipeline["extract"][0]
    image_base64 = args[0] if args else kwargs["image_base64"]
    with Image.open(io.BytesIO(base64.b64decode(image_base64))) as received:
        assert received.format == "JPEG"
    assert kwargs.get("mime_type", "image/jpeg") == "image/jpeg"


@pytest.mark.parametrize(
    "raw",
    [
        "not JSON",
        "[]",
        '{"steps": []}',
        '[{"step_id": 1}]',
        '[{"step_id": 1, "content": "  "}]',
        '{"steps": [{"step_id": 1, "content": "看不清"}], "needs_review": true, "review_reasons": ["关键系数不清楚"]}',
        '{"steps": [{"step_id": 1, "content": "教师评分10分"}], "teacher_annotations_present": true}',
    ],
)
def test_unreliable_extraction_never_reaches_grading(task, png_bytes, pipeline, monkeypatch, raw):
    async def extract(*args, **kwargs):
        return raw

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    assert_needs_review(grade(task, png_bytes))
    assert pipeline["match"] == []


def test_legacy_step_array_is_retained_for_review_without_grading(task, png_bytes, pipeline, monkeypatch, extraction):
    async def extract(*args, **kwargs):
        return json.dumps(extraction["steps"])

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert [step.content for step in report.extracted_steps] == [step["content"] for step in extraction["steps"]]
    assert pipeline["match"] == []


@pytest.mark.parametrize("missing_field", ["needs_review", "teacher_annotations_present", "review_reasons"])
def test_missing_quality_state_requires_review(task, png_bytes, pipeline, extraction, missing_field):
    extraction.pop(missing_field)
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert len(report.extracted_steps) == 2
    assert pipeline["match"] == []


def test_unreadable_content_blocks_grading_even_with_false_quality_flags(task, png_bytes, pipeline, extraction):
    extraction["steps"][0]["content"] = "特征方程系数为[无法辨认]"
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert "[无法辨认]" in report.extracted_steps[0].content
    assert pipeline["match"] == []


@pytest.mark.parametrize("command", ["frac", "beta", "theta", "right", "nu"])
def test_single_backslash_latex_json_cannot_silently_corrupt_formulas(
    task, png_bytes, pipeline, monkeypatch, extraction, command,
):
    extraction["steps"][0]["content"] = "LATEX_FRAGMENT"
    # Each first letter is also a valid JSON escape. JSON parsing succeeds but
    # changes the mathematical command into a control character.
    raw = json.dumps(extraction).replace("LATEX_FRAGMENT", "\\" + command + "{1}")
    json.loads(raw)  # This regression must exercise valid JSON, not a syntax error.

    async def extract(*args, **kwargs):
        return raw

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    assert_needs_review(grade(task, png_bytes))
    assert pipeline["match"] == []


def test_correctly_escaped_latex_is_preserved_and_can_be_graded(task, png_bytes, pipeline, extraction):
    formula = r"\frac{1}{s+\beta}+\theta+\right)+\nu"
    extraction["steps"][0]["content"] = formula
    report = grade(task, png_bytes)
    assert report.status == "graded"
    assert report.total_score == 10
    assert report.extracted_steps[0].content == formula
    student_json = pipeline["match"][0][0][0]
    assert json.loads(student_json)[0]["content"] == formula


def test_vision_failure_never_turns_into_a_zero_grade(task, png_bytes, pipeline, monkeypatch):
    async def extract(*args, **kwargs):
        raise TimeoutError("synthetic vision timeout")

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    assert_needs_review(grade(task, png_bytes))
    assert pipeline["match"] == []


@pytest.mark.parametrize("stage", ["extract", "match"])
def test_provider_billing_failure_explains_account_issue_without_awarding_zero(
    task, png_bytes, pipeline, monkeypatch, stage,
):
    async def fail(*args, **kwargs):
        error = RuntimeError("sk-synthetic-private https://private.invalid/?token=secret")
        error.status_code = 400
        error.body = {"error": {"code": "Arrearage", "message": str(error)}}
        raise error

    node = "node_a_extract_steps_async" if stage == "extract" else "node_b_logic_matcher_async"
    monkeypatch.setattr(grading, node, fail)
    report = grade(task, png_bytes)
    assert_needs_review(report)
    assert report.ai_total_score is None
    assert report.details == []
    assert any("模型服务账户欠费或额度状态异常，请检查账户后重试" in reason
               for reason in report.review_reasons)
    serialized = report.model_dump_json()
    assert "sk-synthetic-private" not in serialized
    assert "private.invalid" not in serialized
    assert "token=secret" not in serialized
    assert pipeline["rag"] == []
    if stage == "extract":
        assert pipeline["match"] == []
    else:
        assert len(report.extracted_steps) == 2


@pytest.mark.parametrize("stage", ["extract", "match"])
def test_unknown_provider_error_retains_existing_generic_message(
    task, png_bytes, pipeline, monkeypatch, stage,
):
    async def fail(*args, **kwargs):
        raise RuntimeError("unknown provider failure: sk-synthetic-private")

    node = "node_a_extract_steps_async" if stage == "extract" else "node_b_logic_matcher_async"
    monkeypatch.setattr(grading, node, fail)
    report = grade(task, png_bytes)
    assert_needs_review(report)
    expected = ("第 1 页识别服务失败，请检查模型配置或稍后重试。" if stage == "extract" else
                "评分服务暂时不可用，请检查模型配置或稍后重试。")
    assert report.review_reasons == [expected]


def test_one_failed_pdf_page_blocks_grading_of_partial_work(task, png_bytes, pipeline, monkeypatch, extraction):
    monkeypatch.setattr(grading, "pdf_to_images", lambda *args, **kwargs: [png_bytes, png_bytes])
    page_calls = 0

    async def extract(*args, **kwargs):
        nonlocal page_calls
        page_calls += 1
        if page_calls == 2:
            raise TimeoutError("synthetic page timeout")
        return json.dumps(extraction)

    monkeypatch.setattr(grading, "node_a_extract_steps_async", extract)
    report = grade(task, b"%PDF-synthetic", "synthetic.pdf")
    assert_needs_review(report)
    assert pipeline["match"] == []
    assert report.extracted_steps  # Keep the readable page for teacher review.


def test_corrupt_pdf_is_readable_failure_and_never_graded(task, pipeline):
    try:
        report = grade(task, b"%PDF-corrupt", "broken.pdf")
    except ValueError as error:
        assert str(error).strip()
        assert "PDF" in str(error)
    else:
        assert_needs_review(report)
    assert pipeline["extract"] == []
    assert pipeline["match"] == []


@pytest.mark.parametrize("bad_points", [-1, 4.01, float("nan"), float("inf"), float("-inf")])
def test_out_of_range_or_nonfinite_scores_are_rejected(task, png_bytes, pipeline, scores, bad_points):
    scores[0]["points_awarded"] = bad_points
    assert_needs_review(grade(task, png_bytes))
    assert pipeline["rag"] == []


@pytest.mark.parametrize("case", [
    "missing", "duplicate", "extra", "unknown_evidence", "boolean_evidence",
    "string_evidence", "float_evidence", "missing_evidence",
])
def test_score_coverage_and_student_evidence_are_validated(task, png_bytes, pipeline, scores, case):
    if case == "missing":
        scores.pop()
    elif case == "duplicate":
        scores[1]["step_id"] = 1
    elif case == "extra":
        extra = deepcopy(scores[0])
        extra["step_id"] = 99
        scores.append(extra)
    elif case == "unknown_evidence":
        scores[0]["student_step_ids"] = [999]
    elif case == "boolean_evidence":
        scores[0]["student_step_ids"] = [True]
    elif case == "string_evidence":
        scores[0]["student_step_ids"] = ["1"]
    elif case == "float_evidence":
        scores[0]["student_step_ids"] = [1.0]
    else:
        scores[0].pop("student_step_ids")
    assert_needs_review(grade(task, png_bytes))
    assert pipeline["rag"] == []


def test_model_grading_failure_is_reviewable(task, png_bytes, pipeline, monkeypatch):
    async def match(*args, **kwargs):
        raise TimeoutError("synthetic grading timeout")

    monkeypatch.setattr(grading, "node_b_logic_matcher_async", match)
    assert_needs_review(grade(task, png_bytes))


@pytest.mark.parametrize("missing_field", ["feedback", "needs_review", "review_reason"])
def test_incomplete_grading_quality_state_cannot_produce_score(task, png_bytes, pipeline, scores, missing_field):
    scores[0].pop(missing_field)
    assert_needs_review(grade(task, png_bytes))
    assert pipeline["rag"] == []


@pytest.mark.parametrize("empty_field", ["student_step_description", "feedback"])
def test_zero_score_requires_an_explanation(task, png_bytes, pipeline, scores, empty_field):
    scores[0].update(
        points_awarded=0,
        is_correct=False,
        student_step_ids=[],
        student_step_description="未见求根过程。",
        feedback="未提供特征根，求根评分项不得分。",
    )
    scores[0][empty_field] = "  "
    assert_needs_review(grade(task, png_bytes))
    assert pipeline["rag"] == []


def test_explained_missing_work_can_receive_zero_without_fabricated_evidence(task, png_bytes, pipeline, scores):
    scores[0].update(
        points_awarded=0,
        is_correct=False,
        student_step_ids=[],
        student_step_description="未见求根过程。",
        feedback="未提供特征根，求根评分项不得分。",
    )
    report = grade(task, png_bytes)
    assert report.status == "graded"
    assert report.total_score == 6
    assert report.details[0].points_awarded == 0
    assert report.details[0].student_step_ids == []


def test_rag_failure_preserves_validated_score(task, png_bytes, pipeline, monkeypatch):
    async def rag(*args, **kwargs):
        raise RuntimeError("synthetic unavailable textbook store")

    monkeypatch.setattr(grading, "node_c_rag_feedback_async", rag)
    report = grade(task, png_bytes)
    assert report.status == "graded"
    assert report.total_score == 10
    assert len(report.details) == 2
    assert report.warnings


def test_rag_receives_task_question_and_current_rubric(task, png_bytes, pipeline):
    report = grade(task, png_bytes)
    assert report.status == "graded"
    assert pipeline["rag_context"] == [{
        "question_text": task.question_text,
        "rubric": [item.model_dump() for item in task.rubric],
        "standard_answer": task.standard_answer,
    }]
    assert pipeline["rag_callbacks"][0].func is grading.similarity_search
    assert pipeline["rag_callbacks"][0].keywords == {"top_k": 6}


def test_rag_enrichment_cannot_override_validated_scores(task, png_bytes, pipeline, monkeypatch):
    async def rag(results, *args, **kwargs):
        results[0]["points_awarded"] = 999
        results[0]["student_step_ids"] = [999]
        results[0]["feedback"] = "不得覆盖原反馈"
        results[0]["rag_knowledge"] = "参考单位圆稳定判据。"
        return {"enhanced_results": results, "overall": "教材反馈"}

    monkeypatch.setattr(grading, "node_c_rag_feedback_async", rag)
    report = grade(task, png_bytes)
    assert report.status == "graded"
    assert report.total_score == 10
    assert report.details[0].points_awarded == 4
    assert report.details[0].student_step_ids == [1]
    assert report.details[0].feedback != "不得覆盖原反馈"


def test_legacy_task_without_question_is_loaded_but_not_graded(task, png_bytes, pipeline):
    payload = task.model_dump()
    payload.pop("question_text")
    legacy_task = TaskCreateRequest(**payload)
    assert_needs_review(grade(legacy_task, png_bytes))
    assert pipeline["match"] == []


@pytest.mark.parametrize("points", [0, -1, float("nan"), float("inf")])
def test_rubric_rejects_nonpositive_or_nonfinite_points(task, points):
    payload = task.model_dump()
    payload["rubric"][0]["points"] = points
    with pytest.raises(ValidationError):
        TaskCreateRequest(**payload)


def test_rubric_rejects_duplicate_identifiers(task):
    payload = task.model_dump()
    payload["rubric"][1]["step_id"] = payload["rubric"][0]["step_id"]
    with pytest.raises(ValidationError):
        TaskCreateRequest(**payload)
