import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import rubric_draft


def draft(monkeypatch, question, answer, items, *, conflict=False):
    mocked = AsyncMock(return_value=json.dumps({"conflict": conflict, "items": [
        {"description": desc, "points": pts, "source_quote": source} for desc, pts, source in items
    ]}))
    monkeypatch.setattr(rubric_draft, "suggest_rubric_async", mocked)
    response = TestClient(app).post("/api/assignment/rubric-draft", json={
        "question_text": question, "standard_answer": answer,
    })
    assert response.status_code == 200
    return response.json()


def test_source_marks_are_retained(monkeypatch):
    result = draft(monkeypatch, "第一题（满分4分）求增益\n第二题（满分6分）判断稳定性",
                   "求出增益 4分；列出判据 6分。",
                   [("求出增益", 4, "求出增益 4分"), ("列出判据", 6, "列出判据 6分")])
    assert [x["points"] for x in result["rubric"]] == [4, 6]
    assert "标注" in result["note"]
    assert result["evidence"]["1"] == "标准答案「求出增益 4分」"
    assert result["confirm_total"]


def test_incomplete_subtotal_is_not_claimed_as_paper_total(monkeypatch):
    question = "第一题 判断稳定性（满分6分）。\n第二题 画出框图。"
    result = draft(monkeypatch, question, "参照教材。", [])
    assert result["confirm_total"]
    assert "按原文总分 6" not in result["note"]
    assert "建议满分" in result["note"]


@pytest.mark.parametrize(("header", "scale", "note"), [
    ("单位阶跃输入持续5分钟。", 100, "建议满分 100 分"), ("本试卷共20分", 20, "原文总分为 20 分"),
])
def test_suggested_points_have_a_visible_scale(monkeypatch, header, scale, note):
    result = draft(monkeypatch, header + "\n求闭环增益并判断稳定性", "结合公式计算。",
                   [("求增益", scale/2, ""), ("判断稳定性", scale/2, "")])
    assert [x["step_id"] for x in result["rubric"]] == [1, 2]
    assert note in result["note"]


@pytest.mark.parametrize("items", [
    [("A", 30, "")],  # sum incompatible with specified total
    [("A", 5, "不存在的 5 分"), ("B", 15, "")],
    [("A", -1, "")], [("A", 1e8, "")], [(" ", 20, "")],
])
def test_unverified_plans_fall_back_to_printed_total(monkeypatch, items):
    result = draft(monkeypatch, "满分：20分。分两步求解。", "参考过程。", items)
    assert len(result["rubric"]) == 1 and result["rubric"][0]["points"] == 20
    assert "核对" in result["note"]


def test_conflicting_totals_and_incomplete_allocations(monkeypatch):
    for question, answer, items in [
        ("本卷总分20分", "原题总评\n满分30分", []),
        ("第一问5分；第二问10分", "分别说明。", [("一", 5, "第一问5分")]),
    ]:
        result = draft(monkeypatch, question, answer, items)
        assert "核对" in result["note"] and "建议满分" in result["note"]


def test_question_count_is_not_the_assignment_total(monkeypatch):
    result = draft(monkeypatch, "本次作业共5道题，每题20分。", "解答各题。",
                   [(f"第{i}题", 20, "每题20分") for i in range(1, 6)])
    assert [row["points"] for row in result["rubric"]] == [20] * 5
    assert "采用材料" in result["note"]


def test_repeated_allocations_cannot_hide_a_missing_question(monkeypatch):
    question = "第一题（5分）求闭环增益\n第二题（5分）判断稳定性"
    answer = "第一题（5分）增益为 2；第二题（5分）稳定。"
    rows = [("求出增益", 5, "第一题（5分）"), ("判断稳定性", 5, "第二题（5分）")]
    complete = draft(monkeypatch, question, answer, rows)
    assert len(complete["rubric"]) == 2 and "采用材料" in complete["note"]
    incomplete = draft(monkeypatch, question, answer, rows[:1])
    assert "核对原件配分" in incomplete["note"]


def test_conflicting_marks_for_one_question_are_flagged(monkeypatch):
    result = draft(monkeypatch, "第一题（5分）写出结构。", "第一题（8分）结构如下。",
                   [("求出结构", 5, "第一题（5分）"), ("求出结构", 8, "第一题（8分）")])
    assert "第一题出现不同配分" in result["note"]


@pytest.mark.parametrize("question", [
    "自动控制原理练习（满分10分）\n求闭环极点。",
    "第一题（6分）求阶跃响应。\n第二题（4分）判断稳定性。",
])
def test_ten_point_assignment_survives_invalid_model_plan(monkeypatch, question):
    result = draft(monkeypatch, question, "参考答案。", [("综合评分", 100, "")])
    assert [row["points"] for row in result["rubric"]] == [10]


def test_provider_failure_does_not_require_entering_a_rubric(monkeypatch):
    mock = AsyncMock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr(rubric_draft, "suggest_rubric_async", mock)
    client = TestClient(app)
    result = client.post("/api/assignment/rubric-draft", json={"question_text": "分析系统", "standard_answer": "答案"}).json()
    assert len(result["rubric"]) == 1 and result["rubric"][0]["points"] == 100
    assert "未能生成" in result["note"]
    assert client.post("/api/assignment/rubric-draft", json={"question_text": " ", "standard_answer": "答案"}).status_code == 422
    mock.assert_awaited_once()
