"""Teacher judgement and measured latency stay separate from simulated outcomes."""
import json

import pytest
from streamlit.testing.v1 import AppTest

from backend.services.course_evaluation import EvaluationStore, SCHEMA, metrics, read_samples
from frontend.course_evaluation import evaluation_summary


def sample(sid="q1", **updates):
    return {"id": sid, "question": "相位裕度怎么看？", "answer": "见教材 [S1]", "mode": "model",
            "status": "ok", "elapsed_ms": 2300, "sources": [{"id": "S1", "page": 9, "excerpt": "相位裕度"}], **updates}


def data(*rows):
    return json.dumps({"schema": SCHEMA, "samples": rows}, ensure_ascii=False).encode()


def test_reimport_does_not_replace_teacher_review_and_conflict_rolls_back(tmp_path):
    store = EvaluationStore(tmp_path / "test.db")
    group = store.import_file(data(sample()), "A.json")
    store.review("q1", 0, [True], "grounded")
    assert store.import_file(data(sample()), "renamed.json") == group
    assert store.rows(group)[0]["review"] == {"relevance": [True], "judgement": "grounded"}
    with pytest.raises(ValueError, match="同一编号"):
        store.import_file(data(sample("new"), sample(answer="另一条结果")), "B.json")
    assert len(store.groups()) == len(store.rows()) == 1
    with pytest.raises(ValueError, match="已更新"):
        store.review("q1", 0, [False], "hallucinated")


def test_explicit_denominators_failures_and_abstentions(tmp_path):
    store = EvaluationStore(tmp_path / "test.db")
    store.import_file(data(sample(), sample("q2", sources=[], elapsed_ms=3700), sample("q3", elapsed_ms=3000),
                           sample("q4", answer="", elapsed_ms=None, status="error")), "four.json")
    store.review("q1", 0, [True], "hallucinated")
    store.review("q2", 0, [], "abstained")
    m = metrics(store.rows())
    assert m == {"samples": 4, "completed": 3, "failed": 1, "reviewed": 2, "pending": 1,
                 "hits": 1, "relevant_slots": 1, "slots": 6, "unsupported": 1, "substantive": 1,
                 "abstained": 1, "mean_complete_ms": 3000, "browser_first_count": 0,
                 "browser_complete_count": 0, "mean_browser_first_ms": None, "mean_browser_complete_ms": None}
    summary = evaluation_summary(store.rows(), "model", "盲测题")
    assert "50.0%（1/2）" in summary and "100.0%（1/1）" in summary and "3.00 秒" in summary
    assert "达标" not in summary and "失败 1 次" in summary
    with pytest.raises(ValueError):
        store.review("q3", 0, [None], "grounded")
    with pytest.raises(ValueError):
        store.review("q4", 0, [True], "grounded")


@pytest.mark.parametrize("changes", [{"elapsed_ms": None}, {"elapsed_ms": True}, {"elapsed_ms": float("nan")},
                                     {"status": "bad"}, {"sources": ["教材"]}, {"sources": [{}]*4}])
def test_reject_missing_latency_and_bad_data(changes):
    with pytest.raises(ValueError):
        read_samples(data(sample(**changes)))


def timing(first=None, complete=None):
    return {"scope": "submit-to-visible-v1", "first_visible_ms": first, "complete_visible_ms": complete}


def test_browser_sample_enriches_legacy_import_and_keeps_review(tmp_path):
    store = EvaluationStore(tmp_path / "latency.db")
    group = store.import_file(data(sample()), "旧文件")
    store.review("q1", 0, [True], "grounded")
    for observed in [timing(800), timing(800, 3100), None]:
        store.import_file(data(sample(browser_timing=observed)), "另一台设备")
    record = store.rows(group)[0]
    assert record["browser_timing"] == timing(800, 3100)
    assert record["revision"] == 1 and record["review"]["judgement"] == "grounded"
    with pytest.raises(ValueError, match="计时不一致"):
        store.import_file(data(sample("new"), sample(browser_timing=timing(50, 100))), "冲突")
    assert store.rows() == [record]
    store.import_file(data(sample("q2", browser_timing=timing(100)), sample("q3"),
                           sample("error", status="error", browser_timing=timing(600))), "混合样本")
    results = metrics(store.rows())
    assert results["browser_first_count"] == 2 and results["mean_browser_first_ms"] == 450
    assert results["browser_complete_count"] == 1 and results["mean_browser_complete_ms"] == 3100
    assert results["mean_complete_ms"] == 2300
    report = evaluation_summary(store.rows(), "model", "课堂试用")
    assert "浏览器首段呈现的平均耗时 | 0.45 秒（2/3" in report
    assert "浏览器完整回答呈现的平均耗时 | 3.10 秒（1/3" in report
    assert "服务端处理平均耗时 | 2.30 秒（3 道" in report
    assert "完整正文呈现 未测得" in report


@pytest.mark.parametrize("bad", [timing(500, 400), timing(True, 200), timing(30, -2), timing(10, 86_400_001),
                                 {"scope": "server", "first_visible_ms": 1}])
def test_browser_sample_rejects_misleading_clocks(bad):
    with pytest.raises(ValueError, match="浏览器"):
        read_samples(data(sample(browser_timing=bad)))
    assert "browser_timing" not in read_samples(data(sample(browser_timing=timing())))[0]


def test_error_has_no_browser_complete_time():
    with pytest.raises(ValueError, match="完成状态"):
        read_samples(data(sample(status="error", browser_timing=timing(10, 100))))


def test_ui_reviews_one_question_without_default_votes(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_EVALUATION_DATABASE", str(tmp_path / "teacher.db"))
    store = EvaluationStore()
    store.import_file(data(sample(), sample("q2", mode="local")), "示例.json")
    app = AppTest.from_string(
        "from frontend.course_evaluation import render_course_evaluation\nrender_course_evaluation()",
        default_timeout=15,
    ).run()
    assert not app.exception
    app.button[-1].click().run()
    assert app.warning and not store.rows()[0]["review"]
    app.radio[1].set_value("相关")
    app.radio[2].set_value("grounded")
    app.button[-1].click().run()
    assert not app.exception
    assert store.rows()[0]["review"]["relevance"] == [True]
