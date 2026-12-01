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
                 "abstained": 1, "mean_complete_ms": 3000}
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
