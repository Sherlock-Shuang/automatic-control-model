import pytest

from backend.services.control_calculations import calculation_check
from backend.services.course_answer import _eligible_source


@pytest.mark.parametrize(("question", "expected"), [
    ("特征多项式 s³+3s²+2s+10，求劳斯表首列及右半平面根数", ("1, 3, -4/3, 10", "共变号 2 次")),
    ("用劳斯判据分析 s^3+6s^2+11s+6", ("1, 6, 10, 6", "共变号 0 次")),
    ("单位负反馈 G(s)=K/[s(s+2)]。K>0 时是否稳定？", ("K=1 时重根为 -1", "临界阻尼且渐近稳定")),
    ("单位负反馈 G(s)=K/[s(s+4)] 的临界阻尼条件？", ("K=4 时重根为 -2",)),
    (r"闭环 $T(s)=\frac{4}{s^{2}+2s+4}$，求超调和峰值时间", ("π/√(3)≈1.8138", "16.30%")),
    ("T(s)=9/(s^2+6s+9)，求阻尼及超调", ("重极点为 -3", "临界阻尼且渐近稳定")),
])
def test_verifies_control_arithmetic(question, expected):
    facts = calculation_check(question)
    assert all(value in facts for value in expected)


def test_ramp_follows_last_student_system():
    previous = [
        {"role": "user", "content": "单位负反馈 G(s)=4/(s+1)，求单位阶跃误差"},
        {"role": "assistant", "content": "G(s)=9/(s+9)"},
    ]
    facts = calculation_check("那单位斜坡误差呢？", previous)
    assert "1/5" in facts and "sG(s)=0" in facts and "无界" in facts


@pytest.mark.parametrize("question", ["离散系统 T(z)=4/(z^2+2z+4)，峰值时间？",
                                      "求 s^3+s 的劳斯表", "T(s)=4/(s^2+2s+4)*(s+1)，超调量"])
def test_unsupported_inputs_do_not_get_numerical_facts(question):
    assert not calculation_check(question)


def test_citation_requires_the_specific_rule_and_matching_domain():
    assert not _eligible_source({"excerpt": "用极点配置的算法求增益"}, "劳斯表首列为什么变号？")
    assert _eligible_source({"excerpt": "第一列系数符号改变的次数等于右半平面根数。"}, "劳斯表首列为什么变号？")
    assert not _eligible_source({"excerpt": "在 z 平面中，极点应在单位圆内"}, "连续系统什么时候稳定？")
    assert _eligible_source({"excerpt": "在 z 平面中，极点应在单位圆内"}, "连续和离散的判据有何不同？")


def test_routh_exercise_answers_with_a_checked_table_and_only_supporting_sources(monkeypatch):
    from backend.services import course_answer, course_sources

    rule = {"page": 84, "excerpt": "第一列符号改变的次数等于右半平面根数。"}
    distractor = {"page": 319, "excerpt": "极点配置的算法。"}
    monkeypatch.setattr(course_sources, "search_book_passages",
                        lambda q: [rule] if "符号 改变" in q else [distractor])
    monkeypatch.setattr(course_answer.remote_library, "answer_sources", lambda q: ([], []))
    def unexpected_model():
        raise AssertionError("A normal numeric Routh table is computed directly.")
    result = list(course_answer.answer_events("s³+3s²+2s+10，求劳斯首列及右半平面根数",
                  [], components=unexpected_model))[-1]["answer"]
    assert not result.get("error") and result["calculated"]
    assert "1, 3, -4/3, 10" in result["content"] and "根数为 2" in result["content"]
    assert [s["page"] for s in result["sources"]] == [84]
    assert "[S1]" in result["content"]
