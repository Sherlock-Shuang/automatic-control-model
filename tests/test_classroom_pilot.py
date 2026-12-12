from io import StringIO

import pytest

from scripts.summarize_classroom_pilot import read_groups, summarize


HEADER = "试点编号,组别,前测,后测\n"


def test_pilot_pairs_scores_without_counting_missing_as_zero():
    groups = read_groups(StringIO(HEADER + "P001,实验,1,4\nP002,阅读,0,2\nP003,实验,6,\n"))
    report = summarize(groups)
    assert "| 实验 | 2 | 1 | 0 | 1 | 1.00 | 4.00 | +3.00 |" in report
    assert "为 +1.00 分" in report
    assert "P001" not in report
    assert "待采集" in summarize(read_groups(StringIO(HEADER)))


@pytest.mark.parametrize("data", ["P001,实验,1,7", "P001,实验,0,5\nP001,阅读,0,1", "P001,未知,2,3"])
def test_pilot_rejects_inconsistent_records(data):
    with pytest.raises(ValueError):
        read_groups(StringIO(HEADER + data))
