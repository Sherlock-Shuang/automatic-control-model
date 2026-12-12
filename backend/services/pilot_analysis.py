"""Reproducible results for the second-order response exercise. No student identifiers."""
import csv
from datetime import datetime, timedelta, timezone
from io import StringIO
import math
from statistics import mean


GROUPS = ("阅读", "实验")
DIMENSIONS = ("超调量", "峰值时间", "极点解释")
STAGES = {"pre": "前测", "practice": "对照练习", "post": "后测", "review": "匿名阅卷", "done": "已完成"}
DEFAULT_PAIRS = {
    "pre": [{"z": 0.3, "w": 2}, {"z": 0.6, "w": 4}],
    "post": [{"z": 0.5, "w": 3.5}, {"z": 0.2, "w": 1.5}],
}
PRACTICE = [{"z": 0.25, "w": 2.5}, {"z": 0.65, "w": 2.5}]
MODEL = "从静止状态给标准二阶系统 G(s) = ωₙ² / (s² + 2ζωₙs + ωₙ²) 施加单位阶跃。"
PROMPTS = (
    "A 和 B 哪个超调量更大？为什么？",
    "哪一个先到达第一个峰值？说明你比较的量。",
    "写出两组闭环极点，解释它们的位置与响应变化的关系。",
)
RUBRIC = (
    ("判断错误或未答", "比较正确", "比较正确，能解释阻尼比的作用"),
    ("判断错误或未答", "比较正确", "比较正确，并联系阻尼振荡频率"),
    ("位置或关系错误或未答", "位置或变化趋势正确", "联系实部与衰减、虚部与振荡"),
)


def measures(p):
    z, w = p["z"], p["w"]
    d = math.sqrt(1 - z*z)
    return 100 * math.exp(-math.pi*z/d), math.pi / (w*d), -z*w, w*d


def reference(pair):
    a, b = map(measures, pair)
    return [
        f"{'A' if a[0] > b[0] else 'B'} 的阻尼比更小，超调量更大。A 约 {a[0]:.2f}%，B 约 {b[0]:.2f}%。",
        f"{'A' if a[1] < b[1] else 'B'} 的 ωd 更大，先到峰值。tₚ = π / ωd，A 约 {a[1]:.3f} s，B 约 {b[1]:.3f} s。",
        f"A 为 {a[2]:.3f} ± {a[3]:.3f}j，B 为 {b[2]:.3f} ± {b[3]:.3f}j。"
        "实部越负，振荡包络衰减越快。虚部绝对值越大，振荡越快。",
    ]


def assigned_groups(count):
    """Shuffle once on closing enrolment, including those missing the pre-test."""
    from secrets import SystemRandom
    random = SystemRandom()
    groups = list(GROUPS) * (count // 2)
    if count % 2:
        groups.append(random.choice(GROUPS))
    random.shuffle(groups)
    return groups


def paired_summary(rows):
    """Each row represents one non-withdrawn enrolment, including incomplete pairs."""
    summary = []
    for group in GROUPS:
        selected = [r for r in rows if r["group"] == group]
        pairs = [r for r in selected if r["pre"] is not None and r["post"] is not None]
        item = dict(group=group, registered=len(selected), paired=len(pairs),
                    practice=sum(r["practiced"] for r in selected),
                    missing_pre=sum(r["pre"] is None for r in selected),
                    missing_post=sum(r["post"] is None for r in selected),
                    pre=None, post=None, change=None, dimensions=[])
        if pairs:
            for stage in ("pre", "post"):
                item[stage] = mean(sum(r[stage]) for r in pairs)
            item["change"] = mean(sum(r["post"]) - sum(r["pre"]) for r in pairs)
            for i, name in enumerate(DIMENSIONS):
                item["dimensions"].append(dict(name=name, pre=mean(r["pre"][i] for r in pairs),
                                               post=mean(r["post"][i] for r in pairs),
                                               change=mean(r["post"][i]-r["pre"][i] for r in pairs)))
        summary.append(item)
    changes = [x["change"] for x in summary]
    return {"groups": summary, "difference": None if None in changes else changes[1] - changes[0]}


def csv_export(rows):
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(("试点编号", "组别", "前测", "后测"))
    for row in rows:
        writer.writerow([row["sid"], row["group"],
                         *(sum(row[k]) if row[k] is not None else "" for k in ("pre", "post"))])
    return output.getvalue().encode("utf-8-sig")


def detail_export(rows):
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["试点编号", "组别", "已确认练习", *(stage+name for stage in ("前测", "后测") for name in DIMENSIONS)])
    for row in rows:
        writer.writerow([row["sid"], row["group"], "是" if row["practiced"] else "否",
                         *(row["pre"] or [""]*3), *(row["post"] or [""]*3)])
    return output.getvalue().encode("utf-8-sig")


def beijing(ts):
    return datetime.fromtimestamp(ts, timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")


def safe_note(text):
    # Imported notes stay plain text even when the report is rendered by a Markdown editor.
    return " ".join(text.split()).translate(str.maketrans("<>[]|*_#", "＜＞［］｜＊＿＃"))


def report(meta):
    def metric(value, sign=False):
        return "缺数据" if value is None else format(value, "+.2f" if sign else ".2f")

    info, results = meta["info"], meta["results"]
    lines = ["# 二阶系统的阶跃响应 · 课堂试点记录", "", safe_note(info["title"]),
             "", "教材与课次　" + safe_note(info["material"]),
             "", "系统版本　" + (safe_note(info.get("version", "")) or "未登记"),
             "", "## 课堂经过", "",
             "按北京时间记录各阶段开始时刻。老师统一切换阶段，实际在屏时间可能因掉线、提前提交而不同。", ""]
    lines.extend(f"- {STAGES[k]}　{beijing(meta['times'][k])}" for k in STAGES)
    elapsed = meta["times"]["post"] - meta["times"]["practice"]
    lines.extend(["", f"全班练习窗口 {elapsed} 秒。分组前冻结报名名单，随机打乱后等额分配，奇数时随机决定多一人的组。"
                  f"共有 {meta['withdrawn']} 人撤回，已从下表移除。练习确认仅表示主动点击完成，不能证明实际操作时长。",
                  "", "两组阅读相同说明，对照同一对单位阶跃曲线。阅读组看固定图，实验组可以调节参数。"
                  "试点窗口内不提供助教答疑。教师在隐藏组别和编号的情况下按相同标准阅卷。",
                  "", "课堂异常与补充说明　" + (safe_note(meta["notes"]) or "未记录，请授课教师核对。"),
                  "", "## 配对结果", "",
                  "每次满分 6 分。均值只计前后测都提交且已阅卷的同一批学生，缺测留空。未确认练习者仍保留在原组。",
                  "", "| 组别 | 登记 | 确认练习 | 配对 | 缺前测 | 缺后测 | 前测均分 | 后测均分 | 平均变化 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for x in results["groups"]:
        lines.append("| " + " | ".join(map(str, [x["group"], x["registered"], x["practice"], x["paired"],
                                                 x["missing_pre"], x["missing_post"], metric(x["pre"]),
                                                 metric(x["post"]), metric(x["change"], True)])) + " |")
    diff = results["difference"]
    lines += ["", "两组各需至少一份配对成绩才能比较。" if diff is None else
              f"本次实验组平均变化减去阅读组平均变化为 {diff:+.2f} 分。"]
    for x in results["groups"]:
        if x["dimensions"]:
            lines += ["", "### " + x["group"] + "组分项成绩", ""]
            lines += [f"- {d['name']}　{d['pre']:.2f} → {d['post']:.2f} 分，变化 {d['change']:+.2f} 分。"
                      for d in x["dimensions"]]
    lines.extend(["", "本次比较只反映该班、该次练习的观察结果。解释时请核对起点差异、题目难度、缺测、换组及额外辅导。"
                  "没有独立课堂观察时，系统无法核实学生是否使用其他工具。这份记录不能证明长期学习效果或模型准确率。",
                  "", "## 题目与评分依据", "", MODEL, ""])
    for k, pair in [("pre", info["pre"]), ("practice", PRACTICE), ("post", info["post"])]:
        lines.append("- " + STAGES[k] + "　" + "，".join(f"{label} 的 ζ = {p['z']}、ωₙ = {p['w']} rad/s"
                                                           for label, p in zip("AB", pair)))
    for i, prompt in enumerate(PROMPTS):
        lines += ["", f"### {i+1}. {prompt}", "", "。".join(f"{j} 分为{r}" for j, r in enumerate(RUBRIC[i])) + "。",
                  "", "前测参考　" + reference(info["pre"])[i], "", "后测参考　" + reference(info["post"])[i]]
    return ("\n".join(lines) + "\n").encode("utf-8")
