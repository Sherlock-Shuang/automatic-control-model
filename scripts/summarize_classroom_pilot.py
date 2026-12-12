"""Summarize anonymous paired pre/post observations from the classroom pilot."""
import argparse
import csv
from pathlib import Path
import re
from statistics import mean


COLUMNS = ("试点编号", "组别", "前测", "后测")
GROUPS = ("阅读", "实验")


def read_groups(stream):
    reader = csv.DictReader(stream)
    if not reader.fieldnames or len(reader.fieldnames) != len(COLUMNS) or set(reader.fieldnames) != set(COLUMNS):
        raise ValueError("请使用试点表头：" + ",".join(COLUMNS))
    groups = {name: [] for name in GROUPS}
    seen = set()
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"第 {reader.line_num} 行列数不对。")
        sid, group, *scores = [row[k].strip() for k in COLUMNS]
        if not re.fullmatch(r"P[0-9]{3,6}", sid) or sid in seen:
            raise ValueError(f"第 {reader.line_num} 行需要唯一的试点编号，如 P001。")
        if group not in groups:
            raise ValueError(f"第 {reader.line_num} 行组别应为阅读或实验。")
        if any(score and not re.fullmatch(r"[0-6]", score) for score in scores):
            raise ValueError(f"第 {reader.line_num} 行分数应为 0–6 的整数，缺测留空。")
        groups[group].append(tuple(int(s) if s else None for s in scores))
        seen.add(sid)
    return groups


def summarize(groups):
    lines = ["# 二阶系统课堂试点结果", "", "以下均值按同一学生前后测均齐全的记录计算，满分 6 分。", "",
             "| 组别 | 登记人数 | 配对人数 | 缺前测 | 缺后测 | 前测均分 | 后测均分 | 平均变化 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    gains = {}
    for group in GROUPS:
        rows = groups[group]
        pairs = [(a, b) for a, b in rows if a is not None and b is not None]
        means = ["待采集"] * 3
        if pairs:
            gains[group] = mean(b - a for a, b in pairs)
            means = [f"{mean(a for a, _ in pairs):.2f}", f"{mean(b for _, b in pairs):.2f}", f"{gains[group]:+.2f}"]
        counts = [len(rows), len(pairs), sum(a is None for a, _ in rows), sum(b is None for _, b in rows)]
        lines.append("| " + " | ".join(map(str, [group, *counts, *means])) + " |")
    lines.append("")
    if len(gains) == 2:
        difference = gains["实验"] - gains["阅读"]
        lines.append(f"本班两组平均变化之差（实验组减阅读组）为 {difference:+.2f} 分。")
    else:
        lines.append("两组各需至少一份配对记录才能计算变化之差。")
    lines.append("解释结果时同时核对分组方式、课前水平、缺测人数和课堂异常。")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    try:
        with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
            print(summarize(read_groups(stream)), end="")
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
