"""Check the installed edition and prepare an offline teacher copy with no course excerpts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services import course_sources, course_video, study_topics


def digest(data):
    return sha256(data.encode("utf-8")).hexdigest()


def verify():
    # Only inspect the local textbook and timed transcripts. No model or network access.
    os.environ["COURSE_LIBRARY_ORIGIN"] = ""
    catalog = study_topics.CATALOG.read_text("utf-8")
    data = json.loads(catalog)
    topics = study_topics.topics()
    if len(topics) != len(data["topics"]) or not topics:
        raise ValueError("知识点目录有重复编号或缺项。")
    beats, done, active = [], set(), set()
    def walk(key):
        if key in active or key not in topics:
            raise ValueError("先修关系有环或编号不存在 " + key)
        if key in done:
            return
        active.add(key)
        for parent in topics[key]["needs"]:
            walk(parent)
        active.remove(key)
        done.add(key)

    total_pages = course_sources.course_pdf_length()
    for key, item in topics.items():
        walk(key)
        matched = study_topics.book_source(item)
        clip = study_topics.topic_clip(key)
        if clip and not (0 <= clip["start_ms"] < clip["end_ms"] and clip["excerpt"].strip()):
            raise ValueError("字幕片段缺少有效的起止时间或内容 " + key)
        beats.append(dict(id=key, page=item["page"], verified=bool(matched and 0 < item["page"] <= total_pages),
                          timestamp=clip["time_range"] if clip else None))
    if any(not row["verified"] for row in beats):
        raise ValueError("请核对教材版本和以下知识点的页码：" +
                         "、".join(row["id"] for row in beats if not row["verified"]))

    # KaTeX is already part of the app. Serialize MathML so the review page works offline.
    math = [match[1] for match in re.finditer(r"\$([^$\n]+)\$", json.dumps(data,ensure_ascii=False))]
    math = [json.loads('"'+value+'"') for value in math]
    converted = subprocess.run(["node", "-e", """
const katex = require('./deploy/native/student/vendor/katex.min.js');
const formulas = JSON.parse(require('node:fs').readFileSync(0,'utf8'));
const entries = [...new Set(formulas)].map(f=>[f,katex.renderToString(f,{
  output:'mathml', trust:false, throwOnError:true, strict:'error', maxSize:40, maxExpand:750
})]);
process.stdout.write(JSON.stringify(Object.fromEntries(entries)));
"""], cwd=ROOT, input=json.dumps(math).encode("utf-8"), stdout=subprocess.PIPE, check=True)
    report = dict(catalog_sha256=digest(catalog), textbook_index_sha256=sha256(course_sources.CONTENT_LIST.read_bytes()).hexdigest(),
                  chapters=len(data["chapters"]), topics=len(topics), prerequisites=sum(len(t["needs"]) for t in topics.values()),
                  exercises=sum(len(t["checks"]) for t in topics.values()), formulas=len(math), verified_book_pages=len(beats),
                  recordings=len(course_video.course_recordings()), timed_topics=sum(bool(r["timestamp"]) for r in beats))
    return report, beats, data, json.loads(converted.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review",type=Path,help="Write self-contained teacher review HTML")
    parser.add_argument("--out",type=Path,help="Write evidence check JSON without source text")
    args = parser.parse_args()
    report, beats, data, rendered = verify()
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps({**report,"items":beats},ensure_ascii=False,indent=2)+"\n","utf-8")
    if args.review:
        template = Path(__file__).with_name("study-review.html").read_text("utf-8")
        # Deliberately omit all indexes, local filenames, excerpts, keywords and playback identifiers.
        items = [{k:t[k] for k in ("id","section","title","needs","page","ask","guide","checks")}
                 for t in data["topics"]]
        payload = dict(version=report["catalog_sha256"][:12], topics=items, chapters=data["chapters"], math=rendered)
        encoded = json.dumps(payload,ensure_ascii=False).replace("<",r"\u003c")
        args.review.parent.mkdir(parents=True,exist_ok=True)
        args.review.write_text(template.replace("/*COURSE_DATA*/null", encoded), "utf-8")


if __name__ == "__main__":
    main()
