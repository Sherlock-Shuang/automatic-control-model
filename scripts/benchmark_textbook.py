"""Measure textbook evidence in the final ranked sources of the offline Q&A path."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PROBES = Path(__file__).with_name("textbook_probes.json")
TEXT = ROOT / "output/自动控制原理/hybrid_auto/自动控制原理_content_list.json"
TRANSCRIPTS = ROOT / "output/course-transcripts"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches(text, anchors):
    compact = "".join(text.split()).casefold()
    return all(token.casefold() in compact for token in anchors)


def measure(args, empty_db):
    sys.path.insert(0, str(args.code.resolve()))
    os.environ.update(COURSE_ANSWER_MODE=args.mode, COURSE_LIBRARY_ORIGIN="",
                      COURSE_TRANSCRIPTS_DIR=str(args.transcripts.resolve()),
                      COURSE_MATERIALS_DATABASE=str(empty_db), COURSE_GUIDES_DATABASE=str(empty_db.with_name("no-guides.sqlite")),
                      HF_HUB_OFFLINE="1",
                      CHROMA_DB_PATH=str(args.vector_dir.resolve()), EMBEDDING_LOCAL_FILES_ONLY="true",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", ANONYMIZED_TELEMETRY="false",
                      LANGSMITH_TRACING="false", LANGSMITH_TRACING_V2="false",
                      LANGCHAIN_TRACING="false", LANGCHAIN_TRACING_V2="false")
    from backend.services import course_answer, course_retrieval, course_sources, course_video, local_db

    if not Path(course_answer.__file__).resolve().is_relative_to(args.code.resolve()):
        raise ValueError("--code must contain the source tree to measure.")
    course_sources.CONTENT_LIST = args.text.resolve()
    recordings = course_video.course_recordings()
    if not recordings:
        raise ValueError("No timestamped recordings found. Supply --transcripts.")
    cases = json.loads(PROBES.read_text(encoding="utf-8"))
    rows = []
    vector_calls = []

    retrieve_text = course_retrieval.retrieve_course_text

    def checked_retrieval(*arguments, **keywords):
        vector_calls.append(False)
        documents = retrieve_text(*arguments, **keywords)
        vector_calls[-1] = True
        return documents

    # Run the real model-mode retrieval and citation selection. Replacing only
    # generation keeps the comparison offline and independent of model output.
    from langchain_core.runnables import RunnableLambda
    from langchain_core.messages import AIMessageChunk
    course_retrieval.retrieve_course_text = checked_retrieval
    if args.mode == "model":
        print("Opening local embedding model and textbook index…", file=sys.stderr, flush=True)
    store = local_db.get_vectorstore() if args.mode == "model" else None
    prompt = RunnableLambda(lambda inputs: inputs)
    generator = RunnableLambda(lambda _: AIMessageChunk(content="检索评测"))

    def components():
        return lambda: store, lambda _: generator, prompt

    for case in cases:
        if args.split != "all" and case["split"] != args.split:
            continue
        if not any(matches(p["excerpt"], case["anchors"]) for n in case["pages"]
                   for p in course_sources.course_page_passages(n)):
            raise ValueError("Reference passage does not match this textbook: " + case["id"])
        calls_before = len(vector_calls)
        answer = next(e["answer"] for e in course_answer.answer_events(case["question"], [], components=components)
                      if e["type"] == "result")
        if answer.get("guide") or answer.get("calculated"):
            raise RuntimeError("This probe uses a guide or calculator, not open retrieval: " + case["id"])
        if answer.get("error") or False in vector_calls or (args.mode == "model" and answer.get("extractive")):
            raise RuntimeError("Retrieval failed on " + case["id"])
        hits = []
        for source in answer["sources"][:3]:
            page = source.get("page")
            ok = page in case["pages"] and matches(source["excerpt"], case["anchors"])
            hits.append({"kind": source.get("kind") or "book", "page": page, "match": ok})
        rank = next((i for i, hit in enumerate(hits, 1) if hit["match"]), None)
        rows.append({"id": case["id"], "split": case["split"], "rank": rank,
                     "used_vector_index": len(vector_calls) > calls_before, "top3": hits})
        print(f"{args.mode} {case['id']} complete", file=sys.stderr, flush=True)
    report = {
        "scope": "course_answer.answer_events, textbook and timestamped recordings", "mode": args.mode,
        # Ignore the checkout's LF/CRLF policy when fingerprinting the questions.
        "probes_sha256": hashlib.sha256(PROBES.read_text(encoding="utf-8").encode()).hexdigest(),
        "textbook_sha256": digest(args.text),
        "recordings": len(recordings), "recordings_sha256": hashlib.sha256(
            "\n".join(sorted(r.digest for r in recordings)).encode()).hexdigest(),
        "split_counts": {
            split: {"hit_at_3": sum(r["rank"] is not None for r in rows if r["split"] == split),
                    "questions": sum(r["split"] == split for r in rows)}
            for split in sorted({r["split"] for r in rows})
        },
        "cases": rows,
    }
    if args.mode == "model":
        manifest = args.vector_dir / "rebuild_manifest.json"
        report["vector_manifest_sha256"] = digest(manifest) if manifest.is_file() else None
        report["embedding_model"] = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=ROOT, help="Checkout or exported tree containing backend/")
    parser.add_argument("--text", type=Path, default=TEXT, help="MinerU textbook content list JSON")
    parser.add_argument("--transcripts", type=Path, default=TRANSCRIPTS)
    parser.add_argument("--mode", choices=("local", "model"), default="local",
                        help="Model runs the normal retrieval route, with an offline generation stub.")
    parser.add_argument("--vector-dir", type=Path, default=ROOT / "output/course-knowledge-base-v2")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    parser.add_argument("--out", type=Path, help="Write a JSON report without any course text")
    options = parser.parse_args()
    with TemporaryDirectory() as directory:
        result = measure(options, Path(directory) / "no-materials.sqlite")
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
