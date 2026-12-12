"""Build the course Sandbox code bundle, or a separate opt-in course material archive.

    python deploy/sandbox/pack_course.py
    python deploy/sandbox/pack_course.py materials --textbook --mooc-transcripts --index
    python deploy/sandbox/pack_course.py models

The materials command is for materials approved for the target classroom. Its
archive is local, outside the Vercel project. Extract it at /mnt/course-data.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[2]
CODE_ARCHIVE = Path("deploy/vercel/private/course-code.tar.gz")
MATERIALS_ARCHIVE = Path("output/deploy-private/course-materials.tar.gz")
MODELS_ARCHIVE = Path("output/deploy-private/course-models.tar.gz")

# Every source is named explicitly. An extra file in a source directory is not
# a release asset until its path is reviewed and added here.
CODE_FILES = """
.streamlit/config.toml
app.py
constraints.txt
requirements.txt
requirements-transcription.txt
backend/__init__.py
backend/main.py
backend/native.py
backend/requirements.txt
backend/api/__init__.py
backend/api/classroom_pilot.py
backend/api/homework.py
backend/api/learner_feedback.py
backend/api/native_student.py
backend/api/native_teacher.py
backend/api/queue_worker.py
backend/models/__init__.py
backend/models/schemas.py
backend/services/__init__.py
backend/services/ai_pipeline.py
backend/services/assignment_files.py
backend/services/classroom_feedback.py
backend/services/classroom_pilot.py
backend/services/pilot_analysis.py
backend/services/course_activity.py
backend/services/course_audio.py
backend/services/course_answer.py
backend/services/control_calculations.py
backend/services/course_chat.py
backend/services/course_evaluation.py
backend/services/course_guides.py
backend/services/course_images.py
backend/services/course_materials.py
backend/services/course_notebook.py
backend/services/course_retrieval.py
backend/services/course_sources.py
backend/services/course_video.py
backend/services/grade_export.py
backend/services/grading.py
backend/services/grading_batches.py
backend/services/grading_requests.py
backend/services/local_db.py
backend/services/material_retrieval.py
backend/services/pdf_utils.py
backend/services/provider_errors.py
backend/services/reading_context.py
backend/services/report_store.py
backend/services/remote_library.py
backend/services/rubric_draft.py
backend/services/storage_paths.py
backend/services/study_topics.py
deploy/native/student/study-topics.json
backend/services/supabase_db.py
frontend/app.py
frontend/assignment_setup.py
frontend/classroom_feedback.py
frontend/course_audio_import.py
frontend/course_clip.py
frontend/course_clip_component/index.html
frontend/course_evaluation.py
frontend/course_history.py
frontend/course_library.py
frontend/course_notebook.py
frontend/course_recents.py
frontend/course_recents_component/index.html
frontend/homework_client.py
frontend/math_rendering.py
frontend/reading_passages.py
frontend/requirements.txt
frontend/student.css
frontend/styles.css
frontend/teacher.css
frontend/teaching_materials.py
frontend/theme.py
deploy/sandbox/Caddyfile
deploy/sandbox/install.sh
deploy/sandbox/start.sh
""".split()

BOOK_FILES = (
    "自动控制原理/hybrid_auto/自动控制原理_origin.pdf",
    "自动控制原理/hybrid_auto/自动控制原理_content_list.json",
)
REVIEW_FILE = "course-review/nyquist.json"

# These digests identify the reviewed, single-collection v2 course index. Its
# source database, transaction journals and workbench stores are never copied.
VECTOR_SEGMENT = "f3021f9f-8f1c-4bf1-8cdd-5eec7dc9409e"
INDEX_FILES = {
    "chroma.sqlite3": "780627e4babae65a26d97276c5881143559c497f8dbf74215e03cf84123b098b",
    f"{VECTOR_SEGMENT}/data_level0.bin": "c64e5672cf2ccbba94c66bc60adc6acbb37a29a4a5942aa67e9e475810f53428",
    f"{VECTOR_SEGMENT}/header.bin": "1e6b04337ba498a8b6284ff9bc17ee79ed6fce48d08861188bcba9b308314428",
    f"{VECTOR_SEGMENT}/index_metadata.pickle": "7de64e9c8a9fbe93750eea5881bcb00866cef04ef236ad4017cff1ef44292542",
    f"{VECTOR_SEGMENT}/length.bin": "06a9484542886fb498f3cf508c04032fa39e482ca96b2ae27d9156ae0607623b",
    f"{VECTOR_SEGMENT}/link_lists.bin": "cdf446bc69817fd4d2a3ce2724dfaca0c69bd4699a52deff62435d1b76268387",
}
MODEL_ID = "BAAI/bge-small-zh-v1.5"
BGE_CACHE = "models--BAAI--bge-small-zh-v1.5"
BGE_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
BGE_FILES = (
    "1_Pooling/config.json", "config.json", "config_sentence_transformers.json", "model.safetensors",
    "modules.json", "README.md", "sentence_bert_config.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.txt",
)
BGE_WEIGHTS_SHA = "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026"
WHISPER_BASE_SHA = "ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e"


def mooc_transcripts():
    for course, count in (("自动控制原理", 18), ("自动控制原理（二）", 9)):
        for number in range(count):
            suffix = f" ({number})" if number else ""
            yield f"course-transcripts/{course}_中国大学MOOC(慕课){suffix}_mp4_script.md"


def reject_link(path):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"归档路径包含链接或重解析点：{path}")
    return info


def checked_file(root, relative):
    path = root
    for segment in relative.parts:
        path = path / segment
        info = reject_link(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"归档成员须为普通文件：{relative}")
    return path


def check_checksum(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"文件内容与已核验版本不符：{path.name}")


def index_sources(root):
    folder = Path("output/course-knowledge-base-v2")
    for name, expected in INDEX_FILES.items():
        path = checked_file(root, folder / name)
        check_checksum(path, expected)
        yield f"course-knowledge-base/{name}", path
    path = checked_file(root, folder / "rebuild_manifest.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    # The desktop manifest also records the owner's original absolute paths.
    runtime = {key: raw[key] for key in ("status", "chunk_count", "collection_name", "embedding_model")}
    expected = dict(status="complete", chunk_count=16842, collection_name="langchain", embedding_model=MODEL_ID)
    if runtime != expected:
        raise ValueError("课程索引的集合、片段数或模型与已核验版本不符。")
    yield "course-knowledge-base/rebuild_manifest.json", json.dumps(runtime).encode()


def build_models(root):
    root = Path(root).resolve(strict=True)
    cache = Path.home() / ".cache"
    snapshot = Path("huggingface/hub") / BGE_CACHE / "snapshots" / BGE_REVISION
    target = f"models/embedding/{BGE_CACHE}"
    sources = [(f"{target}/refs/main", BGE_REVISION.encode())]
    for name in BGE_FILES:
        path = checked_file(cache, snapshot / name)
        if name == "model.safetensors":
            check_checksum(path, BGE_WEIGHTS_SHA)
        sources.append((f"{target}/snapshots/{BGE_REVISION}/{name}", path))
    whisper = checked_file(cache, Path("whisper/base.pt"))
    check_checksum(whisper, WHISPER_BASE_SHA)
    sources.append(("models/whisper/base.pt", whisper))
    return write_archive(root, MODELS_ARCHIVE, sources)


def write_archive(root, destination, sources):
    folder = root
    for part in destination.parent.parts:
        folder = folder / part
        folder.mkdir(exist_ok=True)
        reject_link(folder)
    target = root / destination
    if target.exists() or target.is_symlink():
        checked_file(root, destination)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as raw:
            temporary = Path(raw.name)
            # Fix gzip/tar timestamps, owners, and permission metadata for a
            # reproducible bundle that does not disclose host usernames.
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=5) as gz:
                with tarfile.open(fileobj=gz, mode="w") as archive:
                    for name, source in sorted(sources):
                        member = tarfile.TarInfo(name)
                        member.mode = 0o755 if name.endswith(".sh") else 0o644
                        if name.endswith(".sh"):
                            source = source.read_bytes().replace(b"\r\n", b"\n")
                        if isinstance(source, bytes):
                            member.size = len(source)
                            archive.addfile(member, io.BytesIO(source))
                        else:
                            with source.open("rb") as stream:
                                member.size = os.fstat(stream.fileno()).st_size
                                archive.addfile(member, stream)
        os.replace(temporary, target)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)
    return target


def build(root, *, materials=False, textbook=False, transcripts=False, index=False, review_index=False):
    root = Path(root).resolve(strict=True)
    if materials != bool(textbook or transcripts or index or review_index):
        raise ValueError("课程资料须单独构建，并指定教材、课堂字幕或索引。")
    if materials:
        names = [*(BOOK_FILES if textbook else ()), *(mooc_transcripts() if transcripts else ())]
        if review_index:
            names.append(REVIEW_FILE)
        sources = [(name, checked_file(root, Path("output") / name)) for name in names]
        if index:
            sources.extend(index_sources(root))
        return write_archive(root, MATERIALS_ARCHIVE, sources)
    sources = [(name, checked_file(root, Path(name))) for name in CODE_FILES]
    return write_archive(root, CODE_ARCHIVE, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("code", help="生成仅含程序源码的运行包（默认）。")
    commands.add_parser("models", help="将公开预训练的 BGE 和 Whisper 模型从本机缓存另存为本地模型包。")
    course = commands.add_parser("materials", help="为已获授权的教材、课堂字幕或索引单独生成本地资料包。")
    course.add_argument("--textbook", action="store_true", help="教材原版 PDF 和分页识别文本")
    course.add_argument("--mooc-transcripts", action="store_true", help="27 份带时间戳的原课程字幕")
    course.add_argument("--index", action="store_true", help="已核验的 v2 教材 Chroma 索引")
    course.add_argument("--review-index", action="store_true", help="私有课程盘上的录像复习时间索引")
    args = parser.parse_args()
    try:
        if args.command == "models":
            path = build_models(ROOT)
        else:
            path = build(ROOT, materials=args.command == "materials", textbook=getattr(args, "textbook", False),
                         transcripts=getattr(args, "mooc_transcripts", False), index=getattr(args, "index", False),
                         review_index=getattr(args, "review_index", False))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(path)


if __name__ == "__main__":
    main()
