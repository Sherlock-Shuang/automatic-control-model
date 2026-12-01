from pathlib import Path
import hashlib
import json
import os
import stat
import tarfile
from types import SimpleNamespace

import pytest

from deploy.sandbox import pack_course as pack
from deploy.sandbox import seed_course as seed


def write(root, relative, contents=b"source"):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return path


def make_code(root):
    for name in pack.CODE_FILES:
        write(root, name, b"#!/bin/bash\r\nexit 0\r\n" if name.endswith(".sh") else b"source")


def test_code_is_reproducible_and_excludes_unknown_files_and_materials(tmp_path):
    make_code(tmp_path)
    unlisted = (
        ".env", ".streamlit/secrets.toml", "backend/services/local_credentials.py",
        "backend/services/data/another.json", "backend/services/data/nyquist_review.json",
        "output/" + pack.REVIEW_FILE, "frontend/course_clip_component/debug.html",
        "output/course-chat/session.sqlite3", "output/reports/grades.json", "model.pt",
        "output/" + pack.BOOK_FILES[0], "output/" + next(pack.mooc_transcripts()),
    )
    for name in unlisted:
        write(tmp_path, name, b"private-data")
    path = pack.build(tmp_path)
    assert path == tmp_path / pack.CODE_ARCHIVE
    first = path.read_bytes()
    with tarfile.open(path) as archive:
        assert set(archive.getnames()) == set(pack.CODE_FILES)
        assert not (set(unlisted) & set(archive.getnames()))
        assert all(m.isfile() and m.mtime == 0 and not m.uname for m in archive.getmembers())
        assert archive.getmember("deploy/sandbox/start.sh").mode == 0o755
        assert archive.extractfile("deploy/sandbox/start.sh").read() == b"#!/bin/bash\nexit 0\n"
    assert pack.build(tmp_path).read_bytes() == first
    assert not (tmp_path / pack.MATERIALS_ARCHIVE).exists()


@pytest.mark.parametrize("textbook, transcripts", [(True, False), (False, True), (True, True)])
def test_optional_materials_follow_exact_manifest_and_volume_layout(tmp_path, textbook, transcripts):
    names = [*pack.BOOK_FILES, *pack.mooc_transcripts()]
    assert len(set(names)) == 29
    for name in names:
        write(tmp_path / "output", name)
    for name in ("course-transcripts/student.md", "course-transcripts/lecture__asr_00.json",
                 "course-materials/library.sqlite3", "course-chat/messages.db"):
        write(tmp_path / "output", name)
    path = pack.build(tmp_path, materials=True, textbook=textbook, transcripts=transcripts)
    assert path == tmp_path / pack.MATERIALS_ARCHIVE
    assert not path.is_relative_to(tmp_path / "deploy/vercel")
    with tarfile.open(path) as archive:
        expected = set(pack.BOOK_FILES if textbook else ()) | set(pack.mooc_transcripts() if transcripts else ())
        assert set(archive.getnames()) == expected
    assert not (tmp_path / pack.CODE_ARCHIVE).exists()


def test_missing_input_keeps_previous_bundle(tmp_path):
    make_code(tmp_path)
    archive = pack.build(tmp_path)
    previous = archive.read_bytes()
    (tmp_path / ".streamlit/config.toml").unlink()
    with pytest.raises(FileNotFoundError):
        pack.build(tmp_path)
    assert archive.read_bytes() == previous


def test_reviewed_index_drops_desktop_paths_and_unlisted_files(tmp_path, monkeypatch):
    index = tmp_path / "output/course-knowledge-base-v2"
    key = "chroma.sqlite3"
    write(index, key)
    write(index, "source_documents.jsonl", b"private source export")
    write(index, "chroma.sqlite3-journal", b"unfinished")
    approved = dict(status="complete", chunk_count=16842, collection_name="langchain",
                    embedding_model=pack.MODEL_ID)
    write(index, "rebuild_manifest.json", json.dumps({**approved, "source_sqlite": "/personal/folder"}).encode())
    monkeypatch.setattr(pack, "INDEX_FILES", {key: hashlib.sha256(b"source").hexdigest()})
    archive = pack.build(tmp_path, materials=True, index=True)
    with tarfile.open(archive) as bundled:
        assert set(bundled.getnames()) == {"course-knowledge-base/" + key, "course-knowledge-base/rebuild_manifest.json"}
        assert json.load(bundled.extractfile("course-knowledge-base/rebuild_manifest.json")) == approved
    write(index, key, b"stale index or new records")
    with pytest.raises(ValueError, match="核验版本"):
        pack.build(tmp_path, materials=True, index=True)


def test_models_take_only_named_files_from_exact_cached_revision(tmp_path, monkeypatch):
    fixture_root = Path("\\\\?\\" + str(tmp_path)) if os.name == "nt" else tmp_path
    cache = fixture_root / "user/.cache"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: cache.parent))
    model_cache = cache / "huggingface/hub" / pack.BGE_CACHE
    snapshot = model_cache / "snapshots" / pack.BGE_REVISION
    for name in pack.BGE_FILES:
        write(snapshot, name)
    write(snapshot, "training-data.json")
    write(cache, "huggingface/token")
    write(cache, "whisper/base.pt")
    monkeypatch.setattr(pack, "BGE_WEIGHTS_SHA", hashlib.sha256(b"source").hexdigest())
    monkeypatch.setattr(pack, "WHISPER_BASE_SHA", hashlib.sha256(b"source").hexdigest())
    path = pack.build_models(tmp_path)
    assert path == tmp_path / pack.MODELS_ARCHIVE
    with tarfile.open(path) as bundle:
        prefix = "models/embedding/" + pack.BGE_CACHE
        assert set(bundle.getnames()) == {prefix + "/refs/main", "models/whisper/base.pt",
                *(f"{prefix}/snapshots/{pack.BGE_REVISION}/{name}" for name in pack.BGE_FILES)}
        assert bundle.extractfile(prefix + "/refs/main").read().decode() == pack.BGE_REVISION
    write(cache, "whisper/base.pt", b"changed")
    with pytest.raises(ValueError, match="核验版本"):
        pack.build_models(tmp_path)


def test_materials_need_explicit_selection(tmp_path):
    with pytest.raises(ValueError):
        pack.build(tmp_path, materials=True)
    with pytest.raises(ValueError):
        pack.build(tmp_path, textbook=True)


def test_review_times_are_an_opt_in_material_and_never_code(tmp_path):
    write(tmp_path, "output/" + pack.REVIEW_FILE, b"private time ranges")
    with pytest.raises(ValueError):
        pack.build(tmp_path, review_index=True)
    path = pack.build(tmp_path, materials=True, review_index=True)
    with tarfile.open(path) as archive:
        assert archive.getnames() == [pack.REVIEW_FILE]
        assert archive.extractfile(pack.REVIEW_FILE).read() == b"private time ranges"


def test_reject_directories_in_place_of_course_files(tmp_path):
    for name in pack.BOOK_FILES:
        (tmp_path / "output" / name).mkdir(parents=True)
    with pytest.raises(ValueError, match="普通文件"):
        pack.build(tmp_path, materials=True, textbook=True)


def test_partial_transfer_cannot_replace_or_install_an_unverified_archive(tmp_path):
    archive = seed.ARCHIVES[0]
    expected = hashlib.sha256(b"part one, part two").hexdigest()
    previous = write(tmp_path, archive, b"previous transfer")
    write(tmp_path, archive + ".part-0000", b"part one, ")
    write(tmp_path, archive + ".part-0002", b"wrong sequence")
    with pytest.raises(ValueError, match="Incomplete"):
        seed.checked_archive(tmp_path, archive, expected)
    (tmp_path / (archive + ".part-0002")).unlink()
    with pytest.raises(ValueError, match="checksum"):
        seed.checked_archive(tmp_path, archive, expected)
    assert previous.read_bytes() == b"previous transfer"
    write(tmp_path, archive + ".part-0001", b"part two")
    seed.checked_archive(tmp_path, archive, expected)
    assert previous.read_bytes() == b"part one, part two"


@pytest.mark.parametrize("mode, attributes", [
    (stat.S_IFLNK, 0), (stat.S_IFDIR, stat.FILE_ATTRIBUTE_REPARSE_POINT),
])
def test_reject_linked_source_directory(tmp_path, monkeypatch, mode, attributes):
    course_dir = tmp_path / "output" / "course-transcripts"
    course_dir.mkdir(parents=True)
    lstat = Path.lstat
    def read_attributes(path):
        if path == course_dir:
            return SimpleNamespace(st_mode=mode, st_file_attributes=attributes)
        return lstat(path)
    monkeypatch.setattr(Path, "lstat", read_attributes)
    with pytest.raises(ValueError, match="链接"):
        pack.build(tmp_path, materials=True, transcripts=True)
    assert not (tmp_path / pack.MATERIALS_ARCHIVE).exists()
