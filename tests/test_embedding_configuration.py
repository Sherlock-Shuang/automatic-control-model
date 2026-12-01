"""Queries must not start unplanned embedding downloads."""
import json
import os
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pytest
from backend.services import local_db
from backend.services import storage_paths


def test_cached_model_is_default(monkeypatch):
    monkeypatch.delenv("EMBEDDING_LOCAL_FILES_ONLY", raising=False)
    assert local_db._embedding_model_options() == {"local_files_only": True}


@pytest.mark.parametrize("configured,expected", [("true", True), (" 1 ", True), ("false", False), ("0", False)])
def test_explicit_download_setting(monkeypatch, configured, expected):
    monkeypatch.setenv("EMBEDDING_LOCAL_FILES_ONLY", configured)
    assert local_db._embedding_model_options() == {"local_files_only": expected}


def test_invalid_setting_does_not_silently_enable_download(monkeypatch):
    monkeypatch.setenv("EMBEDDING_LOCAL_FILES_ONLY", "maybe")
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="必须"):
        local_db._embedding_model_options()


@pytest.fixture
def rebuilt_database(tmp_path, monkeypatch):
    """Two collections ensure validation counts only the configured course."""
    connection = sqlite3.connect(tmp_path / "chroma.sqlite3")
    try:
        connection.executescript(
            "CREATE TABLE collections(id TEXT, name TEXT);"
            "CREATE TABLE segments(id TEXT, collection TEXT);"
            "CREATE TABLE embeddings(segment_id TEXT);"
            "INSERT INTO collections VALUES ('course', 'test-course'), ('other', 'other-course');"
            "INSERT INTO segments VALUES ('course-segment', 'course'), ('other-segment', 'other');"
            "INSERT INTO embeddings VALUES ('course-segment'), ('course-segment'), ('other-segment');"
        )
        connection.commit()
    finally:
        connection.close()
    monkeypatch.setattr(local_db, "DB_PATH", str(tmp_path))
    monkeypatch.setattr(local_db, "COLLECTION_NAME", "test-course")
    monkeypatch.setenv("EMBEDDING_MODEL", "offline/test-embedding")
    manifest = {
        "status": "complete",
        "collection_name": "test-course",
        "embedding_model": "offline/test-embedding",
        "chunk_count": 2,
    }
    return tmp_path, manifest


def write_manifest(directory, manifest):
    (directory / "rebuild_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8",
    )


def test_complete_rebuild_counts_only_selected_collection(rebuilt_database):
    directory, manifest = rebuilt_database
    write_manifest(directory, manifest)
    local_db._validate_existing_database()


def test_legacy_nonempty_database_without_manifest_is_accepted(rebuilt_database):
    directory, _ = rebuilt_database
    assert not (directory / "rebuild_manifest.json").exists()
    local_db._validate_existing_database()
    assert not (directory / "rebuild_manifest.json").exists()


@pytest.mark.parametrize("status", ["building", "failed", "pending", "", None])
def test_incomplete_rebuild_is_rejected_even_when_rows_exist(rebuilt_database, status):
    directory, manifest = rebuilt_database
    manifest["status"] = status
    write_manifest(directory, manifest)
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="尚未完成或模型配置不匹配"):
        local_db._validate_existing_database()


@pytest.mark.parametrize("field,value", [
    ("collection_name", "other-course"),
    ("embedding_model", "offline/different-embedding"),
])
def test_rebuild_manifest_must_match_active_collection_and_model(rebuilt_database, field, value):
    directory, manifest = rebuilt_database
    manifest[field] = value
    write_manifest(directory, manifest)
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="配置不匹配"):
        local_db._validate_existing_database()


@pytest.mark.parametrize("missing", ["status", "collection_name", "embedding_model", "chunk_count"])
def test_missing_completion_metadata_is_rejected(rebuilt_database, missing):
    directory, manifest = rebuilt_database
    manifest.pop(missing)
    write_manifest(directory, manifest)
    with pytest.raises(local_db.KnowledgeBaseUnavailable):
        local_db._validate_existing_database()


@pytest.mark.parametrize("raw", ['{"status":', "null", "[]", '"not a manifest"'])
def test_corrupt_manifest_is_rejected_without_falling_back_to_legacy_mode(rebuilt_database, raw):
    directory, _ = rebuilt_database
    (directory / "rebuild_manifest.json").write_text(raw, encoding="utf-8")
    with pytest.raises(local_db.KnowledgeBaseUnavailable):
        local_db._validate_existing_database()


@pytest.mark.parametrize("invalid_count", [2.0, True, False, 0, -1, "2", None])
def test_manifest_chunk_count_must_be_a_positive_strict_integer(rebuilt_database, invalid_count):
    directory, manifest = rebuilt_database
    manifest["chunk_count"] = invalid_count
    write_manifest(directory, manifest)
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="尚未完成或模型配置不匹配"):
        local_db._validate_existing_database()


@pytest.mark.parametrize("recorded_count", [1, 3])
def test_recorded_chunk_count_must_match_actual_course_rows(rebuilt_database, recorded_count):
    directory, manifest = rebuilt_database
    manifest["chunk_count"] = recorded_count
    write_manifest(directory, manifest)
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="条目数与完成记录不符"):
        local_db._validate_existing_database()


def test_rows_lost_after_successful_rebuild_are_detected(rebuilt_database):
    directory, manifest = rebuilt_database
    write_manifest(directory, manifest)
    local_db._validate_existing_database()
    connection = sqlite3.connect(directory / "chroma.sqlite3")
    try:
        connection.execute("DELETE FROM embeddings WHERE rowid = 1")
        connection.commit()
    finally:
        connection.close()
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="条目数与完成记录不符"):
        local_db._validate_existing_database()


def test_corrupt_sqlite_cannot_be_approved_by_complete_manifest(rebuilt_database):
    directory, manifest = rebuilt_database
    write_manifest(directory, manifest)
    (directory / "chroma.sqlite3").write_bytes(b"not a SQLite database")
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="无法读取或版本不兼容"):
        local_db._validate_existing_database()


def test_default_embedding_model_can_match_manifest(rebuilt_database, monkeypatch):
    directory, manifest = rebuilt_database
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    manifest["embedding_model"] = "BAAI/bge-small-zh-v1.5"
    write_manifest(directory, manifest)
    local_db._validate_existing_database()


def test_windows_unicode_root_uses_ascii_relative_path_without_changing_cwd(tmp_path, monkeypatch):
    project = tmp_path / "中文项目"
    project.mkdir()
    monkeypatch.chdir(project)
    target = project / "output" / "textbook_index"
    previous = Path.cwd()
    monkeypatch.setattr(os, "chdir", lambda *_: pytest.fail("Storage access must never change cwd"))
    result = storage_paths.storage_access_path(target, platform="win32")
    assert result == str(Path("output") / "textbook_index")
    assert result.isascii()
    assert Path(result).resolve() == target.resolve()
    assert Path.cwd() == previous
    assert not target.exists()


def test_relative_input_keeps_its_resolved_target(tmp_path, monkeypatch):
    project = tmp_path / "中文项目"
    project.mkdir()
    monkeypatch.chdir(project)
    result = storage_paths.storage_access_path(Path("output") / ".." / "chroma_db", platform="win32")
    assert result == "chroma_db"
    assert Path(result).resolve() == (project / "chroma_db").resolve()


def test_windows_ascii_absolute_path_is_left_absolute():
    target = Path("D:/ascii-storage/textbook") if os.name == "nt" else Path("/ascii-storage/textbook")
    expected = str(target.resolve())
    assert expected.isascii()
    assert storage_paths.storage_access_path(target, platform="win32") == expected


def test_non_windows_unicode_path_stays_absolute(tmp_path):
    target = tmp_path / "中文项目" / "chroma_db"
    assert storage_paths.storage_access_path(target, platform="linux") == str(target.resolve())


def test_unicode_relative_directory_is_rejected_instead_of_silently_relocated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "中文数据库"
    with pytest.raises(storage_paths.StoragePathError, match="项目根目录.*纯英文存储路径"):
        storage_paths.storage_access_path(target, platform="win32")
    assert not target.exists()


def test_cross_drive_relative_path_failure_is_actionable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def different_drives(*args, **kwargs):
        raise ValueError("path is on a different drive")

    monkeypatch.setattr(storage_paths.os.path, "relpath", different_drives)
    with pytest.raises(storage_paths.StoragePathError, match="项目根目录.*纯英文存储路径"):
        storage_paths.storage_access_path(tmp_path / "中文索引", platform="win32")


@pytest.mark.skipif(os.name != "nt", reason="Real drive-letter resolution requires Windows")
def test_real_windows_cross_drive_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    other_drive = "D:" if tmp_path.drive.upper() != "D:" else "C:"
    with pytest.raises(storage_paths.StoragePathError, match="项目根目录.*纯英文存储路径"):
        storage_paths.storage_access_path(other_drive + "\\中文项目\\chroma_db", platform="win32")


def test_relative_conversion_cannot_silently_choose_another_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(storage_paths.os.path, "relpath", lambda *args, **kwargs: "wrong-target")
    with pytest.raises(storage_paths.StoragePathError):
        storage_paths.storage_access_path(tmp_path / "中文项目" / "chroma_db", platform="win32")
    assert not (tmp_path / "wrong-target").exists()


def test_local_db_only_passes_access_path_to_chroma(monkeypatch):
    original_database_path = local_db.DB_PATH
    validated = []
    captured = {}
    monkeypatch.setattr(local_db, "_vectorstore", None)
    monkeypatch.setattr(local_db, "_validate_existing_database", lambda: validated.append(local_db.DB_PATH))

    def access_path(path):
        assert path == original_database_path
        return "output/textbook_index"

    class FakeChroma:
        def __init__(self, *, persist_directory, collection_name, embedding_function, create_collection_if_not_exists=True):
            captured.update(path=persist_directory, create=create_collection_if_not_exists)

    monkeypatch.setattr(local_db, "storage_access_path", access_path)
    monkeypatch.setitem(sys.modules, "langchain_chroma", SimpleNamespace(Chroma=FakeChroma))
    monkeypatch.setitem(sys.modules, "langchain_huggingface", SimpleNamespace(HuggingFaceEmbeddings=lambda **kwargs: object()))
    local_db.get_vectorstore()
    assert local_db.DB_PATH == original_database_path
    assert validated == [original_database_path]
    assert captured == {"path": "output/textbook_index", "create": False}


def test_local_db_preserves_actionable_storage_path_error(monkeypatch):
    monkeypatch.setattr(local_db, "_vectorstore", None)
    monkeypatch.setattr(local_db, "_validate_existing_database", lambda: None)

    def bad_path(path):
        raise storage_paths.StoragePathError("请从项目根目录运行，或使用纯英文存储路径。")

    monkeypatch.setattr(local_db, "storage_access_path", bad_path)
    with pytest.raises(local_db.KnowledgeBaseUnavailable, match="项目根目录.*纯英文存储路径"):
        local_db.get_vectorstore()


def test_textbook_search_filters_generated_images_and_preserves_legacy_text(monkeypatch):
    calls = []
    original_metadata = {"Chapter": "第七章", "page": 42}

    def search(query, **kwargs):
        calls.append((query, kwargs))
        return [
            SimpleNamespace(page_content="教材原文公式", metadata=original_metadata),
            SimpleNamespace(page_content="错误的 AI 图像说明", metadata={"source_type": "image", "image_path": "figure.jpg"}),
        ]

    monkeypatch.setattr(local_db, "get_vectorstore", lambda: SimpleNamespace(similarity_search=search))
    result = local_db.similarity_search("稳定性", top_k=2)
    assert calls == [("稳定性", {"k": 2, "filter": {"source_type": {"$ne": "image"}}})]
    assert result == [{"content": "教材原文公式", "metadata": original_metadata}]
    assert result[0]["metadata"] is not original_metadata


def test_image_only_search_results_are_not_returned_as_textbook_evidence(monkeypatch):
    store = SimpleNamespace(similarity_search=lambda *args, **kwargs: [
        SimpleNamespace(page_content="错误的 AI 图像说明", metadata={"source_type": "image"}),
    ])
    monkeypatch.setattr(local_db, "get_vectorstore", lambda: store)
    assert local_db.similarity_search("稳定性") == []
