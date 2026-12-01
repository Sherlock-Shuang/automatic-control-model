import json
from pathlib import Path
import sqlite3
import subprocess
from types import SimpleNamespace

import pytest

from scripts import rebuild_knowledge_base as rebuild


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    database = folder / "chroma.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.executescript("""
            CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT);
            CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT);
            CREATE TABLE embeddings (id INTEGER PRIMARY KEY, embedding_id TEXT, segment_id TEXT);
            CREATE TABLE embedding_metadata (
                id INTEGER, key TEXT, string_value TEXT, int_value INTEGER,
                float_value REAL, bool_value INTEGER, PRIMARY KEY (id, key)
            );
            INSERT INTO collections VALUES ('course', 'langchain');
            INSERT INTO collections VALUES ('other', 'unrelated');
            INSERT INTO segments VALUES ('metadata', 'course');
            INSERT INTO segments VALUES ('other-metadata', 'other');
            INSERT INTO embeddings VALUES (1, 'document-1', 'metadata');
            INSERT INTO embeddings VALUES (2, 'document-2', 'metadata');
            INSERT INTO embeddings VALUES (3, 'ignored-other-course', 'other-metadata');
        """)
        values = [
            (1, "chroma:document", "  数学原文：G(s)=1/[s(s+1)]。\n第二行  ", None, None, None),
            (1, "Chapter", "第三章", None, None, None),
            (1, "page", None, 3, None, None),
            (1, "weight", None, None, 0.5, None),
            (1, "verified", None, None, None, 1),
            (2, "chroma:document", "图片描述：ζ=0.5，ω_n=2。", None, None, None),
            (2, "chapter", "第六章", None, None, None),
            (2, "image_path", "output/images/example.jpg", None, None, None),
            (2, "source_type", "image", None, None, None),
            (3, "chroma:document", "unrelated", None, None, None),
        ]
        connection.executemany("INSERT INTO embedding_metadata VALUES (?, ?, ?, ?, ?, ?)", values)
    return database


def mutate(database, statement, parameters=()):
    with sqlite3.connect(database) as connection:
        connection.execute(statement, parameters)


def test_extract_all_documents_and_exact_typed_metadata_readonly(source):
    digest = rebuild.sha256_file(source)
    documents = rebuild.read_source_documents(source)
    assert [d.document_id for d in documents] == ["document-1", "document-2"]
    assert documents[0].text == "  数学原文：G(s)=1/[s(s+1)]。\n第二行  "
    assert documents[0].metadata == {"Chapter": "第三章", "page": 3, "weight": 0.5, "verified": True}
    assert type(documents[0].metadata["verified"]) is bool
    assert type(documents[0].metadata["page"]) is int
    assert documents[1].metadata["image_path"] == "output/images/example.jpg"
    assert rebuild.sha256_file(source) == digest


@pytest.mark.parametrize("statement", [
    "DELETE FROM embedding_metadata WHERE id=1 AND key='chroma:document'",
    "UPDATE embedding_metadata SET string_value='' WHERE id=1 AND key='chroma:document'",
    "UPDATE embedding_metadata SET string_value=NULL,int_value=3 WHERE id=1 AND key='chroma:document'",
    "UPDATE embeddings SET embedding_id=NULL WHERE id=1",
    "UPDATE embeddings SET embedding_id='document-1' WHERE id=2",
    "UPDATE embedding_metadata SET int_value=7 WHERE id=1 AND key='Chapter'",
    "UPDATE embedding_metadata SET bool_value=2 WHERE id=1 AND key='verified'",
    "UPDATE embedding_metadata SET string_value=NULL WHERE id=1 AND key='Chapter'",
    "UPDATE embedding_metadata SET key='source_document_id' WHERE id=1 AND key='Chapter'",
    "DELETE FROM embeddings WHERE segment_id='metadata'",
    "INSERT INTO collections VALUES ('duplicate', 'langchain')",
    "ALTER TABLE embedding_metadata ADD COLUMN unsupported_value TEXT",
])
def test_malformed_source_is_not_silently_discarded(source, statement):
    mutate(source, statement)
    with pytest.raises(rebuild.RebuildError):
        rebuild.read_source_documents(source)


def test_paths_protect_original_and_existing_results(source, tmp_path):
    for destination in (source.parent, source.parent / "nested", tmp_path, source):
        with pytest.raises(rebuild.RebuildError):
            rebuild.validate_paths(source, destination)
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(rebuild.RebuildError):
        rebuild.validate_paths(source, occupied)
    assert (occupied / "keep.txt").read_text(encoding="utf-8") == "keep"
    destination = tmp_path / "new"
    assert rebuild.validate_paths(source.parent, destination) == (source.resolve(), destination.resolve())
    assert not destination.exists()


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_invalid_split_configuration(size, overlap):
    with pytest.raises(rebuild.RebuildError):
        rebuild.split_documents([rebuild.SourceDocument("x", "text", {})], size, overlap)


def test_chunks_preserve_exact_characters_coverage_and_math(source):
    documents = rebuild.read_source_documents(source)
    chunks = rebuild.split_documents(documents, chunk_size=12, overlap=3)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for document in documents:
        matching = [c for c in chunks if c.metadata["source_document_id"] == document.document_id]
        positions = set()
        for index, chunk in enumerate(matching):
            start, end = chunk.metadata["char_start"], chunk.metadata["char_end"]
            assert chunk.text == document.text[start:end]
            assert chunk.metadata["chunk_index"] == index
            assert all(chunk.metadata[key] == value for key, value in document.metadata.items())
            assert len(chunk.text) <= 12
            positions.update(range(start, end))
        assert positions == set(range(len(document.text)))


def test_token_count_includes_special_tokens_and_forces_shorter_exact_slices():
    document = rebuild.SourceDocument("dense", "变量X" * 20, {})
    token_count = lambda text: len(text) * 3 + 2
    chunks = rebuild.split_documents([document], 45, 7, token_count, 32)
    assert len(chunks) > 2
    assert all(token_count(c.text) <= 32 for c in chunks)
    covered = set()
    for chunk in chunks:
        start, end = chunk.metadata["char_start"], chunk.metadata["char_end"]
        assert chunk.text == document.text[start:end]
        covered.update(range(start, end))
    assert covered == set(range(len(document.text)))
    with pytest.raises(rebuild.RebuildError, match="one source character"):
        rebuild.split_documents([document], 45, 7, token_count, 3)


class FakeEncoder:
    max_tokens = 512
    dimension = 2

    def __init__(self, model_name):
        self.model_name = model_name

    def token_count(self, text):
        return len(text) + 2

    def encode(self, texts):
        return [[float(len(text)), 1.0] for text in texts]


class FakeCollection:
    def __init__(self):
        self.rows = {}

    def add(self, ids, embeddings, documents, metadatas):
        for id_, embedding, text, metadata in zip(ids, embeddings, documents, metadatas):
            assert id_ not in self.rows
            self.rows[id_] = (text, metadata)

    def count(self):
        return len(self.rows)

    def get(self, ids, include):
        return {"ids": ids, "documents": [self.rows[id_][0] for id_ in ids],
                "metadatas": [self.rows[id_][1] for id_ in ids]}

    def query(self, query_embeddings, n_results, include):
        return {"ids": [list(self.rows)[:n_results]], "distances": [[0.0] * n_results]}


def test_dry_run_has_no_model_import_or_destination_writes(source, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rebuild, "LocalEncoder", lambda _: pytest.fail("Dry run must not load a model"))
    destination = tmp_path / "new-index"
    assert rebuild.main(["--source", str(source.parent), "--destination", str(destination)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source_document_count"] == 2
    assert result["token_validation"] == "not_performed"
    assert not destination.exists()


def test_full_local_build_preserves_documents_metadata_and_verifies_storage(source, tmp_path, monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(rebuild, "LocalEncoder", FakeEncoder)
    monkeypatch.setattr(rebuild, "create_collection", lambda _: collection)
    checks = []

    def independent_check(destination, ids, vector):
        checks.append((destination, ids, vector))
        return {"verified": True, "count": len(ids)}

    monkeypatch.setattr(rebuild, "verify_persisted_index", independent_check)
    destination = tmp_path / "new-index"
    before = rebuild.sha256_file(source)
    args = ["--source", str(source), "--destination", str(destination), "--run", "--chunk-size", "20", "--overlap", "5"]
    assert rebuild.main(args) == 0
    manifest = json.loads((destination / "rebuild_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["source_document_count"] == 2
    assert manifest["chunk_count"] == collection.count() > 2
    assert len(manifest["rebuild_script_sha256"]) == 64
    assert manifest["smoke_test"]["ids"]
    assert manifest["independent_process_check"]["verified"]
    assert len(checks) == 1 and len(checks[0][1]) == collection.count()
    originals = [json.loads(line) for line in (destination / "source_documents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert originals[0]["text"] == rebuild.read_source_documents(source)[0].text
    assert originals[0]["metadata"]["verified"] is True
    assert rebuild.sha256_file(source) == before
    assert rebuild.main(args) == 1  # Never overwrite a completed index.


@pytest.mark.parametrize("problem", ["count", "content", "smoke", "vector", "reopen"])
def test_failed_build_never_claims_success(source, tmp_path, monkeypatch, problem):
    collection = FakeCollection()
    encoder = FakeEncoder("test")
    monkeypatch.setattr(rebuild, "LocalEncoder", lambda _: encoder)
    monkeypatch.setattr(rebuild, "create_collection", lambda _: collection)
    if problem == "count":
        monkeypatch.setattr(collection, "count", lambda: 0)
    elif problem == "content":
        monkeypatch.setattr(collection, "get", lambda **kwargs: {"ids": [], "documents": [], "metadatas": []})
    elif problem == "smoke":
        monkeypatch.setattr(collection, "query", lambda **kwargs: {"ids": [[]]})
    elif problem == "vector":
        monkeypatch.setattr(encoder, "encode", lambda texts: [[float("nan"), 1.0] for _ in texts])
    else:
        def failed_reopen(*args):
            raise rebuild.RebuildError("Independent reopen failed")
        monkeypatch.setattr(rebuild, "verify_persisted_index", failed_reopen)
    destination = tmp_path / "failed-index"
    assert rebuild.main(["--source", str(source), "--destination", str(destination), "--run"]) == 1
    assert json.loads((destination / "rebuild_manifest.json").read_text(encoding="utf-8"))["status"] == "failed"


def test_offline_mode_overrides_download_flags(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.setenv("EMBEDDING_LOCAL_FILES_ONLY", "false")
    rebuild.force_offline()
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["EMBEDDING_LOCAL_FILES_ONLY"] == "true"


@pytest.fixture
def persisted_index(tmp_path):
    destination = tmp_path / "persisted"
    destination.mkdir()
    with sqlite3.connect(destination / "chroma.sqlite3") as connection:
        connection.executescript("""
            CREATE TABLE collections (id TEXT, name TEXT);
            CREATE TABLE segments (id TEXT, type TEXT, collection TEXT);
            INSERT INTO collections VALUES ('course', 'langchain');
            INSERT INTO segments VALUES ('vector', 'urn:chroma:segment/vector/hnsw-local-persisted', 'course');
        """)
    folder = destination / "vector"
    folder.mkdir()
    for name in ("header.bin", "data_level0.bin", "length.bin", "link_lists.bin"):
        (folder / name).write_bytes(b"test-placeholder")
    return destination


def test_reopen_uses_independent_python_and_supplied_vector_without_loading_a_model(persisted_index, monkeypatch):
    from backend.services import storage_paths

    monkeypatch.setattr(storage_paths, "storage_access_path", lambda _: "ascii/access/path")
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps({"count": 2, "ids": ["first"], "distances": [0.2]}))

    monkeypatch.setattr(rebuild.subprocess, "run", run)
    result = rebuild.verify_persisted_index(persisted_index, {"first", "second"}, [0.1, 0.2])
    assert result["verified"]
    command, kwargs = calls[0]
    assert command[0] == rebuild.sys.executable
    assert command[1] == "-c"
    assert "SentenceTransformer" not in command[2]
    assert "embedding_function=None" in command[2]
    assert "query_embeddings" in command[2]
    assert "HF_HUB_OFFLINE" in command[2]
    assert kwargs["shell"] is False
    assert json.loads(kwargs["input"]) == {"path": "ascii/access/path", "collection": "langchain",
                                            "expected_count": 2, "query_vector": [0.1, 0.2]}


def test_missing_binary_fails_before_subprocess(persisted_index, monkeypatch):
    (persisted_index / "vector" / "header.bin").unlink()
    monkeypatch.setattr(rebuild.subprocess, "run", lambda *args, **kwargs: pytest.fail("Missing files must fail first"))
    with pytest.raises(rebuild.RebuildError, match="binary files are missing"):
        rebuild.verify_persisted_index(persisted_index, {"first"}, [0.1, 0.2])


@pytest.mark.parametrize("result", [
    SimpleNamespace(returncode=1, stdout='{"error_type":"InternalError"}'),
    SimpleNamespace(returncode=0, stdout='{"count":0,"ids":["first"]}'),
    SimpleNamespace(returncode=0, stdout='{"count":1,"ids":[]}'),
    SimpleNamespace(returncode=0, stdout='{"count":1,"ids":["unknown"]}'),
    SimpleNamespace(returncode=0, stdout='not JSON'),
])
def test_failed_independent_verification_is_rejected(persisted_index, monkeypatch, result):
    from backend.services import storage_paths

    monkeypatch.setattr(storage_paths, "storage_access_path", lambda _: "ascii/access/path")
    monkeypatch.setattr(rebuild.subprocess, "run", lambda *args, **kwargs: result)
    with pytest.raises(rebuild.RebuildError):
        rebuild.verify_persisted_index(persisted_index, {"first"}, [0.1, 0.2])


def test_independent_reopen_timeout_is_rejected(persisted_index, monkeypatch):
    from backend.services import storage_paths

    monkeypatch.setattr(storage_paths, "storage_access_path", lambda _: "ascii/access/path")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("python", 60)

    monkeypatch.setattr(rebuild.subprocess, "run", timeout)
    with pytest.raises(rebuild.RebuildError, match="timed out"):
        rebuild.verify_persisted_index(persisted_index, {"first"}, [0.1, 0.2])


def test_collection_creation_preserves_access_path(persisted_index, monkeypatch):
    from backend.services import storage_paths
    import chromadb

    monkeypatch.setattr(storage_paths, "storage_access_path", lambda _: "ascii/access/path")
    arguments = {}

    def client(**kwargs):
        arguments.update(kwargs)
        return SimpleNamespace(create_collection=lambda **options: options)

    monkeypatch.setattr(chromadb, "PersistentClient", client)
    options = rebuild.create_collection(persisted_index)
    assert arguments["path"] == "ascii/access/path"
    assert options == {"name": "langchain", "embedding_function": None}
