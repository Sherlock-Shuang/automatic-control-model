"""Offline checks for diagnostics and startup ownership; never launch a service."""

import hashlib
import builtins
import json
from pathlib import Path
import shutil
import sqlite3
import socket
import subprocess

import pytest

from scripts import check_runtime as runtime


@pytest.fixture(autouse=True)
def restore_offline_flags(monkeypatch):
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "EMBEDDING_LOCAL_FILES_ONLY", "ANONYMIZED_TELEMETRY"):
        monkeypatch.setenv(key, runtime.os.environ.get(key, ""))


def make_database(directory, *, entries=2):
    directory.mkdir()
    database = directory / "chroma.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.executescript(
            "CREATE TABLE collections (id TEXT, name TEXT);"
            "CREATE TABLE segments (id TEXT, collection TEXT);"
            "CREATE TABLE embeddings (segment_id TEXT);"
            "INSERT INTO collections VALUES ('course', 'langchain');"
            "INSERT INTO segments VALUES ('text', 'course');"
        )
        connection.executemany("INSERT INTO embeddings VALUES (?)", [("text",)] * entries)
    return database


def test_database_check_reads_existing_collection_without_writing(tmp_path):
    database = make_database(tmp_path / "index")
    before = hashlib.sha256(database.read_bytes()).hexdigest()
    before_mtime = database.stat().st_mtime_ns
    assert runtime.database_count(database.parent, "langchain") == 2
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before
    assert database.stat().st_mtime_ns == before_mtime
    assert sorted(item.name for item in database.parent.iterdir()) == ["chroma.sqlite3"]


def test_missing_index_is_never_created(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        runtime.database_count(missing, "langchain")
    assert not missing.exists()


@pytest.mark.parametrize("entries,collection", [(0, "langchain"), (2, "wrong-course")])
def test_empty_or_wrong_collection_fails(tmp_path, entries, collection):
    database = make_database(tmp_path / "index", entries=entries)
    with pytest.raises(ValueError):
        runtime.database_count(database.parent, collection)


@pytest.mark.parametrize("status,expected", [("failed", False), ("building", False), ("complete", True)])
def test_runtime_database_check_respects_rebuild_status_without_models_or_network(
    tmp_path, monkeypatch, capsys, status, expected,
):
    from backend.services import local_db

    database = make_database(tmp_path / "index")
    manifest = database.parent / "rebuild_manifest.json"
    manifest.write_text(json.dumps({
        "status": status, "collection_name": "langchain",
        "embedding_model": "offline/test-model", "chunk_count": 2,
    }), encoding="utf-8")
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (database, manifest)}
    monkeypatch.setattr(local_db, "DB_PATH", str(database.parent))
    monkeypatch.setattr(local_db, "COLLECTION_NAME", "langchain")
    monkeypatch.setenv("EMBEDDING_MODEL", "offline/test-model")

    original_import = builtins.__import__

    def local_imports_only(name, *args, **kwargs):
        if name.split(".")[0] in {
            "langchain_chroma", "langchain_huggingface", "sentence_transformers", "transformers", "torch",
        }:
            pytest.fail("Read-only database validation must not import embedding/model libraries")
        return original_import(name, *args, **kwargs)

    def no_network(*args, **kwargs):
        pytest.fail("Read-only database validation must not make network requests")

    monkeypatch.setattr(builtins, "__import__", local_imports_only)
    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(local_db, "get_vectorstore", no_network)
    count_calls = []
    original_count = runtime.database_count

    def observed_count(*args, **kwargs):
        count_calls.append(True)
        return original_count(*args, **kwargs)

    monkeypatch.setattr(runtime, "database_count", observed_count)
    assert runtime.check_database() is expected
    output = capsys.readouterr().out
    if expected:
        assert "[通过]" in output and "2 条记录" in output
        assert len(count_calls) == 1
    else:
        assert "[失败]" in output and "重建未完成" in output
        assert "[通过]" not in output
        assert count_calls == []  # Validate readiness before announcing a row count.
    assert before == {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (database, manifest)}


def test_runtime_database_validation_failure_does_not_echo_exception_text(monkeypatch, capsys):
    from backend.services import local_db

    def fail_validation():
        raise local_db.KnowledgeBaseUnavailable("secret-api-key https://private.invalid/?token=secret")

    monkeypatch.setattr(local_db, "_validate_existing_database", fail_validation)
    assert runtime.check_database() is False
    output = capsys.readouterr().out
    assert "重建未完成" in output
    assert "KnowledgeBaseUnavailable" in output
    assert "secret" not in output and "private.invalid" not in output


def test_dependency_failure_does_not_print_exception_secrets(monkeypatch, capsys):
    monkeypatch.setattr(runtime, "DEPENDENCIES", [("bad_module", "bad-package")])

    def fail_import(_):
        raise ImportError("secret-api-key-in-URL")

    monkeypatch.setattr(runtime.importlib, "import_module", fail_import)
    assert runtime.check_dependencies() is False
    output = capsys.readouterr().out
    assert "ImportError" in output
    assert "secret-api-key" not in output


def test_default_diagnostics_never_load_model_and_force_offline(monkeypatch):
    for name in ("load_configuration", "check_interpreter", "check_dependencies", "check_database"):
        monkeypatch.setattr(runtime, name, lambda: True)
    monkeypatch.setattr(runtime, "check_search", lambda: pytest.fail("Default must not load a model"))
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(variable, "0")
    monkeypatch.setenv("EMBEDDING_LOCAL_FILES_ONLY", "false")
    assert runtime.main([]) == 0
    assert runtime.os.environ["HF_HUB_OFFLINE"] == "1"
    assert runtime.os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert runtime.os.environ["EMBEDDING_LOCAL_FILES_ONLY"] == "true"


@pytest.mark.parametrize("failed", ["load_configuration", "check_interpreter", "check_dependencies", "check_database"])
def test_failed_preflight_prevents_search(monkeypatch, failed):
    for name in ("load_configuration", "check_interpreter", "check_dependencies", "check_database"):
        monkeypatch.setattr(runtime, name, lambda: True)
    monkeypatch.setattr(runtime, failed, lambda: False)
    monkeypatch.setattr(runtime, "check_search", lambda: pytest.fail("Invalid environment must not load Chroma"))
    assert runtime.main(["--search"]) == 1


def test_search_reports_sources_without_textbook_body(monkeypatch, capsys):
    from backend.services import local_db

    calls = []

    def search(query, top_k):
        calls.append((query, top_k))
        return [{"content": "LONG-TEXTBOOK-BODY", "metadata": {"chapter": "第三章", "page": 3, "hidden": "HIDDEN"}}]

    monkeypatch.setattr(local_db, "similarity_search", search)
    assert runtime.check_search() is True
    assert calls == [("闭环系统稳定性与特征方程", 3)]
    output = capsys.readouterr().out
    assert "第三章" in output
    assert "LONG-TEXTBOOK-BODY" not in output
    assert "HIDDEN" not in output


def test_search_error_reveals_types_only(monkeypatch, capsys):
    from backend.services import local_db

    def fail(*args, **kwargs):
        try:
            raise OSError("sensitive-model-cache-description")
        except OSError as cause:
            raise RuntimeError("secret-value") from cause

    monkeypatch.setattr(local_db, "similarity_search", fail)
    assert runtime.check_search() is False
    output = capsys.readouterr().out
    assert "RuntimeError -> OSError" in output
    assert "secret-value" not in output
    assert "sensitive-model-cache-description" not in output


def test_source_metadata_is_bounded():
    assert runtime.compact_metadata({"source": "x" * 500, "chapter": "one\ntwo", "unknown": "skip"}) == {
        "source": "x" * 100, "chapter": "one two"
    }


def test_startup_reuses_only_identifiable_project_role_and_rejects_occupied_ports():
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell unavailable")
    script = Path(__file__).resolve().parents[1] / "scripts" / "start_local.ps1"
    # Dot-sourcing defines functions only. Exercise planning with synthetic process
    # records; do not call Start-LocalProject or Start-Process.
    data = {
        "python": r"C:\Project Folder\.venv\Scripts\python.exe",
        "service": {"Role": "teacher", "Port": 8501, "EntryPath": r"C:\Project Folder\frontend\app.py"},
        "process": {
            "ProcessId": 123,
            "ExecutablePath": r"C:\Project Folder\.venv\Scripts\python.exe",
            "CommandLine": '"C:\\Project Folder\\.venv\\Scripts\\python.exe" -m streamlit run "C:\\Project Folder\\frontend\\app.py" --server.port 8501'.replace("\\\\", "\\"),
        },
    }
    source = "'" + str(script).replace("'", "''") + "'"
    payload = "'" + json.dumps(data).replace("'", "''") + "'"
    command = f"""
$ErrorActionPreference = 'Stop'
. {source}
$data = ConvertFrom-Json {payload}
$listener = [pscustomobject]@{{ LocalPort = 8501; OwningProcess = 123 }}
$plan = Get-ProjectServicePlan $data.service $data.python @($listener) @($data.process)
if ($plan -ne 'reuse') {{ throw 'Expected reuse' }}
$plan = Get-ProjectServicePlan $data.service $data.python @() @($data.process)
if ($plan -ne 'starting') {{ throw 'Expected booting process to prevent duplicate start' }}
$plan = Get-ProjectServicePlan $data.service $data.python @() @()
if ($plan -ne 'start') {{ throw 'Expected unoccupied service to start' }}
$data.process.CommandLine = $data.process.CommandLine.Replace('frontend\\app.py', 'other\\app.py')
if (Test-ProjectProcess $data.process $data.service $data.python) {{ throw 'Wrong entry point accepted' }}
$rejected = $false
try {{ Get-ProjectServicePlan $data.service $data.python @($listener) @($data.process) | Out-Null }} catch {{ $rejected = $true }}
if (-not $rejected) {{ throw 'Foreign listener was accepted' }}
$backend = [pscustomobject]@{{ Role = 'backend'; Port = 8000; EntryPath = 'C:\\Project Folder' }}
$backendProcess = [pscustomobject]@{{
    ProcessId = 456; ExecutablePath = $data.python
    CommandLine = '"C:\\Project Folder\\.venv\\Scripts\\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --app-dir "C:\\Project Folder"'
}}
if (-not (Test-ProjectProcess $backendProcess $backend $data.python)) {{ throw 'Expected backend ownership' }}
$backendProcess.CommandLine = $backendProcess.CommandLine.Replace('--app-dir "C:\\Project Folder"', '--app-dir "C:\\Project Folder OTHER"')
if (Test-ProjectProcess $backendProcess $backend $data.python) {{ throw 'Directory-prefix collision accepted' }}
$data.service.Role = 'chat'
$data.service.Port = 8502
$data.service.EntryPath = 'C:\\Project Folder\\app.py'
$data.process.CommandLine = '"C:\\Project Folder\\.venv\\Scripts\\python.exe" -m streamlit run "C:\\Project Folder\\app.py" --server.port 8502'
if (-not (Test-ProjectProcess $data.process $data.service $data.python)) {{ throw 'Expected chat ownership' }}
$data.process.ExecutablePath = 'C:\\Other\\python.exe'
$data.process.CommandLine = $data.process.CommandLine.Replace('C:\\Project Folder\\.venv\\Scripts\\python.exe', 'C:\\Other\\python.exe')
if (Test-ProjectProcess $data.process $data.service $data.python) {{ throw 'Foreign Python environment accepted' }}
Write-Output 'ownership-checks-passed'
"""
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ownership-checks-passed" in result.stdout


@pytest.mark.parametrize("role,scenario,expected", [
    ("backend", "valid", True),
    ("teacher", "valid", True),
    ("chat", "valid", True),
    ("backend", "missing_parent", False),
    ("backend", "other_environment", False),
    ("backend", "parent_other_service", False),
    ("backend", "parent_other_port", False),
    ("backend", "child_other_port", False),
    ("backend", "grandparent_only", False),
    ("backend", "parent_directory_prefix", False),
    ("backend", "parent_command_other_python", False),
])
def test_windows_venv_redirector_requires_exact_immediate_parent(role, scenario, expected):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell unavailable")
    script = Path(__file__).resolve().parents[1] / "scripts" / "start_local.ps1"
    root = r"C:\课程 files\automatic-control-model"
    python = root + r"\.venv\Scripts\python.exe"
    port = {"backend": 8000, "teacher": 8501, "chat": 8502}[role]
    entry = root if role == "backend" else root + (r"\frontend\app.py" if role == "teacher" else r"\app.py")
    arguments = (
        f'-m uvicorn backend.main:app --host 127.0.0.1 --port {port} --app-dir "{entry}"'
        if role == "backend" else
        f'-m streamlit run "{entry}" --server.address 127.0.0.1 --server.port {port} --server.headless true'
    )
    parent = {"ProcessId": 23272, "ExecutablePath": python, "CommandLine": f'"{python}" {arguments}'}
    child = {
        "ProcessId": 44024, "ParentProcessId": 23272, "ExecutablePath": r"D:\anaconda3\python.exe",
        "CommandLine": f'D:\\anaconda3\\python.exe {arguments}',
    }
    processes = [parent, child]
    if scenario == "missing_parent":
        processes = [child]
    elif scenario == "other_environment":
        parent["ExecutablePath"] = r"C:\other\.venv\Scripts\python.exe"
        parent["CommandLine"] = parent["CommandLine"].replace(python, parent["ExecutablePath"])
    elif scenario == "parent_other_service":
        parent["CommandLine"] = f'"{python}" -m streamlit run "{root}\\app.py" --server.port 8000'
    elif scenario == "parent_other_port":
        parent["CommandLine"] = parent["CommandLine"].replace("--port 8000", "--port 8001")
    elif scenario == "child_other_port":
        child["CommandLine"] = child["CommandLine"].replace("--port 8000", "--port 8001")
    elif scenario == "grandparent_only":
        child["ParentProcessId"] = 333
        processes.append({**child, "ProcessId": 333, "ParentProcessId": 23272})
    elif scenario == "parent_directory_prefix":
        parent["CommandLine"] = parent["CommandLine"].replace(f'--app-dir "{root}"', f'--app-dir "{root} OTHER"')
    elif scenario == "parent_command_other_python":
        parent["CommandLine"] = parent["CommandLine"].replace(python, r"C:\other\python.exe")
    data = {
        "python": python, "service": {"Role": role, "Port": port, "EntryPath": entry},
        "child": child, "processes": processes,
    }
    source = "'" + str(script).replace("'", "''") + "'"
    payload = "'" + json.dumps(data).replace("'", "''") + "'"
    command = f"""
$ErrorActionPreference = 'Stop'
. {source}
$data = ConvertFrom-Json {payload}
$recognized = Test-ProjectProcess $data.child $data.service $data.python $data.processes
$listener = [pscustomobject]@{{ LocalPort = $data.service.Port; OwningProcess = $data.child.ProcessId }}
$plan = 'rejected'
try {{ $plan = Get-ProjectServicePlan $data.service $data.python @($listener) $data.processes }} catch {{ }}
@{{ recognized = $recognized; plan = $plan }} | ConvertTo-Json -Compress
"""
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", command], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(result.stdout)
    assert observed == {"recognized": expected, "plan": "reuse" if expected else "rejected"}
