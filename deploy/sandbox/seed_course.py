"""Verify a reviewed material/model release and import it onto a mounted course drive."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile


ARCHIVES = ("course-materials.tar.gz", "course-models.tar.gz")
MANIFEST = "course-seed-manifest.json"


def sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return sha(stream)


def safe_member(member):
    name = PurePosixPath(member.name)
    if (not member.isfile() or not name.parts or name.is_absolute()
            or ".." in name.parts or "\\" in member.name or name.as_posix() != member.name):
        raise ValueError("课程资料包包含无效成员。")
    return name


def make_manifest(folder):
    import pack_course as pack
    prefix = f"models/embedding/{pack.BGE_CACHE}"
    expected = {
        ARCHIVES[0]: {*pack.BOOK_FILES, *pack.mooc_transcripts(), "course-knowledge-base/rebuild_manifest.json",
                      *(f"course-knowledge-base/{name}" for name in pack.INDEX_FILES)},
        ARCHIVES[1]: {"models/whisper/base.pt", f"{prefix}/refs/main",
                      *(f"{prefix}/snapshots/{pack.BGE_REVISION}/{name}" for name in pack.BGE_FILES)},
    }
    info = {}
    for archive in ARCHIVES:
        source = folder / archive
        entries = {}
        optional = {pack.REVIEW_FILE} if archive == ARCHIVES[0] else set()
        with tarfile.open(source, "r|gz") as bundle:
            for member in bundle:
                name = safe_member(member).as_posix()
                if name in entries or name not in expected[archive] | optional:
                    raise ValueError("资料包成员与本次授权清单不符。")
                entries[name] = sha(bundle.extractfile(member))
        if set(entries) - optional != expected[archive]:
            raise ValueError("资料包不完整。")
        info[archive] = {"sha256": file_sha(source), "files": entries}
    target = folder / MANIFEST
    target.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{sum(len(v['files']) for v in info.values())} approved files; manifest SHA-256 {file_sha(target)}")


def checked_archive(folder, archive, expected):
    target = folder / archive
    if target.is_file() and file_sha(target) == expected:
        return
    parts = sorted(folder.glob(archive + ".part-*"))
    if not parts or any(part.name != f"{archive}.part-{i:04d}" for i, part in enumerate(parts)):
        raise ValueError(f"Incomplete transfer of {archive}.")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
        candidate = Path(out.name)
        try:
            for part in parts:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, out, 1024 * 1024)
        except BaseException:
            candidate.unlink(missing_ok=True)
            raise
    try:
        if file_sha(candidate) != expected:
            raise ValueError(f"Archive part checksum mismatch for {archive}.")
        candidate.replace(target)
    finally:
        candidate.unlink(missing_ok=True)


def install(folder, mount, expected_manifest):
    if mount != Path("/mnt/course-data") or mount.is_symlink() or not mount.is_mount():
        raise ValueError("Expected the mounted private drive at /mnt/course-data.")
    manifest = folder / MANIFEST
    if file_sha(manifest) != expected_manifest:
        raise ValueError("Unexpected local release manifest digest.")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if set(info) != set(ARCHIVES):
        raise ValueError("Unexpected release archives.")
    # Preflight every input and destination before writing to the classroom.
    for archive in ARCHIVES:
        checked_archive(folder, archive, info[archive]["sha256"])
        for name, digest in info[archive]["files"].items():
            dest = mount / name
            if dest.resolve() != dest or not dest.resolve().is_relative_to(mount):
                raise ValueError("Linked or invalid destination on the drive.")
            if dest.exists() and (not dest.is_file() or file_sha(dest) != digest):
                raise FileExistsError(f"Refusing to replace an existing file: {name}")
    if mount.stat().st_uid != os.getuid():
        subprocess.run(["sudo", "-n", "chown", f"{os.getuid()}:{os.getgid()}", str(mount)], check=True)
    mount.chmod(0o700)
    for archive in ARCHIVES:
        seen = set()
        with tarfile.open(folder / archive, "r|gz") as bundle:
            for member in bundle:
                name = safe_member(member).as_posix()
                expected = info[archive]["files"].get(name)
                if not expected or name in seen:
                    raise ValueError("Unexpected archive member.")
                seen.add(name)
                dest = mount / name
                if dest.exists():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                    candidate = Path(out.name)
                    try:
                        shutil.copyfileobj(bundle.extractfile(member), out, 1024 * 1024)
                        out.flush()
                        os.fsync(out.fileno())
                    except BaseException:
                        candidate.unlink(missing_ok=True)
                        raise
                try:
                    if file_sha(candidate) != expected:
                        raise ValueError(f"Invalid imported contents: {name}")
                    # The seed Sandbox holds the sole read-write drive mount.
                    if dest.exists():
                        raise FileExistsError(name)
                    candidate.rename(dest)
                finally:
                    candidate.unlink(missing_ok=True)
        if seen != info[archive]["files"].keys():
            raise ValueError("Release archive is incomplete.")
        for name, digest in info[archive]["files"].items():
            if file_sha(mount / name) != digest:
                raise ValueError(f"Drive verification failed: {name}")
        print(f"{archive}: verified {len(seen)} files on the mounted drive; SHA-256 {info[archive]['sha256']}")
    database = mount / "course-knowledge-base/chroma.sqlite3"
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Imported textbook index failed SQLite integrity check.")
        if db.execute("SELECT name FROM collections").fetchall() != [("langchain",)]:
            raise ValueError("Imported textbook index has an unexpected collection.")
        count = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    index = json.loads((database.parent / "rebuild_manifest.json").read_text(encoding="utf-8"))
    if count != index["chunk_count"]:
        raise ValueError("Imported textbook index has an unexpected chunk count.")
    print(f"Verified {count} textbook embeddings; drive free bytes: {shutil.disk_usage(mount).free}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("manifest")
    prepare.add_argument("folder", type=Path)
    apply = commands.add_parser("install")
    apply.add_argument("folder", type=Path)
    apply.add_argument("manifest_sha256")
    args = parser.parse_args()
    if args.action == "manifest":
        make_manifest(args.folder)
    else:
        install(args.folder, Path("/mnt/course-data"), args.manifest_sha256)
