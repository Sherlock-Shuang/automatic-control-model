"""Send only the two verified release archives to a private Vercel seed Sandbox in small parts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from seed_course import ARCHIVES, MANIFEST


PART_SIZE = 3 * 1024 * 1024


def upload(folder, workspace, cli, scope, project, sandbox):
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    parts = []
    for archive in ARCHIVES:
        path = folder / archive
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != manifest[archive]["sha256"]:
            raise ValueError("Archive differs from the reviewed release manifest.")
        for offset in range(0, path.stat().st_size, PART_SIZE):
            parts.append((path, offset))
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        def send(part):
            path, offset = part
            name = f"{path.name}.part-{offset // PART_SIZE:04d}"
            local = Path(staging) / name
            with path.open("rb") as stream:
                stream.seek(offset)
                local.write_bytes(stream.read(PART_SIZE))
            for attempt in range(4):
                result = subprocess.run([str(cli), "sandbox", "copy", "--scope", scope, "--project", project,
                                         str(local.relative_to(workspace, walk_up=True)), f"{sandbox}:/tmp/{name}"],
                                        cwd=workspace, capture_output=True, timeout=120)
                if result.returncode == 0:
                    local.unlink()
                    return
                if attempt < 3:
                    time.sleep(2 ** attempt)
            raise RuntimeError(f"Upload failed for {name}: {result.stderr[-500:]!r}")

        with ThreadPoolExecutor(max_workers=4) as pool:
            for number, _ in enumerate(pool.map(send, parts), 1):
                if number % 10 == 0 or number == len(parts):
                    print(f"Uploaded {number}/{len(parts)} archive parts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--sandbox", required=True)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    upload(root / "output/deploy-private", root / "deploy/vercel", options.cli, options.scope,
           options.project, options.sandbox)
