"""Configure reusable trial invitations in a linked Vercel project. Never print the links."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "deploy" / "vercel"
PRIVATE = ROOT / "output" / "deploy-private"
ROLES = ("student", "teacher")


def invitations(path):
    try:
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf8") as target:
            json.dump({role: secrets.token_urlsafe(32) for role in ROLES}, target)
    except FileExistsError:
        pass
    saved = json.loads(path.read_text(encoding="utf8"))
    if (not all(isinstance(saved.get(role), str) and re.fullmatch(r"[A-Za-z0-9_-]{43}", saved[role]) for role in ROLES)
            or saved["student"] == saved["teacher"]):
        raise ValueError("Invalid saved trial invitations")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    linked = json.loads((ENTRY / ".vercel" / "project.json").read_text(encoding="utf8"))
    if args.project != linked["projectName"]:
        raise SystemExit("Project does not match the linked course entry")
    PRIVATE.mkdir(parents=True, exist_ok=True)
    tokens = invitations(PRIVATE / (args.project + "-trial-invites.json"))
    # Enabling the mode last makes a partial initial configuration safe to retry.
    values = [(f"COURSE_{role.upper()}_INVITE_TOKEN", tokens[role]) for role in ROLES]
    values.append(("COURSE_TRIAL_INVITES", "1"))
    for key, value in values:
        cmd = [args.cli, "env", "add", key, "--environment", "production",
               "--sensitive" if key.endswith("_TOKEN") else "--no-sensitive",
               "--project", linked["projectId"], "--scope", args.scope, "--force", "--yes"]
        proc = subprocess.run(cmd, cwd=ENTRY, input=value.encode("ascii"), capture_output=True)
        if proc.returncode:
            raise SystemExit(f"Vercel could not configure {key} (exit {proc.returncode})")
        print("Configured " + key, flush=True)


if __name__ == "__main__":
    main()
