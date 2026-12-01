"""Configure a linked course project. Values travel to the official CLI over stdin."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "deploy" / "vercel"


def role_accounts(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        accounts = {role: secrets.token_urlsafe(24) for role in ("student", "teacher")}
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600), "w", encoding="utf-8") as out:
            json.dump(accounts, out, indent=2)
    accounts = json.loads(path.read_text(encoding="utf-8"))
    if any(len(accounts.get(role, "")) < 16 for role in ("student", "teacher")) or accounts["student"] == accounts["teacher"]:
        raise ValueError("Use two distinct course passwords of at least 16 characters.")
    return accounts


def hash_password(password, previous_hash):
    # Use the same bcrypt implementation as the deployed function.
    result = subprocess.run(["node", "--input-type=module", "-e",
        "import bcrypt from 'bcryptjs'; import fs from 'node:fs';"
        "const {password, previous}=JSON.parse(fs.readFileSync(0,'utf8'));"
        "process.stdout.write(previous && bcrypt.compareSync(password,previous) ? previous : bcrypt.hashSync(password,11));"],
        cwd=ENTRY, input=json.dumps({"password": password, "previous": previous_hash}),
        capture_output=True, text=True, check=True)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--drive", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--snapshot", help="Activate the production entry using this dependency snapshot.")
    opts = parser.parse_args()
    linked = json.loads((ENTRY / ".vercel/project.json").read_text(encoding="utf-8"))
    if linked.get("projectName") != opts.project:
        raise SystemExit("Project name does not match the linked directory.")
    if opts.snapshot and not opts.snapshot.startswith("snap_"):
        raise SystemExit("A Vercel dependency snapshot ID is required.")
    project_id = linked["projectId"]
    env = dotenv_values(ROOT / ".env")
    key_name = "DASHSCOPE_API_KEY" if env.get("DASHSCOPE_API_KEY") else "OPENAI_API_KEY"
    if not env.get(key_name):
        raise SystemExit("The course model credential is missing.")
    private = ROOT / "output/deploy-private"
    accounts = role_accounts(private / (opts.project + "-logins.json"))
    hash_file = private / (opts.project + "-login-hashes.json")
    hashes = json.loads(hash_file.read_text(encoding="utf-8")) if hash_file.exists() else {}
    values = {key_name: env[key_name], **{key: env[key] for key in
              ("OPENAI_BASE_URL", "LOGIC_MODEL", "VISION_MODEL") if env.get(key)},
              "COURSE_SANDBOX_DRIVE": opts.drive, "COURSE_SANDBOX_REGION": opts.region}
    for role in ("student", "teacher"):
        hashes[role] = hash_password(accounts[role], hashes.get(role))
        values[f"COURSE_{role.upper()}_PASSWORD_HASH"] = hashes[role]
    # Stable bcrypt salts keep a settings refresh from replacing a live classroom.
    with os.fdopen(os.open(hash_file, os.O_WRONLY | os.O_TRUNC | os.O_CREAT, 0o600), "w", encoding="utf-8") as out:
        json.dump(hashes, out)
    if opts.snapshot:
        values.update(COURSE_SANDBOX_SNAPSHOT=opts.snapshot, COURSE_SANDBOX_ENABLED="1")
    for name, value in values.items():
        # The plaintext is never a command argument, printed value or build asset.
        kind = "--sensitive" if name.endswith(("_API_KEY", "_PASSWORD_HASH")) else "--no-sensitive"
        res = subprocess.run([opts.cli, "env", "add", name, "--environment", "production", kind,
                              "--project", project_id, "--scope", opts.scope, "--force", "--yes"],
                             cwd=ENTRY, input=value.encode(), capture_output=True)
        if res.returncode:
            raise SystemExit(f"Vercel could not set {name} (exit {res.returncode}).")
        print(f"Configured {name}", flush=True)


if __name__ == "__main__":
    main()
