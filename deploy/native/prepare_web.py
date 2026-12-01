"""Make a separate Vercel static project for one classroom role."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CENTRAL = "https://control-course-assistant.vercel.app"


def prepare(role):
    parent = ROOT / "output/deploy-private"
    parent.mkdir(parents=True, exist_ok=True)
    release = Path(tempfile.mkdtemp(prefix="native-" + role + "-", dir=parent))
    public = release / "public"
    src = ROOT / "deploy/native"
    role_dir = public / role
    shutil.copytree(src / role, role_dir)
    index = role_dir / "index.html"
    contents = index.read_text(encoding="utf-8")
    if "<head>" not in contents:
        raise ValueError("Missing head in classroom page.")
    index.write_text(contents.replace("<head>", f'<head><base href="/{role}/"><meta name="course-role" content="{role}">', 1), encoding="utf-8")
    shutil.copyfile(src / "course-client.js", public / "course-client.js")
    paths = ["/", "/" + role, "/" + role + "/"]
    if role == "student":
        paths.extend(["/chat", "/chat/"])
    dispatch = [{"source": "/course-batches", "destination": CENTRAL + "/api/grading-dispatch"}] if role == "teacher" else []
    config = {"framework": None, "outputDirectory": "public",
              "rewrites": [{"source":"/course-entry", "destination":CENTRAL + "/api/classroom?role=" + role},
                           *dispatch,
                           *({"source": path, "destination": f"/{role}/index.html"} for path in paths)],
              "headers": [{"source": "/(.*)", "headers": [
                  {"key": "Referrer-Policy", "value":"no-referrer"},
                  {"key": "X-Content-Type-Options", "value":"nosniff"},
                  {"key": "X-Frame-Options", "value":"DENY"}]}]}
    (release / "vercel.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (release / ".vercelignore").write_text(".env*\n.vercel/\n.git/\n", encoding="utf-8")
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("student","teacher"))
    print(prepare(parser.parse_args().role))
