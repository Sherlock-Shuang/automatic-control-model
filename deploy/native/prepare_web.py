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
    if role == "teacher":
        # Use the same math engine for teacher review without shipping the student app.
        (role_dir / "vendor").mkdir()
        for name in ("katex.min.js", "katex.LICENSE.txt"):
            shutil.copyfile(src / "student/vendor" / name, role_dir / "vendor" / name)
    index = role_dir / "index.html"
    contents = index.read_text(encoding="utf-8")
    if "<head>" not in contents:
        raise ValueError("Missing head in classroom page.")
    # Both role sites serve the same local fonts. The normal source HTML can
    # also be opened from a dev server without running the release builder.
    fonts = public / "course-fonts"
    shutil.copytree(src / "course-fonts", fonts)
    for name in ("course-fonts/fonts.css", "course-theme.css"):
        link = f'<link rel="stylesheet" href="/{name}">'
        contents = contents.replace(link, f'<style>{(src / name).read_text(encoding="utf-8")}</style>')
    # Each role has a single document. Ship its small stylesheets with that
    # document so even the first paint on a phone takes no extra round trip.
    for css in role_dir.glob("*.css"):
        link = f'<link rel="stylesheet" href="./{css.name}">'
        contents = contents.replace(link, f'<style>{css.read_text(encoding="utf-8")}</style>')
    # The static role modules all share the connection client. Discover these
    # dependencies from the HTML instead of waiting for nested imports over the network.
    modules = ["/course-client.js", "/course-math.js", "/quick-find.js", *(f"/{role}/{p.name}" for p in sorted(role_dir.glob("*.js")) if p.stem != role)]
    preload = "".join(f'<link rel="modulepreload" href="{path}">' for path in modules)
    # Navigation must accept a click even before the first module arrives.
    startup = (src / "startup.js").read_text(encoding="utf-8")
    quick_styles = (src / "quick-find.css").read_text(encoding="utf-8")
    contents = contents.replace('<meta charset="utf-8">', '', 1)
    head = f'<head><meta charset="utf-8"><base href="/{role}/"><meta name="course-role" content="{role}">{preload}<style>{quick_styles}</style><script>{startup}</script>'
    shell = (src / "course-shell.js").read_text(encoding="utf-8")
    contents = contents.replace('<script src="/course-shell.js"></script>', f"<script>{shell}</script>")
    index.write_text(contents.replace("<head>", head, 1), encoding="utf-8")
    for shared in ("course-client.js", "course-math.js", "quick-find.js"):
        shutil.copyfile(src / shared, public / shared)
    shutil.copyfile(src / "course-mark.svg", public / "course-mark.svg")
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
