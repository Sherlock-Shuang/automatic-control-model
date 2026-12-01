#!/usr/bin/env bash
# Run locally as root on Linux. The private mount and network namespaces isolate all test services.
set -euo pipefail
if [[ ${1:-} != isolated ]]; then
    exec unshare --mount --net --fork -- bash "$0" isolated
fi
mount --make-rprivate /
ip link set lo up
tmp=$(mktemp -d)
chmod 755 "$tmp"
testroot="$tmp/course"
drive="$tmp/data"
trap 'if mountpoint -q "$drive"; then umount "$drive"; fi; rm -rf -- "$tmp"' EXIT
mkdir -p "$testroot/deploy/sandbox" "$drive"
cp -- "$(dirname -- "$0")/start.sh" "$testroot/deploy/sandbox/start.sh"
mount -t tmpfs tmpfs /opt
mkdir -p /opt/control-course/{venv/bin,bin}
cat > /opt/control-course/venv/bin/python <<'PY'
#!/usr/bin/python3
import http.server, os, sys

if sys.argv[1:3] == ["-m", "uvicorn"]:
    assert "--host" in sys.argv and sys.argv[sys.argv.index("--host")+1] == "127.0.0.1"
    port = 8000
elif sys.argv[1:3] == ["-m", "streamlit"]:
    assert "--server.address=127.0.0.1" in sys.argv
    port = int(next(v.split("=")[1] for v in sys.argv if v.startswith("--server.port=")))
else:
    raise ValueError("unexpected command")
assert "COURSE_TEACHER_PASSWORD_HASH" not in os.environ
assert os.environ["HOMEWORK_DOWNLOAD_BASE_URL"] == "/teacher/download"
with open("output/runs", "a") as f:
    f.write(str(port)+"\n")
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1",port), Handler).serve_forever()
PY
cat > /opt/control-course/bin/caddy <<'SH'
#!/bin/sh
test -n "$COURSE_STUDENT_PASSWORD_HASH" && test -n "$COURSE_TEACHER_PASSWORD_HASH" || exit 1
test -z "${OPENAI_API_KEY:-}" || exit 1
echo "$$" > output/proxy-pid
exec sleep 100
SH
chmod 755 /opt/control-course/{venv/bin/python,bin/caddy}
uid=$(id -u nobody)
gid=$(id -g nobody)
chown -R -- "$uid:$gid" "$testroot"
export COURSE_STUDENT_PASSWORD_HASH='$2a$04$.....................................................'
export COURSE_TEACHER_PASSWORD_HASH='$2a$04$/////////////////////////////////////////////////////'
export COURSE_DATA_DIR="$drive" OPENAI_API_KEY=disposable-test-value
as_user=(setpriv --reuid "$uid" --regid "$gid" --clear-groups)
launch() { "${as_user[@]}" bash "$testroot/deploy/sandbox/start.sh"; }
if launch 2>/dev/null; then echo "Accepted an unmounted drive" >&2; exit 1; fi
mount -t tmpfs -o "uid=$uid,gid=$gid" tmpfs "$drive"
if COURSE_STUDENT_PASSWORD_HASH= launch 2>/dev/null; then echo "Accepted an empty hash" >&2; exit 1; fi
for shot in 1 2; do
    "${as_user[@]}" bash "$testroot/deploy/sandbox/start.sh" &
    supervisor=$!
    for ((step=0; step<100; step++)); do
        if [[ -s $drive/runs && -s $drive/proxy-pid ]] && kill -0 "$(cat "$drive/proxy-pid")" 2>/dev/null &&
           [[ $(wc -l < "$drive/runs") == $((3*shot)) ]]; then break; fi
        sleep 0.1
    done
    [[ $(wc -l < "$drive/runs") == $((3*shot)) ]]
    kill -0 "$(cat "$drive/proxy-pid")"
    [[ $(stat -c '%a' "$drive") == 700 && $(stat -c '%a' "$drive/runs") == 600 ]]
    if (( shot == 1 )); then
        kill -TERM "$supervisor"
        status=0; wait "$supervisor" || status=$?
        [[ $status == 143 ]]
    else
        child=$(pgrep -P "$supervisor" -f 'uvicorn backend.main:app')
        kill -TERM "$child"
        status=0; wait "$supervisor" || status=$?
        [[ $status == 1 ]]
    fi
    if curl -fsS --max-time 1 http://127.0.0.1:8000/ >/dev/null 2>&1; then exit 1; fi
done
umount "$drive"
echo "Passed drive checks, private file modes, repeat startup, signal cleanup and worker failure."
