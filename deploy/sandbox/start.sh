#!/usr/bin/env bash
# The SDK runs this in the foreground of a detached command. An exited child stops the stack.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/../.."
root=$PWD
fail() { printf '%s\n' "$1" >&2; exit 1; }
(( EUID != 0 )) || fail "Start the course services as the unprivileged Sandbox user."
export PORT="${PORT:-8080}"
[[ $PORT == 8080 ]] || fail "The course proxy requires port 8080."
bcrypt='^\$2[aby]\$(0[4-9]|[12][0-9]|3[01])\$[./A-Za-z0-9]{53}$'
[[ ${COURSE_TEACHER_PASSWORD_HASH:-} =~ $bcrypt && ${COURSE_STUDENT_PASSWORD_HASH:-} =~ $bcrypt ]] ||
    fail "Both course role passwords require bcrypt hashes."
[[ $COURSE_TEACHER_PASSWORD_HASH != "$COURSE_STUDENT_PASSWORD_HASH" ]] || fail "Supply distinct teacher and student credentials."
[[ ${COURSE_DATA_DIR:-/mnt/course-data} == /* ]] || fail "An absolute course drive mount is required."
data=$(realpath -e -- "${COURSE_DATA_DIR:-/mnt/course-data}") || fail "The course drive is missing."
[[ $data != / ]] && mountpoint -q -- "$data" || fail "Mount the persistent course drive before starting."
if [[ ! -O $data ]]; then
    sudo -n chown -- "$(id -u):$(id -g)" "$data" || fail "The course user needs ownership of the mounted drive."
fi
chmod 700 -- "$data"
[[ -w $data && -x $data ]] || fail "The course drive must be writable."
if [[ ! -e output && ! -L output ]]; then
    ln -s -- "$data" output
fi
[[ -L output && $(realpath -e output) == "$data" ]] || fail "The application's output link must resolve to the course drive."
python=/opt/control-course/venv/bin/python
caddy=/opt/control-course/bin/caddy
[[ -x $python && -x $caddy ]] || fail "The sandbox snapshot needs deploy/sandbox/install.sh."
export PYTHONPATH="$root" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HOMEWORK_API_BASE_URL=http://127.0.0.1:8000 HOMEWORK_DOWNLOAD_BASE_URL=/teacher/download
export CHROMA_DB_PATH="$data/course-knowledge-base" HF_HUB_CACHE="$data/models/embedding"
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-BAAI/bge-small-zh-v1.5}"
export COURSE_WHISPER_MODEL_PATH="$data/models/whisper/base.pt" EMBEDDING_LOCAL_FILES_ONLY=true
export HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=false STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

children=()
# Older Caddy releases auto-save configuration. Keep any such copy on a private RAM filesystem.
proxy_runtime=$(mktemp -d -p /dev/shm control-course-proxy.XXXXXXXX)
stop_children() {
    if (( ${#children[@]} )); then
        kill "${children[@]}" 2>/dev/null || true
        for ((second=0; second<8; second++)); do
            alive=0
            for child in "${children[@]}"; do
                if kill -0 "$child" 2>/dev/null; then alive=1; fi
            done
            (( alive )) || break
            sleep 1
        done
        kill -KILL "${children[@]}" 2>/dev/null || true
        wait "${children[@]}" 2>/dev/null || true
    fi
    rm -rf -- "$proxy_runtime"
}
trap stop_children EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
# The three course workers need model settings, but only the reverse proxy needs login hashes.
worker=(env -u COURSE_TEACHER_PASSWORD_HASH -u COURSE_STUDENT_PASSWORD_HASH "$python" -m)
"${worker[@]}" uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log &
children+=("$!")
worker=(env -u COURSE_TEACHER_PASSWORD_HASH -u COURSE_STUDENT_PASSWORD_HASH -u COURSE_NATIVE_STUDENT_SECRET -u COURSE_NATIVE_TEACHER_SECRET -u COURSE_QUEUE_SECRET "$python" -m)
stream=(--server.address=127.0.0.1 --server.headless=true --server.fileWatcherType=none)
"${worker[@]}" streamlit run frontend/app.py "${stream[@]}" --server.port=8501 --server.baseUrlPath=teacher &
children+=("$!")
"${worker[@]}" streamlit run app.py "${stream[@]}" --server.port=8502 --server.baseUrlPath=student &
children+=("$!")
ready=0
for ((attempt=0; attempt<180; attempt++)); do
    for child in "${children[@]}"; do kill -0 "$child" 2>/dev/null || fail "A course server exited during startup."; done
    if curl -fsS --max-time 1 http://127.0.0.1:8000/ >/dev/null 2>&1 &&
       curl -fsS --max-time 1 http://127.0.0.1:8501/teacher/_stcore/health >/dev/null 2>&1 &&
       curl -fsS --max-time 1 http://127.0.0.1:8502/student/_stcore/health >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
(( ready )) || fail "The three internal course services did not become ready."
(
    unset DASHSCOPE_API_KEY OPENAI_API_KEY COURSE_NATIVE_STUDENT_SECRET COURSE_NATIVE_TEACHER_SECRET COURSE_QUEUE_SECRET
    export XDG_CONFIG_HOME="$proxy_runtime" XDG_DATA_HOME="$proxy_runtime"
    exec "$caddy" run --config "$root/deploy/sandbox/Caddyfile" --adapter caddyfile
) &
children+=("$!")
unset COURSE_TEACHER_PASSWORD_HASH COURSE_STUDENT_PASSWORD_HASH
wait -n || true
fail "A course service exited; restart the stack."
