#!/usr/bin/env bash
# Run once as root in a fresh Ubuntu snapshot builder with no course drive or secrets attached.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
(( EUID == 0 )) || { echo "Run the dependency installer as root." >&2; exit 1; }
prefix=/opt/control-course
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
install -d -m 755 "$prefix/bin"
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install --no-install-recommends -y ca-certificates ffmpeg python3-venv curl build-essential libgomp1 util-linux
# Extract only the executable. Installing the distribution service could also start a port 80 listener.
(cd "$tmp" && apt-get download caddy && dpkg-deb -x ./caddy_*.deb caddy-package)
install -m 755 "$tmp/caddy-package/usr/bin/caddy" "$prefix/bin/caddy"

if command -v python3.12 >/dev/null && python3.12 -m venv "$prefix/venv"; then
    :
else
    # Some current Sandbox images ship a newer system Python. The course wheels require 3.12.
    python3 -m venv "$tmp/bootstrap"
    "$tmp/bootstrap/bin/pip" install --no-cache-dir uv==0.9.15
    export UV_PYTHON_INSTALL_DIR="$prefix/cpython" UV_CACHE_DIR="$tmp/uv-cache"
    "$tmp/bootstrap/bin/uv" python install 3.12
    "$tmp/bootstrap/bin/uv" venv --clear --python "$("$tmp/bootstrap/bin/uv" python find --managed-python 3.12)" --seed "$prefix/venv"
fi
python="$prefix/venv/bin/python"
"$python" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.1'
"$python" -m pip install --no-cache-dir -r requirements.txt -r requirements-transcription.txt
"$python" -m pip check
"$python" -c 'import streamlit, fastapi, chromadb, whisper, sentence_transformers'
"$prefix/bin/caddy" version
ffmpeg -version | sed -n '1p'
