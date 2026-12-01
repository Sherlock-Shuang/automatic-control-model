"""Check the deployed Caddy routing with three temporary local upstreams and disposable logins."""
import argparse
import base64
from contextlib import ExitStack
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
from threading import Thread
import time


class Upstream(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Upgrade", "").lower() == "websocket":
            key = self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
            self.send_response(101)
            self.send_header("Connection", "Upgrade")
            self.send_header("Upgrade", "websocket")
            self.send_header("Sec-WebSocket-Accept", base64.b64encode(hashlib.sha1(key.encode()).digest()).decode())
            self.end_headers()
            return
        body = f"{self.server.label} {self.path} {bool(self.headers.get('Authorization'))}".encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def check(binary):
    config = Path(__file__).with_name("Caddyfile").read_text(encoding="utf-8")
    env = dict(os.environ)
    logins = {role: secrets.token_urlsafe(18) for role in ("teacher", "student")}
    for role, secret in logins.items():
        hashed = subprocess.run([binary, "hash-password", "--plaintext", secret], capture_output=True,
                                check=True, text=True).stdout.strip()
        env[f"COURSE_{role.upper()}_PASSWORD_HASH"] = hashed

    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        env["XDG_CONFIG_HOME"] = env["XDG_DATA_HOME"] = env["APPDATA"] = str(directory)
        for label, origin in (("api", 8000), ("teacher", 8501), ("student", 8502)):
            server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
            server.label = label
            Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.server_close)
            stack.callback(server.shutdown)
            config = config.replace(f"127.0.0.1:{origin}", f"127.0.0.1:{server.server_port}")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env["PORT"] = str(port)
        test_config = directory / "Caddyfile"
        test_config.write_text(config.replace(":{$PORT:8080} {", "http://127.0.0.1:{$PORT:8080} {"), encoding="utf-8")
        logs = stack.enter_context(tempfile.TemporaryFile(mode="w+b"))
        proc = subprocess.Popen([binary, "run", "--config", str(test_config), "--adapter", "caddyfile"],
                                env=env, cwd=directory, stdout=logs, stderr=logs)

        def stop():
            proc.terminate()
            proc.wait(timeout=10)
        stack.callback(stop)

        def request(path, role=None, method="GET", upgrade=False, realm=False):
            headers = {}
            if role:
                auth = base64.b64encode(f"{role}:{logins[role]}".encode()).decode()
                headers["Authorization"] = "Basic " + auth
            if upgrade:
                headers.update({"Connection": "Upgrade", "Upgrade": "websocket", "Sec-WebSocket-Version": "13",
                                "Sec-WebSocket-Key": base64.b64encode(os.urandom(16)).decode()})
            client = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                client.request(method, path, headers=headers)
                response = client.getresponse()
                if realm:
                    return response.status, response.getheader("WWW-Authenticate")
                return response.status, response.read().decode()
            finally:
                client.close()

        diagnosis = "no response yet"
        for attempt in range(100):
            if proc.poll() is not None:
                logs.seek(0)
                # Only disposable test credentials are supplied to this instance.
                raise RuntimeError("Caddy failed to start. " + logs.read().decode(errors="replace")[-1400:])
            try:
                status = request("/")[0]
                diagnosis = f"root responded {status}"
                if status == 404:
                    break
            except OSError as exc:
                diagnosis = type(exc).__name__
            time.sleep(0.1)
        else:
            logs.seek(0)
            raise RuntimeError(f"Caddy did not become ready ({diagnosis}). " + logs.read().decode(errors="replace")[-1800:])

        for role, other in (("student", "teacher"), ("teacher", "student")):
            page = f"/{role}/?context=abc"
            assert request(page)[0] == 401
            assert request(page, method="HEAD", realm=True) == (401, f'Basic realm="{role}"')
            assert request(page, other)[0] == 401
            assert request(page, role) == (200, f"{role} {page} False")
            assert request(f"/{role}/_stcore/stream", role, upgrade=True)[0] == 101
        for name in ("grades.csv", "originals/question", "originals/answer"):
            path = f"/teacher/download/tasks/test/{name}"
            assert request(path, "student")[0] == 401
            download = request(path, "teacher")
            assert download == (200, f"api /api/tasks/test/{name} False"), download
            assert request(path, "teacher", "POST")[0] == 404
        assert request("/teacher/download/tasks/test/teaching-summary", "teacher")[0] == 404
        assert request("/api/tasks", "teacher")[0] == 404
        assert request("/student/")[0] == 401
        print("Passed both role logins, path isolation, WebSocket upgrades and three teacher downloads.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caddy", default="caddy")
    check(parser.parse_args().caddy)
