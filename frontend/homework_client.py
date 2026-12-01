"""Server-side HTTP transport used by the teacher's grading workspace."""
import os
from ipaddress import ip_address
from urllib.parse import urlsplit

import requests


def api_base():
    root = (os.getenv("HOMEWORK_API_BASE_URL", "").strip() or "http://localhost:8000").rstrip("/")
    parsed = urlsplit(root)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment or "\\" in root):
        raise ValueError("请检查批改服务地址 HOMEWORK_API_BASE_URL。")
    if parsed.scheme == "http" and os.getenv("HOMEWORK_API_TOKEN"):
        host = parsed.hostname
        try:
            local_service = ip_address(host).is_loopback
        except ValueError:
            local_service = host in {"localhost", "api"} or host.endswith(".railway.internal")
        if not local_service:
            raise ValueError("连接远程批改服务时请使用 HTTPS 或托管平台的内网地址。")
    return root + "/api"


def homework_request(method, path, **kwargs):
    # The destination comes only from the operator's config, never a UI link or redirect.
    if not path.startswith("/") or path.startswith("//") or "\\" in path or urlsplit(path).fragment:
        raise ValueError("批改服务的请求路径无效。")
    token = os.getenv("HOMEWORK_API_TOKEN")
    if token and not all(33 <= ord(char) <= 126 for char in token):
        raise ValueError("服务端的 HOMEWORK_API_TOKEN 含有无效字符，请重新配置。")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = requests.request(method, api_base() + path, headers=headers, allow_redirects=not token, **kwargs)
    if response.status_code in {301, 302, 303, 307, 308}:
        response.close()
        raise ValueError("批改服务返回了重定向，请在服务端配置最终地址。")
    return response
