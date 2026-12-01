"""Read the teacher's published material, locally or through the private service."""
import ipaddress
import os
from pathlib import PurePath
from urllib.parse import unquote, urlsplit

import httpx

from backend.services import course_materials, course_video


class LibraryUnavailable(OSError):
    pass


def enabled():
    return bool(os.getenv("COURSE_LIBRARY_ORIGIN"))


def _origin():
    base = os.getenv("COURSE_LIBRARY_ORIGIN", "").rstrip("/")
    try:
        url = urlsplit(base)
        host = url.hostname or ""
        url.port  # Reject malformed ports before sending credentials.
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        private = loopback or host.endswith(".railway.internal")
        if (not host or (url.scheme != "https" and not (url.scheme == "http" and private)) or
                url.username is not None or url.password is not None or "?" in base or "#" in base or
                any(c.isspace() for c in base) or "\\" in base or ".." in unquote(url.path).split("/")):
            raise ValueError
    except ValueError:
        raise LibraryUnavailable("课程资料服务地址配置有误，请联系老师。") from None
    return base


def request(method, path, *, params=None, json=None):
    """Call a path relative to the configured service. Return business-level 4xx as-is."""
    if (not path.startswith("/") or "//" in path or any(c in path for c in "?#%\\") or
            any(part in {".", ".."} for part in path.split("/"))):
        raise ValueError("资料接口路径无效。")
    token = os.getenv("COURSE_LIBRARY_TOKEN")
    if not token or not token.isascii() or any(char.isspace() or not char.isprintable() for char in token):
        raise LibraryUnavailable("学生端尚未配置课程资料访问凭据。")
    try:
        result = httpx.request(method, _origin() + path, params=params, json=json,
                               headers={"Authorization": "Bearer " + token}, follow_redirects=False,
                               trust_env=False, timeout=httpx.Timeout(90, connect=8))
    except (httpx.HTTPError, httpx.InvalidURL):
        raise LibraryUnavailable("暂时连不上老师发布的课程资料，请稍后重试。") from None
    if result.status_code in {401, 403}:
        raise LibraryUnavailable("课程资料服务未接受学生端的访问凭据，请联系老师。")
    if result.is_redirect or result.is_server_error:
        raise LibraryUnavailable("课程资料服务暂时不可用，请稍后重试。")
    return result


def request_json(method, path, *, params=None, json=None):
    result = request(method, path, params=params, json=json)
    try:
        body = result.json()
    except ValueError:
        raise LibraryUnavailable("课程资料服务返回的内容无法读取，请稍后重试。") from None
    if not result.is_success:
        detail = body.get("detail") if isinstance(body, dict) else None
        if result.status_code in {404, 405} and detail in ("Not Found", "Method Not Allowed"):
            raise LibraryUnavailable("找不到对应的课程资料接口，请核对服务地址。")
        raise ValueError(detail if isinstance(detail, str) else "课程资料服务未接受这次请求。")
    return body


def catalog():
    return request_json("GET", "/materials") if enabled() else course_materials.catalog()


def unit_source(identity, unit):
    if unit < 1:
        return None
    if enabled():
        return request_json("GET", "/materials/unit", params={"identity": identity, "unit": unit})
    return course_materials.unit_source(identity, unit)


def _file(response):
    if response.status_code == 404 and response.headers.get("X-Course-File") == "missing":
        return None
    name = unquote(response.headers.get("X-Course-Filename", ""))
    if not response.is_success or not name or "/" in name or "\\" in name:
        raise LibraryUnavailable("课程资料文件读取失败，请稍后重试。")
    return name, response.content


def original(identity):
    if not enabled():
        return course_materials.original(identity)
    result = _file(request("GET", "/materials/original", params={"identity": identity}))
    if result:
        name, data = result
        return name, PurePath(name).suffix.lower(), data
    return None


def search_materials(query, limit=3, *, semantic=True):
    if enabled():
        return request_json("POST", "/materials/search", json={"query": query, "limit": limit, "semantic": semantic})
    from backend.services import material_retrieval
    return material_retrieval.search_materials(query, limit=limit, semantic=semantic)


def answer_sources(query):
    if enabled():
        rows = request_json("POST", "/search/answers", json={"query": query})
        return rows["recordings"], rows["materials"]
    return course_video.retrieve_video_sources(query), search_materials(query, limit=5)


def course_recordings():
    if not enabled():
        return course_video.course_recordings()
    return tuple(course_video.Recording(row["name"], row["title"], row["digest"],
                                        tuple(course_video.Cue(*cue) for cue in row["cues"]))
                 for row in request_json("GET", "/recordings"))


def _citation(source):
    return {key: source[key] for key in ("transcript", "digest", "start_ms", "end_ms", "excerpt") if key in source}


def adjacent_video_sources(source):
    if not enabled():
        return course_video.adjacent_video_sources(source)
    if not source.get("transcript") or not source.get("digest"):
        return None, None
    return request_json("POST", "/recordings/adjacent", json=_citation(source))


def playable_media(source):
    if not enabled():
        path = course_video.resolve_video_file(source)
        return (path.name, str(path)) if path else None
    if not source.get("transcript") or not source.get("digest"):
        return None
    return _file(request("POST", "/recordings/media", json=_citation(source)))
