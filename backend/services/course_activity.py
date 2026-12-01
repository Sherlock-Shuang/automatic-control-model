"""Admission and idle detection for one single-process course sandbox."""

from math import ceil
import os
from pathlib import Path
import secrets
import sqlite3
from threading import Lock
import time

from starlette.responses import JSONResponse


def legacy_connected():
    # Streamlit talks directly to Caddy over loopback. An established connection
    # may be an active WebSocket even if it has not sent any HTTP requests lately.
    for name in ("tcp", "tcp6"):
        path = Path("/proc/net") / name
        if name == "tcp6" and not path.exists():
            continue
        for row in path.read_text(encoding="ascii").splitlines()[1:]:
            _, local, _, state, *_ = row.split()
            if state == "01" and int(local.rsplit(":", 1)[1], 16) in (8501, 8502):
                return True
    return False


class CourseActivity:
    def __init__(self, *, idle_seconds=300, drain_seconds=120, clock=time.monotonic):
        self.idle_seconds = idle_seconds
        self.drain_seconds = drain_seconds
        self.clock = clock
        self.lock = Lock()
        self.last_use = clock()
        self.active = 0
        self.legacy_seen = False
        self.token = None
        self.expires = 0

    def _expire(self, now):
        if self.token and self.expires <= now:
            self.token = None

    def admit(self, *, legacy=False):
        with self.lock:
            now = self.clock()
            self._expire(now)
            if self.token:
                return False
            if legacy:
                self.legacy_seen = True
                self.last_use = now
            else:
                self.active += 1
            return True

    def finish(self):
        with self.lock:
            self.active -= 1
            self.last_use = self.clock()

    def touch(self):
        with self.lock:
            now = self.clock()
            self._expire(now)
            if self.token:
                return {"state": "draining", "retry_after": max(1, ceil(self.expires - now))}
            self.last_use = now
            return {"state": "ready", "retry_after": self.idle_seconds}

    def _busy(self, delay):
        return {"state": "busy", "retry_after": max(1, ceil(delay))}

    def _wait(self):
        now = self.clock()
        self._expire(now)
        if self.token:
            # Only the caller that obtained the token may stop this runtime.
            return self._busy(self.expires - now)
        if self.active:
            return self._busy(self.idle_seconds)
        remaining = self.idle_seconds - (now - self.last_use)
        if remaining > 0:
            return self._busy(remaining)
        return None

    def claim(self, pending_grades):
        with self.lock:
            wait = self._wait()
            if wait:
                return wait
            check_legacy = self.legacy_seen
        # Never hold the admission lock during filesystem or database I/O.
        try:
            busy = pending_grades() or (check_legacy and legacy_connected())
        except (OSError, sqlite3.Error, ValueError):
            busy = True
        with self.lock:
            # A request might have been admitted while reading the grading database.
            wait = self._wait()
            if wait:
                return wait
            if busy:
                self.last_use = self.clock()
                return self._busy(self.idle_seconds)
            self.token = secrets.token_urlsafe(24)
            self.expires = self.clock() + self.drain_seconds
            return {"state": "draining", "retry_after": self.drain_seconds, "token": self.token}

    def cancel(self, token):
        with self.lock:
            self._expire(self.clock())
            if self.token and secrets.compare_digest(self.token, token):
                self.token = None
                self.last_use = self.clock()
            return self._busy(self.idle_seconds)


course_activity = CourseActivity(idle_seconds=max(1, int(os.getenv("COURSE_IDLE_SECONDS", "300"))))


def draining_response():
    return JSONResponse({"detail": "课程服务正在休眠，请重新连接。"}, status_code=503,
                        headers={"Cache-Control": "no-store", "Retry-After": "2", "X-Course-Draining": "1"})


class TrackCourseWork:
    """Hold admission until the response stream and its finalizers have finished."""

    def __init__(self, app, *, tracked=None, activity=None):
        self.app = app
        self.tracked = tracked
        self.activity = activity or course_activity

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (self.tracked and not self.tracked(scope["path"])):
            return await self.app(scope, receive, send)
        if not self.activity.admit():
            return await draining_response()(scope, receive, send)
        try:
            return await self.app(scope, receive, send)
        finally:
            self.activity.finish()
