"""Authentication hook, rate limiting and upload validation.

Authentication is deliberately thin: `get_current_user` is the single place
that turns a request into a user id. Today it supports an optional shared API
key plus an `X-User-Id` header; swap its body for JWT/OIDC validation and the
rest of the app (which only ever sees `user_id`) is unchanged.
"""
from __future__ import annotations

import hmac
import re
import threading
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request, status

from app.core.config import get_settings

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")


def get_current_user(
    x_api_key: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> str:
    settings = get_settings()
    if settings.api_key:
        if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
    user_id = x_user_id or "default"
    if not _USER_ID_RE.match(user_id):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid X-User-Id header")
    return user_id


class RateLimiter:
    """In-memory sliding-window limiter keyed by client. Single-process only;
    put Redis behind the same interface for multi-worker deployments."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True


def client_key(request: Request) -> str:
    user = request.headers.get("x-user-id", "")
    host = request.client.host if request.client else "unknown"
    return f"{host}:{user}"


# Leading bytes each binary format must start with. Text formats are checked
# by decoding instead.
_MAGIC = {"pdf": b"%PDF", "docx": b"PK\x03\x04", "xlsx": b"PK\x03\x04"}


def validate_upload(filename: str, data: bytes) -> tuple[str, str]:
    """Returns (safe_filename, extension) or raises HTTPException."""
    settings = get_settings()
    # Keep only the final path component and a conservative character set.
    name = re.split(r"[\\/]", filename or "")[-1].strip()
    name = re.sub(r"[^\w.\- ()]", "_", name)[:200]
    if not name or "." not in name:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File must have a name and an extension")
    ext = name.rsplit(".", 1)[1].lower()
    if ext not in settings.allowed_extension_set:
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            f"Unsupported file type '.{ext}'. Allowed: {', '.join(sorted(settings.allowed_extension_set))}",
        )
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File is empty")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File exceeds the {settings.max_upload_mb} MB limit",
        )
    magic = _MAGIC.get(ext)
    if magic and not data.startswith(magic):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"File content does not look like a .{ext} file"
        )
    if ext in {"txt", "csv"} and b"\x00" in data[:4096]:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"File content is not text (.{ext})")
    return name, ext
