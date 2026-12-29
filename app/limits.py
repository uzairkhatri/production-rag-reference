"""Process-local admission controls for the single-worker tenant service."""
from contextlib import contextmanager
from math import ceil
import os
from threading import Lock
from time import monotonic

from fastapi import HTTPException
from starlette.responses import JSONResponse


def positive(name, default):
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


class Admission:
    def __init__(self, clock=monotonic):
        self.rpm = positive("RAG_REQUESTS_PER_MINUTE", 600)
        self.burst = positive("RAG_BURST", 100)
        self.limit = positive("RAG_MAX_INFLIGHT", 8)
        self.global_limit = positive("RAG_MAX_TOTAL_INFLIGHT", 16)
        self.clock = clock
        self.lock = Lock()
        self.buckets = {}
        self.active = {}
        self.total = 0

    @contextmanager
    def slot(self, tenant):
        with self.lock:
            now = self.clock()
            tokens, last = self.buckets.get(tenant, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rpm / 60)
            if tokens < 1:
                retry = max(1, ceil((1 - tokens) * 60 / self.rpm))
                raise HTTPException(429, "Rate limit reached", headers={"Retry-After": str(retry)})
            if self.active.get(tenant, 0) >= self.limit or self.total >= self.global_limit:
                raise HTTPException(429, "Service busy", headers={"Retry-After": "1"})
            self.buckets[tenant] = tokens - 1, now
            self.active[tenant] = self.active.get(tenant, 0) + 1
            self.total += 1
        try:
            yield
        finally:
            with self.lock:
                self.active[tenant] -= 1
                self.total -= 1


class BodyLimit:
    """Count incoming bytes before JSON parsing, including streamed requests."""
    def __init__(self, app, maximum):
        self.app, self.maximum = app, maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        data = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if len(data) + len(message.get("body", b"")) > self.maximum:
                return await JSONResponse({"detail": "Body too large"}, status_code=413)(scope, receive, send)
            data.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break

        async def replay():
            nonlocal data
            if data is None:
                return await receive()
            body, data = bytes(data), None
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, replay, send)
