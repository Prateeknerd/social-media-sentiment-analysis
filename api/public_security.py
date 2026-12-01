"""Shared, process-local abuse limits for the internal API of the public demo."""
import threading
import time
from collections import deque

from starlette.responses import JSONResponse


class PublicRequestGuard:
    """Bound prediction request size, rate and concurrency for a single API worker."""

    def __init__(self, app, *, max_bytes=1_000_000, limit=30, window_seconds=60, concurrent=2):
        self.app = app
        self.max_bytes = max_bytes
        self.limit = limit
        self.window_seconds = window_seconds
        self.calls = deque()
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(concurrent)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in {"/predict", "/predict/batch"}:
            await self.app(scope, receive, send)
            return
        with self.lock:
            now = time.monotonic()
            while self.calls and self.calls[0] <= now - self.window_seconds:
                self.calls.popleft()
            allowed = len(self.calls) < self.limit
            if allowed:
                self.calls.append(now)
        if not allowed or not self.slots.acquire(blocking=False):
            await JSONResponse({"detail": "Prediction capacity is temporarily limited."}, status_code=429,
                               headers={"Retry-After": str(self.window_seconds)})(scope, receive, send)
            return
        try:
            chunks = []
            total = 0
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    return
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > self.max_bytes:
                    await JSONResponse({"detail": "Request body is too large."}, status_code=413)(scope, receive, send)
                    return
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break
            body = b"".join(chunks)
            delivered = False

            async def replay():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
        finally:
            self.slots.release()
