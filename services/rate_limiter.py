"""Thread-safe sliding-window per-client rate limiter for API endpoints."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter keyed by client identifier."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune_stale(self, cutoff: float) -> None:
        """Evict expired client buckets to bound long-running process memory."""
        stale_keys = [
            key
            for key, bucket in self._hits.items()
            if not bucket or bucket[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._hits[key]

    def check(self, client_key: str, now: float | None = None) -> tuple[bool, int, int]:
        """Check and record a request.

        Returns:
            (allowed, remaining_requests, retry_after_seconds)
        """
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_seconds

        with self._lock:
            if len(self._hits) > 1000:
                self._prune_stale(cutoff)

            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                oldest = bucket[0]
                retry_after = max(1, math.ceil((oldest + self.window_seconds) - current))
                return False, 0, retry_after

            bucket.append(current)
            remaining = max(0, self.max_requests - len(bucket))
            return True, remaining, 0
