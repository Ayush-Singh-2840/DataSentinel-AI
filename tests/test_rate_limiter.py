"""Unit tests for the thread-safe sliding-window rate limiter."""

from __future__ import annotations

from services.rate_limiter import SlidingWindowRateLimiter


def test_rate_limiter_enforces_limit_and_recovers_after_window() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)

    allowed_1, rem_1, retry_1 = limiter.check("127.0.0.1", now=100.0)
    allowed_2, rem_2, retry_2 = limiter.check("127.0.0.1", now=101.0)
    allowed_3, rem_3, retry_3 = limiter.check("127.0.0.1", now=102.0)

    assert (allowed_1, rem_1, retry_1) == (True, 1, 0)
    assert (allowed_2, rem_2, retry_2) == (True, 0, 0)
    assert allowed_3 is False
    assert rem_3 == 0
    assert retry_3 >= 8

    # After sliding window expires, requests are permitted again
    allowed_4, rem_4, _ = limiter.check("127.0.0.1", now=111.0)
    assert allowed_4 is True
    assert rem_4 == 1
