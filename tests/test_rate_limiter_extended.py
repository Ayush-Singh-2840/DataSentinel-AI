from concurrent.futures import ThreadPoolExecutor

from services.rate_limiter import SlidingWindowRateLimiter


def test_concurrent_requests_respect_limit():
    limiter = SlidingWindowRateLimiter(10, 60)

    with ThreadPoolExecutor(max_workers=20) as executor:
        results = list(executor.map(
            lambda _: limiter.check("shared-client", now=100.0),
            range(100),
        ))

    assert sum(result[0] for result in results) == 10
    assert sum(not result[0] for result in results) == 90


def test_stale_client_buckets_are_pruned():
    limiter = SlidingWindowRateLimiter(10, 60)

    for i in range(1001):
        limiter.check(f"client-{i}", now=0.0)

    limiter.check("new-client", now=61.0)

    assert len(limiter._hits) == 1
    assert "new-client" in limiter._hits


def test_client_isolation():
    limiter = SlidingWindowRateLimiter(1, 60)

    assert limiter.check("client-a", now=100.0)[0]
    assert not limiter.check("client-a", now=101.0)[0]
    assert limiter.check("client-b", now=101.0)[0]


def test_exact_window_boundary():
    limiter = SlidingWindowRateLimiter(1, 60)

    assert limiter.check("client", now=100.0)[0]
    assert limiter.check("client", now=159.5) == (False, 0, 1)
    assert limiter.check("client", now=160.0) == (True, 0, 0)
