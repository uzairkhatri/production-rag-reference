import math
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ProviderPolicy:
    timeout_seconds: float = 15.0
    max_retries: int = 2
    backoff_seconds: float = 0.05

    def __post_init__(self):
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("Expected a positive finite timeout")
        if not 0 <= self.max_retries <= 10:
            raise ValueError("Expected 0 to 10 retries")
        if not math.isfinite(self.backoff_seconds) or self.backoff_seconds < 0:
            raise ValueError("Expected finite nonnegative backoff")


def retry_delay(exc, delay):
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return delay
    # The SDK is optional for the local application.
    try:
        from openai import APIConnectionError, APIStatusError
    except ImportError:
        return None
    if isinstance(exc, APIConnectionError):
        return delay
    if not isinstance(exc, APIStatusError):
        return None
    if exc.status_code not in {408, 429, 500, 502, 503, 504}:
        return None
    headers = exc.response.headers
    if headers.get("x-should-retry") == "false" or getattr(exc, "code", None) == "insufficient_quota":
        return None
    try:
        retry = max(float(headers.get("retry-after", 0)), float(headers.get("retry-after-ms", 0)) / 1000)
    except ValueError:
        return None
    if not math.isfinite(retry) or retry < 0 or retry > 30:
        return None
    return max(delay, retry)


def with_retries(call: Callable[[], T], policy: ProviderPolicy) -> T:
    for attempt in range(policy.max_retries + 1):
        try:
            return call()
        except Exception as exc:
            if attempt == policy.max_retries:
                raise
            delay = retry_delay(exc, policy.backoff_seconds * 2**attempt)
            if delay is None:
                raise
            time.sleep(delay)
