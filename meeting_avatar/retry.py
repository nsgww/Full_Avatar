from __future__ import annotations

import time
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")


def retry_call(
    fn: Callable[[], T],
    *,
    times: int = 3,
    delay: float = 1.5,
    backoff: float = 2.0,
    retry_on: Iterable[type] = (Exception,),
    label: str = "operation",
) -> T:
    last_err = None
    wait = delay
    retry_on = tuple(retry_on)
    for attempt in range(1, times + 1):
        try:
            return fn()
        except retry_on as exc:
            last_err = exc
            if attempt >= times:
                break
            print(f"[retry] {label} failed ({attempt}/{times}): {exc}; sleep {wait:.1f}s")
            time.sleep(wait)
            wait *= backoff
    raise RuntimeError(f"{label} failed after {times} attempts: {last_err}") from last_err
