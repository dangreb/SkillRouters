"""A long-lived background worker: hooks submit jobs and return at once; a mode may wait on a job's future
within a budget. Errors are caught and handed to ``on_error``; they never reach the harness."""
from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class Worker:
    def __init__(self, threads: int = 2, on_error: Optional[Callable[[str, BaseException], None]] = None):
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="skill-routers")
        self.on_error = on_error

    def submit(self, label: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        def run():
            try:
                return fn(*args, **kwargs)
            except BaseException as exc:          # never propagate into the harness
                logger.debug("skill-routers job %s failed", label, exc_info=True)
                if self.on_error:
                    try:
                        self.on_error(label, exc)
                    except Exception:
                        pass
                return None
        return self.pool.submit(run)

    def shutdown(self, wait: bool = False) -> None:
        self.pool.shutdown(wait=wait, cancel_futures=not wait)
