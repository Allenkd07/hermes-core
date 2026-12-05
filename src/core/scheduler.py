"""
Background job scheduler.

Domains declare recurring jobs as `JobSpec`s; the app factory starts them in
the lifespan and stops them on shutdown. This replaces the hand-written
`while True` loops that used to live in `src/api/main.py`.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable

logger = logging.getLogger(__name__)

STOP_TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class JobSpec:
    """A recurring background job: `run` every `interval_seconds`, first run
    after `initial_delay_seconds`."""

    name: str
    run: Callable[[], Awaitable[Any]]
    interval_seconds: float
    initial_delay_seconds: float = 0


async def _run_forever(job: JobSpec) -> None:
    await asyncio.sleep(job.initial_delay_seconds)
    logger.info("[scheduler] %s: started, every %ss", job.name, job.interval_seconds)
    while True:
        try:
            result = await job.run()
            logger.info("[scheduler] %s: run finished: %s", job.name, result)
        except Exception:
            # One failed run must not kill the loop. (Cancellation is a
            # BaseException and still propagates.)
            logger.exception("[scheduler] %s: run failed", job.name)
        await asyncio.sleep(job.interval_seconds)


def start_jobs(jobs: Iterable[JobSpec]) -> list[asyncio.Task]:
    """Start every job as its own task on the running event loop."""
    return [asyncio.create_task(_run_forever(job), name=f"job:{job.name}") for job in jobs]


async def stop_jobs(tasks: Iterable[asyncio.Task], timeout: float = STOP_TIMEOUT_SECONDS) -> None:
    """Cancel the job tasks and wait (bounded) for them to stop.

    A job that ignores cancellation must not hang shutdown: after `timeout`
    seconds it is logged and abandoned.
    """
    tasks = list(tasks)
    if not tasks:
        return
    for task in tasks:
        task.cancel()
    _, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in pending:
        logger.warning("[scheduler] %s did not stop within %ss; abandoning it", task.get_name(), timeout)
