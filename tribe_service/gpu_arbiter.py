"""Admission, ownership and telemetry for the service's single GPU slot."""
from __future__ import annotations

import asyncio
import logging
import math
import os
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Literal, TypeVar
from zoneinfo import ZoneInfo

from starlette.concurrency import run_in_threadpool

from tribe_service.errors import PitchError

LOGGER = logging.getLogger(__name__)
ISTANBUL = ZoneInfo("Europe/Istanbul")
WEEK_SECONDS = 7 * 24 * 3600
Priority = Literal["interactive", "background"]
T = TypeVar("T")


def _env_float(name: str, default: float, minimum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
        return max(minimum, value) if math.isfinite(value) else default
    except ValueError:
        return default


TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS = _env_float("TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS", 30, 0.1)
TRIBE_IDLE_UNLOAD_SECONDS = _env_float("TRIBE_IDLE_UNLOAD_SECONDS", 600, 0)
TRIBE_GPU_MIN_FREE_GB = _env_float("TRIBE_GPU_MIN_FREE_GB", 8, 0)
TRIBE_GPU_MIN_FREE_GB_LONG = _env_float("TRIBE_GPU_MIN_FREE_GB_LONG", 11, 0)
TRIBE_GPU_LONG_TEXT_WORDS = _env_float("TRIBE_GPU_LONG_TEXT_WORDS", 400, 1)
TRIBE_GPU_FOREIGN_BUSY_UTIL = _env_float("TRIBE_GPU_FOREIGN_BUSY_UTIL", 50, 0)
TRIBE_GPU_POLL_SECONDS = _env_float("TRIBE_GPU_POLL_SECONDS", 5, 0.1)
TRIBE_BACKGROUND_MAX_WAIT_SECONDS = _env_float("TRIBE_BACKGROUND_MAX_WAIT_SECONDS", 1800, 0.1)
TRIBE_BACKGROUND_IDLE_UNLOAD_SECONDS = _env_float("TRIBE_BACKGROUND_IDLE_UNLOAD_SECONDS", 30, 0)
TRIBE_GPU_YIELD_FREE_GB = _env_float("TRIBE_GPU_YIELD_FREE_GB", 2, 0)
TRIBE_GPU_SAMPLE_SECONDS = _env_float("TRIBE_GPU_SAMPLE_SECONDS", 60, 1)


class _ArbiterError(PitchError):
    def __init__(self, message: str = "") -> None:
        super().__init__(self.reason, message or self.reason.replace("_", " "))


class GpuBusyError(_ArbiterError):
    reason = "gpu_busy"


class GpuOutOfMemoryError(_ArbiterError):
    reason = "gpu_oom"


class ScoreQueueTimeoutError(_ArbiterError):
    reason = "queue_timeout"


class ScoreRunTimeoutError(_ArbiterError):
    reason = "timeout"


def log_worker_error(exc: BaseException, reason: str | None = None) -> None:
    LOGGER.warning("%s %s", reason or (exc.reason if isinstance(exc, PitchError) else "internal_error"),
                   type(exc).__name__)


def _log_detached_worker_result(task: asyncio.Task) -> None:
    if not task.cancelled() and (exc := task.exception()) is not None:
        log_worker_error(exc)


async def await_worker(task: asyncio.Task[T], timeout: float | None = None) -> T:
    """Shield a worker that owns resources until its thread exits."""
    deadline = asyncio.timeout(timeout)
    try:
        async with deadline:
            return await asyncio.shield(task)
    except TimeoutError as exc:
        if not deadline.expired():
            raise
        task.add_done_callback(_log_detached_worker_result)
        raise ScoreRunTimeoutError from exc
    except asyncio.CancelledError:
        task.add_done_callback(_log_detached_worker_result)
        raise


@dataclass(frozen=True)
class GpuReading:
    used_gb: float
    free_gb: float
    total_gb: float
    utilization: float


def read_nvidia_smi() -> GpuReading:
    """Read the first visible device. The arbiter calls this off the event loop."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=2,
    )
    used, free, total, utilization = map(float, result.stdout.split("\n", 1)[0].split(","))
    if not all(math.isfinite(value) and value >= 0 for value in (used, free, total, utilization)):
        raise ValueError("Invalid GPU reading")
    return GpuReading(used / 1024, free / 1024, total / 1024, utilization)


@dataclass
class _Counts:
    samples: int = 0
    free: int = 0
    foreign: int = 0

    def add(self, free: bool, foreign: bool, step: int = 1) -> None:
        self.samples += step
        self.free += step * free
        self.foreign += step * foreign

    def summary(self) -> dict:
        return {
            "sample_count": self.samples,
            "free_share": self.free / self.samples if self.samples else None,
            "foreign_compute_share": self.foreign / self.samples if self.samples else None,
        }


class _Availability:
    def __init__(self, interval: float):
        self.limit = math.ceil(WEEK_SECONDS / interval) + 1
        self.samples: deque[tuple[float, int, bool, bool]] = deque()
        self.hours = [_Counts() for _ in range(24)]
        self.hour: int | None = None
        self.hour_counts = _Counts()

    def _prune(self, now: float, limit: int) -> None:
        while self.samples and (self.samples[0][0] <= now - WEEK_SECONDS or len(self.samples) > limit):
            _, index, free, foreign = self.samples.popleft()
            self.hours[index].add(free, foreign, -1)

    def roll_hour(self, now: float) -> None:
        hour = int(now // 3600)
        if self.hour is not None and hour > self.hour:
            started = datetime.fromtimestamp(self.hour * 3600, ISTANBUL)
            LOGGER.info("GPU availability hour=%s %s", started.isoformat(), self.hour_counts.summary())
            self.hour_counts = _Counts()
        self.hour = hour

    def record(self, now: float, reading: GpuReading | None, foreign: bool, own_gb: float = 0) -> None:
        self.roll_hour(now)
        self._prune(now, self.limit - 1)
        if reading is not None:
            index = datetime.fromtimestamp(now, ISTANBUL).hour
            free = reading.free_gb + own_gb >= TRIBE_GPU_MIN_FREE_GB
            self.samples.append((now, index, free, foreign))
            self.hours[index].add(free, foreign)
            self.hour_counts.add(free, foreign)

    def status(self, now: float) -> dict:
        self._prune(now, self.limit)
        return {
            "timezone": ISTANBUL.key,
            "window_days": 7,
            "hours": {f"{i:02d}": counts.summary() for i, counts in enumerate(self.hours)},
        }


@dataclass(eq=False)
class _Waiter:
    priority: Priority
    need_gb: float
    wake: asyncio.Event = field(default_factory=asyncio.Event)


class GpuArbiter:
    """Use on one service event loop. Engine callbacks and the reader are synchronous."""

    def __init__(
        self,
        *,
        reader: Callable[[], GpuReading | None],
        is_loaded: Callable[[], bool],
        reserved_gb: Callable[[], float],
        unload_model: Callable[[], None],
    ):
        self._reader = reader
        self._is_loaded = is_loaded
        self._reserved_gb = reserved_gb
        self._unload_model = unload_model
        self._queues: dict[Priority, deque[_Waiter]] = {"interactive": deque(), "background": deque()}
        self._tasks: set[asyncio.Task] = set()
        self._phase: str | None = None
        self._epoch = 0
        self._probe: asyncio.Task | None = None
        self._unload_task: asyncio.Task | None = None
        self._latest: GpuReading | None = None
        self._own = 0.0
        self._reading_epoch = -1
        self._reader_warned = False
        self._last_activity = time.monotonic()
        self._last_priority: Priority = "interactive"
        self._last_reason: dict | None = None
        self._availability = _Availability(TRIBE_GPU_SAMPLE_SECONDS)

    @property
    def active_scores(self) -> int:
        return int(self._phase in {"loading", "running"})

    @property
    def has_work(self) -> bool:
        return self._phase is not None or self._head() is not None

    @property
    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_activity

    def record_reason(self, reason: str) -> None:
        self._last_reason = {"reason": reason, "at": datetime.now(timezone.utc).isoformat()}

    def status(self) -> dict:
        reading = self._latest
        loaded = self._is_loaded()
        if reading is None:
            state = "unknown"
        elif self._phase == "running" and not loaded:
            state = "loading"
        else:
            state = self._phase or ("loaded_idle" if loaded else "idle")
        return {
            "free_gb": reading.free_gb if reading else None,
            "total_gb": reading.total_gb if reading else None,
            "foreign_used_gb": max(0, reading.used_gb - self._own) if reading else None,
            "utilization": reading.utilization if reading else None,
            "state": state,
            "queue": {key: len(waiters) for key, waiters in self._queues.items()},
            "last_reason": self._last_reason,
            "availability": self._availability.status(time.time()),
        }

    def _head(self) -> _Waiter | None:
        queue = self._queues["interactive"] or self._queues["background"]
        return queue[0] if queue else None

    def _wake_head(self) -> None:
        if head := self._head():
            head.wake.set()

    def _set_phase(self, phase: str | None) -> None:
        self._phase = phase
        self._epoch += 1

    def _spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*tuple(self._tasks), return_exceptions=True)

    def _read(self) -> tuple[GpuReading | None, float]:
        try:
            reading = self._reader()
        except Exception:
            return None, 0.0
        if reading is not None and self._is_loaded():
            return reading, self._reserved_gb()
        return reading, 0.0

    async def _refresh(self, *, after_model_change: bool = False) -> int:
        async def probe() -> int:
            epoch = self._epoch
            self._latest, self._own = await asyncio.to_thread(self._read)
            self._reading_epoch = epoch
            if self._latest is None and not self._reader_warned:
                LOGGER.info("GPU telemetry unavailable. Admission gate open.")
                self._reader_warned = True
            return epoch

        if after_model_change:
            self._epoch += 1
            if self._probe is not None and not self._probe.done():
                await asyncio.shield(self._probe)
        if self._probe is None or self._probe.done():
            self._probe = self._spawn(probe())
        return await asyncio.shield(self._probe)

    def _blocked(self, waiter: _Waiter) -> bool:
        reading = self._latest
        return reading is not None and (
            reading.free_gb + self._own < waiter.need_gb
            or (waiter.priority == "background" and reading.utilization >= TRIBE_GPU_FOREIGN_BUSY_UTIL)
        )

    def _foreign_demand(self) -> bool:
        reading = self._latest
        return reading is not None and (
            reading.free_gb < TRIBE_GPU_YIELD_FREE_GB or reading.utilization >= TRIBE_GPU_FOREIGN_BUSY_UTIL
        )

    async def _acquire(self, priority: Priority, words: int, queue_timeout: float, loading: bool,
                       on_blocked: Callable[[], None] | None) -> None:
        need = TRIBE_GPU_MIN_FREE_GB_LONG if words > TRIBE_GPU_LONG_TEXT_WORDS else TRIBE_GPU_MIN_FREE_GB
        poll = TRIBE_GPU_POLL_SECONDS
        if priority == "interactive":
            # The production queue deadline is as short as the default poll interval.
            poll = min(poll, queue_timeout / 4)
        waiter = _Waiter(priority, need)
        queue = self._queues[priority]
        queue.append(waiter)
        saw_closed_gate = False
        try:
            async with asyncio.timeout(queue_timeout):
                while True:
                    waiter.wake.clear()
                    if self._phase is not None or self._head() is not waiter:
                        await waiter.wake.wait()
                        continue
                    epoch = await self._refresh()
                    if self._phase is not None or epoch != self._epoch or self._head() is not waiter:
                        continue
                    if not self._blocked(waiter):
                        self._set_phase("loading" if loading else "running")
                        self._last_activity = time.monotonic()
                        return
                    saw_closed_gate = True
                    if on_blocked is not None:
                        on_blocked()
                    background = self._queues["background"]
                    if self._is_loaded() and (self._foreign_demand() or (background and self._blocked(background[0]))):
                        await self._yield("yield_foreign_demand")
                        continue
                    try:
                        await asyncio.wait_for(waiter.wake.wait(), timeout=poll)
                    except TimeoutError:
                        pass
        except TimeoutError:
            head = self._head()
            gate_closed = (not self.active_scores and head is not None
                           and (saw_closed_gate or (self._reading_epoch == self._epoch and self._blocked(head))))
            if priority == "background" or gate_closed:
                self.record_reason(GpuBusyError.reason)
                raise GpuBusyError from None
            self.record_reason(ScoreQueueTimeoutError.reason)
            raise ScoreQueueTimeoutError from None
        finally:
            was_head = self._head() is waiter
            queue.remove(waiter)
            if was_head:
                self._wake_head()

    async def run(
        self, function: Callable[..., T], *args, priority: Priority, words: int,
        timeout: float | None = None, queue_timeout: float | None = None,
        loading: bool = False, on_start: Callable[[], None] | None = None,
        on_blocked: Callable[[], None] | None = None, **kwargs,
    ) -> T:
        """Run one synchronous job. Background callers should submit one text per job."""
        if priority == "background":
            queue_timeout = TRIBE_BACKGROUND_MAX_WAIT_SECONDS
        elif queue_timeout is None:
            queue_timeout = TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS
        await self._acquire(priority, words, queue_timeout, loading, on_blocked)

        async def worker() -> T:
            was_loaded = self._is_loaded()
            try:
                if on_start is not None:
                    on_start()
                result = await run_in_threadpool(function, *args, **kwargs)
                if loading or was_loaded != self._is_loaded():
                    await self._refresh(after_model_change=True)
                return result
            except GpuOutOfMemoryError as exc:
                self.record_reason(exc.reason)
                raise
            finally:
                self._last_activity = time.monotonic()
                self._last_priority = priority
                self._set_phase(None)
                self._wake_head()

        return await await_worker(self._spawn(worker()), timeout)

    async def unload(self, reason: str) -> dict:
        if self.active_scores:
            return {
                "ok": False, "unloaded": False, "reason": "score_in_progress",
                "active_scores": self.active_scores, "model_loaded": self._is_loaded(),
            }
        started_unload = False
        if self._unload_task is not None:
            await await_worker(self._unload_task)
        elif self._is_loaded():
            started_unload = True
            self._set_phase("yielding")
            self.record_reason(reason)

            async def worker() -> None:
                try:
                    await run_in_threadpool(self._unload_model)
                    await self._refresh(after_model_change=True)
                finally:
                    self._unload_task = None
                    self._set_phase(None)
                    self._wake_head()

            self._unload_task = self._spawn(worker())
            await await_worker(self._unload_task)
        return {
            "ok": True, "unloaded": started_unload, "reason": reason,
            "active_scores": self.active_scores, "model_loaded": self._is_loaded(),
        }

    async def _yield(self, reason: str) -> None:
        try:
            await self.unload(reason)
        except Exception as exc:
            self.record_reason("unload_failed")
            log_worker_error(exc, "unload_failed")

    async def monitor(self) -> None:
        """Sample on a fixed cadence and check loaded-idle demand between samples."""
        next_sample = 0.0
        while True:
            now = time.monotonic()
            sample = now >= next_sample
            if not sample:
                self._availability.roll_hour(time.time())
            idle = self._phase is None and self._head() is None and self._is_loaded()
            if sample or idle:
                epoch = await self._refresh()
                still_idle = self._phase is None and epoch == self._epoch
                if sample:
                    foreign = (still_idle and self._latest is not None
                               and self._latest.utilization >= TRIBE_GPU_FOREIGN_BUSY_UTIL)
                    self._availability.record(time.time(), self._latest, foreign, self._own)
                    next_sample = now + TRIBE_GPU_SAMPLE_SECONDS
                if idle and still_idle and self._head() is None:
                    if self._foreign_demand():
                        await self._yield("yield_foreign_demand")
                    else:
                        background = self._last_priority == "background"
                        delay = TRIBE_BACKGROUND_IDLE_UNLOAD_SECONDS if background else TRIBE_IDLE_UNLOAD_SECONDS
                        if (background or delay > 0) and self.idle_seconds >= delay:
                            await self._yield("idle_timeout")
            until_hour = 3600 - time.time() % 3600
            await asyncio.sleep(min(TRIBE_GPU_POLL_SECONDS, until_hour, max(0, next_sample - time.monotonic())))
