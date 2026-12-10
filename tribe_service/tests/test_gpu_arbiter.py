import asyncio
import logging
import subprocess
import threading
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from tribe_service import gpu_arbiter as gpu
from tribe_service.errors import PitchError


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(reading=gpu.GpuReading(4, 12, 16, 0), loaded=False, reserved=0, unloads=0)
    monkeypatch.setattr(gpu, "TRIBE_GPU_POLL_SECONDS", 0.01)

    def unload():
        state.loaded = False
        state.unloads += 1

    arbiter = gpu.GpuArbiter(
        reader=lambda: state.reading, is_loaded=lambda: state.loaded,
        reserved_gb=lambda: state.reserved, unload_model=unload,
    )
    return state, arbiter


async def wait_until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(0.001)


def test_priority_and_fifo_while_background_waits(runtime):
    state, arbiter = runtime
    ran = []

    async def run():
        state.reading = gpu.GpuReading(14, 2, 16, 0)
        first = asyncio.create_task(arbiter.run(ran.append, "first", priority="background", words=20))
        second = asyncio.create_task(arbiter.run(ran.append, "second", priority="background", words=20))
        await wait_until(lambda: arbiter.status()["free_gb"] == 2)
        assert arbiter.status()["queue"] == {"interactive": 0, "background": 2}
        assert not ran

        interactive = asyncio.create_task(arbiter.run(ran.append, "interactive", priority="interactive", words=20))
        await wait_until(lambda: arbiter.status()["queue"]["interactive"] == 1)
        # Only the interactive job can start while the other process computes.
        state.reading = gpu.GpuReading(4, 12, 16, gpu.TRIBE_GPU_FOREIGN_BUSY_UTIL)
        await asyncio.wait_for(interactive, 1)
        assert ran == ["interactive"]

        state.reading = gpu.GpuReading(4, 12, 16, 0)
        await asyncio.wait_for(asyncio.gather(first, second), 1)
        assert ran == ["interactive", "first", "second"]
        assert arbiter.status()["queue"] == {"interactive": 0, "background": 0}

    asyncio.run(run())


def test_interactive_overtakes_background_at_the_same_open_gate(runtime):
    state, arbiter = runtime
    ran = []

    async def run():
        state.reading = gpu.GpuReading(14, 2, 16, 0)
        waiters = [
            asyncio.create_task(arbiter.run(ran.append, label, priority=priority, words=20))
            for label, priority in [("bg1", "background"), ("bg2", "background"),
                                    ("rest1", "interactive"), ("rest2", "interactive")]
        ]
        await wait_until(lambda: arbiter.status()["free_gb"] == 2)
        assert arbiter.status()["queue"] == {"interactive": 2, "background": 2}
        state.reading = gpu.GpuReading(4, 12, 16, 0)
        await asyncio.wait_for(asyncio.gather(*waiters), 1)
        assert ran == ["rest1", "rest2", "bg1", "bg2"]

    asyncio.run(run())


def test_own_reservation_counts_only_when_loaded(runtime):
    state, arbiter = runtime
    state.reserved = 3
    state.reading = gpu.GpuReading(11, 5, 16, 0)

    async def run():
        with pytest.raises(gpu.GpuBusyError):
            await arbiter.run(lambda: None, priority="interactive", words=400, queue_timeout=0.04)
        state.loaded = True
        assert await arbiter.run(lambda: "ran", priority="interactive", words=400) == "ran"
        health = arbiter.status()
        assert health["state"] == "loaded_idle"
        assert health["total_gb"] == 16
        assert health["foreign_used_gb"] == 8
        with pytest.raises(gpu.GpuBusyError):
            await arbiter.run(lambda: None, priority="interactive", words=401, queue_timeout=0.04)

    asyncio.run(run())


@pytest.mark.parametrize("explicit_load", [False, True])
def test_health_refreshes_after_load_and_unload_without_a_monitor(explicit_load):
    loaded = False

    def reading():
        return gpu.GpuReading(10, 6, 16, 0) if loaded else gpu.GpuReading(1, 15, 16, 0)

    def load():
        nonlocal loaded
        loaded = True

    def unload():
        nonlocal loaded
        loaded = False

    arbiter = gpu.GpuArbiter(reader=reading, is_loaded=lambda: loaded,
                             reserved_gb=lambda: 9, unload_model=unload)

    async def run():
        await arbiter.run(load, priority="interactive", words=20, loading=explicit_load)
        assert arbiter.status()["free_gb"] == 6
        assert arbiter.status()["foreign_used_gb"] == 1
        await arbiter.unload("requested")
        assert arbiter.status()["free_gb"] == 15
        assert arbiter.status()["foreign_used_gb"] == 1
        assert arbiter.status()["state"] == "idle"

    asyncio.run(run())


def test_interactive_rechecks_memory_before_a_short_queue_deadline(runtime, monkeypatch):
    state, arbiter = runtime
    monkeypatch.setattr(gpu, "TRIBE_GPU_POLL_SECONDS", 5)
    state.reading = gpu.GpuReading(14, 2, 16, 0)

    async def run():
        task = asyncio.create_task(arbiter.run(lambda: "ran", priority="interactive", words=20, queue_timeout=0.2))
        await wait_until(lambda: arbiter.status()["free_gb"] == 2)
        state.reading = gpu.GpuReading(4, 12, 16, 0)
        assert await task == "ran"

    asyncio.run(run())


@pytest.mark.parametrize("reading", [gpu.GpuReading(15, 1, 16, 0), gpu.GpuReading(4, 12, 16, 50)])
def test_loaded_idle_model_yields_to_foreign_demand(runtime, reading):
    state, arbiter = runtime
    state.loaded = True

    async def run():
        monitor = asyncio.create_task(arbiter.monitor())
        try:
            await wait_until(lambda: arbiter.status()["state"] == "loaded_idle")
            state.reading = reading
            await wait_until(lambda: state.unloads == 1)
            assert arbiter.status()["last_reason"]["reason"] == "yield_foreign_demand"
        finally:
            monitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await monitor
            await arbiter.drain()

    asyncio.run(run())


def test_waiting_background_job_releases_for_foreign_demand_then_keeps_model_warm(runtime):
    state, arbiter = runtime
    state.loaded = True
    state.reading = gpu.GpuReading(12, 4, 16, 0)

    def score():
        assert state.unloads == 1
        state.loaded = True
        return "ran"

    async def run():
        task = asyncio.create_task(arbiter.run(score, priority="background", words=20))
        await wait_until(lambda: state.unloads == 1)
        assert not task.done()
        assert arbiter.status()["last_reason"]["reason"] == "yield_foreign_demand"
        state.reading = gpu.GpuReading(4, 12, 16, 0)
        assert await asyncio.wait_for(task, 1) == "ran"
        await arbiter.run(lambda: None, priority="background", words=20)
        assert state.unloads == 1
        assert state.loaded

    asyncio.run(run())


@pytest.mark.parametrize("priority", ["interactive", "background"])
def test_loaded_idle_model_uses_the_last_jobs_idle_timeout(runtime, monkeypatch, priority):
    state, arbiter = runtime
    timeout_setting = ("TRIBE_IDLE_UNLOAD_SECONDS" if priority == "interactive"
                       else "TRIBE_BACKGROUND_IDLE_UNLOAD_SECONDS")
    monkeypatch.setattr(gpu, "TRIBE_BACKGROUND_IDLE_UNLOAD_SECONDS", 600)
    monkeypatch.setattr(gpu, timeout_setting, 0.03)
    state.loaded = True

    async def run():
        await arbiter.run(lambda: None, priority=priority, words=20)
        assert state.loaded
        monitor = asyncio.create_task(arbiter.monitor())
        try:
            await wait_until(lambda: state.unloads == 1)
            assert arbiter.idle_seconds >= 0.03
            assert arbiter.status()["last_reason"]["reason"] == "idle_timeout"
        finally:
            monitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await monitor
            await arbiter.drain()

    asyncio.run(run())


def test_background_wait_expires_or_cancels_without_claiming_a_slot(runtime, monkeypatch):
    state, arbiter = runtime
    state.reading = gpu.GpuReading(15, 1, 16, 0)
    monkeypatch.setattr(gpu, "TRIBE_BACKGROUND_MAX_WAIT_SECONDS", 0.05)

    def must_not_run():
        pytest.fail("A cancelled or timed-out job started")

    async def run():
        task = asyncio.create_task(arbiter.run(must_not_run, priority="background", words=20))
        await wait_until(lambda: arbiter.status()["queue"]["background"] == 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        with pytest.raises(gpu.GpuBusyError):
            await arbiter.run(must_not_run, priority="background", words=20)
        assert arbiter.status()["last_reason"]["reason"] == "gpu_busy"
        assert arbiter.status()["queue"] == {"interactive": 0, "background": 0}
        state.reading = gpu.GpuReading(4, 12, 16, 0)
        assert await arbiter.run(lambda: "ran", priority="background", words=20) == "ran"

    asyncio.run(run())


def test_reader_runs_off_loop_and_fails_open_with_one_log(monkeypatch, caplog):
    event_loop_thread = threading.get_ident()
    reader_threads = []

    def unavailable(*args, **kwargs):
        reader_threads.append(threading.get_ident())
        assert kwargs["timeout"] == 2
        raise subprocess.TimeoutExpired(args[0], 2)

    monkeypatch.setattr(subprocess, "run", unavailable)
    monkeypatch.setattr(gpu, "TRIBE_GPU_SAMPLE_SECONDS", 0.01)
    arbiter = gpu.GpuArbiter(reader=gpu.read_nvidia_smi, is_loaded=lambda: False,
                             reserved_gb=lambda: 0, unload_model=lambda: None)

    async def run():
        monitor = asyncio.create_task(arbiter.monitor())
        try:
            await wait_until(lambda: len(reader_threads) >= 2)
            assert await arbiter.run(lambda: "ran", priority="background", words=20) == "ran"
            assert arbiter.status()["state"] == "unknown"
        finally:
            monitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await monitor
            await arbiter.drain()

    with caplog.at_level(logging.INFO):
        asyncio.run(run())
    assert event_loop_thread not in reader_threads
    assert caplog.text.count("GPU telemetry unavailable") == 1


def test_reader_converts_mib_from_device_wide_query(monkeypatch):
    command = []

    def read(args, **kwargs):
        command.extend(args)
        return SimpleNamespace(stdout="2048, 14336, 16384, 90\n")

    monkeypatch.setattr(subprocess, "run", read)
    assert gpu.read_nvidia_smi() == gpu.GpuReading(2, 14, 16, 90)
    assert "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu" in command


def test_availability_rolls_seven_days_into_istanbul_hours_with_bounded_storage(caplog):
    sampler = gpu._Availability(interval=3600)
    start = datetime(2026, 12, 1, 20, tzinfo=timezone.utc).timestamp()
    free, busy = gpu.GpuReading(4, 12, 16, 0), gpu.GpuReading(15, 1, 16, 95)
    with caplog.at_level(logging.INFO):
        sampler.record(start, free, False)
        sampler.record(start + 30, busy, True)
        sampler.record(start + 3600, None, False)
    assert caplog.text.count("GPU availability hour=") == 1
    assert "2026-12-01T23:00:00+03:00" in caplog.text
    assert "'sample_count': 2" in caplog.text
    summary = sampler.status(start + 3600)
    assert summary["hours"]["23"] == {"sample_count": 2, "free_share": .5, "foreign_compute_share": .5}
    assert summary["hours"]["00"]["sample_count"] == 0
    assert sampler.status(start + gpu.WEEK_SECONDS)["hours"]["23"]["sample_count"] == 1

    for i in range(2000):
        sampler.record(start + gpu.WEEK_SECONDS + i, free, False)
    summary = sampler.status(start + gpu.WEEK_SECONDS + 2000)
    assert len(sampler.samples) <= 169
    assert sum(hour["sample_count"] for hour in summary["hours"].values()) == len(sampler.samples)
    assert len(summary["hours"]) == 24


def test_monitor_samples_idle_time_and_ignores_own_job_utilization(runtime, monkeypatch):
    state, arbiter = runtime
    monkeypatch.setattr(gpu, "TRIBE_GPU_SAMPLE_SECONDS", 0.01)
    state.reading = gpu.GpuReading(4, 12, 16, 80)
    started, finish = threading.Event(), threading.Event()

    def score():
        started.set()
        assert finish.wait(2)

    def samples():
        return arbiter.status()["availability"]["hours"].values()

    async def run():
        monitor = asyncio.create_task(arbiter.monitor())
        task = None
        try:
            await wait_until(lambda: any(hour["foreign_compute_share"] == 1 for hour in samples()))
            task = asyncio.create_task(arbiter.run(score, priority="interactive", words=20))
            await wait_until(started.is_set)
            assert arbiter.status()["state"] == "loading"
            state.loaded = True
            assert arbiter.status()["state"] == "running"
            assert (await arbiter.unload("test"))["reason"] == "score_in_progress"
            await wait_until(lambda: any(hour["foreign_compute_share"] is not None
                                         and hour["foreign_compute_share"] < 1 for hour in samples()))
            assert state.unloads == 0
        finally:
            finish.set()
            if task is not None:
                await task
            monitor.cancel()
            with pytest.raises(asyncio.CancelledError):
                await monitor
            await arbiter.drain()

    asyncio.run(run())


def test_monitor_counts_own_reservation_as_available(runtime):
    state, arbiter = runtime
    state.loaded = True
    state.reserved = 4
    state.reading = gpu.GpuReading(11, 5, 16, 0)

    async def run():
        monitor = asyncio.create_task(arbiter.monitor())
        try:
            await wait_until(lambda: any(hour["sample_count"] for hour in arbiter.status()["availability"]["hours"].values()))
            sampled = next(hour for hour in arbiter.status()["availability"]["hours"].values() if hour["sample_count"])
            assert sampled["free_share"] == 1
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("error, reason", [
    (gpu.GpuBusyError, "gpu_busy"), (gpu.GpuOutOfMemoryError, "gpu_oom"),
    (gpu.ScoreQueueTimeoutError, "queue_timeout"), (gpu.ScoreRunTimeoutError, "timeout"),
])
def test_arbiter_errors_use_pitch_error_contract(error, reason):
    assert isinstance(error(), PitchError)
    assert error().reason == reason
