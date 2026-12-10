"""A reused PID cannot retain an older persisted cache claim."""
from pathlib import Path
import subprocess
import sys
import time

import pytest

from tribe_service import engine


def test_inflight_claim_belongs_to_current_process(tmp_path, monkeypatch):
    pytest.importorskip("exca")
    from exca.cachedict.inflight import InflightRegistry, WorkerInfo

    if not Path("/proc/self/stat").is_file():
        pytest.skip("Process start times require Linux procfs.")

    # Restore the process-wide patch when this test ends.
    monkeypatch.setattr(WorkerInfo, "is_alive", WorkerInfo.is_alive)
    if not hasattr(WorkerInfo, "_pitchscore_identity_patched"):
        monkeypatch.setattr(WorkerInfo, "_pitchscore_identity_patched", False, raising=False)

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        old_claim = WorkerInfo(pid=child.pid, claimed_at=1.0)
        if not WorkerInfo._pitchscore_identity_patched:
            assert old_claim.is_alive()
        engine._patch_exca_inflight_worker_identity()
        patched = WorkerInfo.is_alive
        engine._patch_exca_inflight_worker_identity()
        assert WorkerInfo.is_alive is patched
        assert not old_claim.is_alive()
        assert WorkerInfo(pid=child.pid, claimed_at=time.time()).is_alive()
        assert WorkerInfo(pid=child.pid, claimed_at=None).is_alive()

        def unreadable(*args, **kwargs):
            raise PermissionError

        with monkeypatch.context() as procfs:
            procfs.setattr(Path, "read_text", unreadable)
            assert WorkerInfo(pid=child.pid, claimed_at=time.time()).is_alive()

        registry = InflightRegistry(tmp_path)
        try:
            registry._connect().execute(
                "INSERT INTO inflight VALUES (?, ?, NULL, NULL, ?)", ("stale-pitch", child.pid, 1.0),
            )
            started = time.monotonic()
            assert registry.wait_for_inflight(["stale-pitch"]) == ["stale-pitch"]
            assert time.monotonic() - started < 2
            assert registry.get_inflight(["stale-pitch"]) == {}
        finally:
            registry.close()
    finally:
        child.terminate()
        child.wait(timeout=5)
