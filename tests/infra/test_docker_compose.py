import json
import os
import subprocess
from pathlib import Path


def test_docker_compose_config_valid():
    """docker compose config should validate without errors."""
    env = {**os.environ, "SCORE_API_KEY": os.environ.get("SCORE_API_KEY", "test-compose-secret")}
    result = subprocess.run(
        ["docker", "compose", "config", "--quiet"],
        cwd=os.path.join(os.path.dirname(__file__), "..", ".."),
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, f"docker compose config failed: {result.stderr}"


def test_pitchserver_gpu_service_has_lower_os_priority(tmp_path):
    env_file = tmp_path / "service.env"
    env_file.touch()
    result = subprocess.run(
        ["docker", "compose", "-f", "deploy/pitchserver.compose.yml", "config", "--format", "json"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
        env={
            **os.environ,
            "PITCHSERVER_IMAGE": "pitchserver:test",
            "PITCHSERVER_ENV_FILE": str(env_file),
            "PITCHSERVER_HOST": "pitchserver.example.com",
        },
    )
    assert result.returncode == 0, f"docker compose config failed: {result.stderr}"
    service = json.loads(result.stdout)["services"]["tribe"]
    assert service["cpu_shares"] == 128
    assert service["oom_score_adj"] == 500
    for router in ("pitchserver", "pitchserver-http"):
        assert service["labels"][f"traefik.http.routers.{router}.rule"] == "Host(`pitchserver.example.com`)"
