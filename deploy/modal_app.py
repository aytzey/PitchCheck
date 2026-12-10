"""Modal deployment for the existing PitchServer web service."""

import os
import subprocess
from pathlib import Path

import modal


BASE_IMAGE = "ghcr.io/aytzey/pitchcheck-tribe@sha256:6b7f32e7b932c3645f9ddbdc1e932c1101a028b6d4ac8818ab51ac5bf2d26768"
HUB_CACHE = "/models/huggingface/hub"
SERVER_PORT = 8090

app = modal.App("pitchserver")
runtime_image = modal.Image.from_registry(BASE_IMAGE, platform="linux/amd64")
web_image = runtime_image.workdir("/app").add_local_dir(
    Path(__file__).resolve().parents[1] / "tribe_service",
    remote_path="/app/tribe_service",
    copy=True,
    ignore=[".env", ".env.*", "__pycache__", "rust_core/target"],
)
models = modal.Volume.from_name("pitchserver-models", create_if_missing=True, version=2)
auth = modal.Volume.from_name("pitchserver-auth", create_if_missing=True, version=2)
runtime_secret = modal.Secret.from_name("pitchserver-runtime")

# Keep in sync with deploy/pitchserver.compose.yml.
SERVICE_ENV = {
    "TRIBE_MODEL_ID": "facebook/tribev2",
    "TRIBE_DEVICE": "cuda",
    "TRIBE_TEXT_DEVICE": "cuda",
    "TRIBE_TEXT_BATCH_SIZE": "4",
    "TRIBE_TEXT_INPUT_MODE": "direct",
    "TRIBE_CACHE_DIR": "/models",
    "HF_HOME": "/models/huggingface",
    "HUGGINGFACE_HUB_CACHE": HUB_CACHE,
    "XDG_CACHE_HOME": "/models/.cache",
    "HF_HUB_OFFLINE": "1",
    "TRIBE_CUDA_MEMORY_LIMIT_GB": "10",
    "TRIBE_PREDICTION_CACHE_SIZE": "8",
    "TRIBE_PREDICTION_CACHE_MAX_BYTES": "67108864",
    "TRIBE_MAX_SCORE_CONCURRENCY": "1",
    "TRIBE_MAX_LLM_CONCURRENCY": "2",
    "TRIBE_SCORE_QUEUE_TIMEOUT_SECONDS": "5",
    "TRIBE_SCORE_TIMEOUT_SECONDS": "900",
    "TRIBE_LLM_TIMEOUT_SECONDS": "180",
    "TRIBE_IDLE_UNLOAD_SECONDS": "600",
    "TRIBE_OOM_FALLBACK_TEXT_DEVICE": "none",
    "TRIBE_ACCELERATE_MAX_GPU_MEMORY_GB": "auto",
    "TRIBE_ACCELERATE_MAX_CPU_MEMORY_GB": "8",
    "TRIBE_ACCELERATE_OFFLOAD_FOLDER": "/models/offload",
    "TRIBE_ALLOW_MOCK": "0",
    "PITCHSERVER_AUTH_REQUIRED": "1",
    "PITCHSERVER_AUTH_FILE": "/auth/pitchserver_auth.json",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "TOKENIZERS_PARALLELISM": "false",
}


@app.function(
    image=web_image,
    volumes={"/models": models, "/auth": auth},
    secrets=[runtime_secret],
    env=SERVICE_ENV,
    # Ordered fallbacks: L4 capacity runs out at times; A10 also has bfloat16.
    gpu=os.getenv("PITCHSERVER_MODAL_GPU", "L4,A10").split(","),
    cpu=2.0,
    memory=10 * 1024,
    min_containers=0,
    max_containers=1,
    scaledown_window=int(os.getenv("PITCHSERVER_MODAL_SCALEDOWN", "300")),
    timeout=1200,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(SERVER_PORT, startup_timeout=120)
def web():
    # Match the CMD in tribe_service/Dockerfile.server.
    subprocess.Popen([
        "uvicorn", "tribe_service.app:app", "--host", "0.0.0.0", "--port", str(SERVER_PORT),
        "--limit-concurrency", "32", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "30",
    ])


@app.function(
    image=runtime_image,
    volumes={"/models": models},
    env={"HF_HUB_OFFLINE": "0"},
    timeout=1800,
)
def fetch_models():
    from huggingface_hub import snapshot_download

    for repo_id in (SERVICE_ENV["TRIBE_MODEL_ID"], "NousResearch/Hermes-3-Llama-3.2-3B"):
        snapshot = Path(snapshot_download(repo_id, cache_dir=HUB_CACHE))
        size = sum(path.stat().st_size for path in snapshot.rglob("*") if path.is_file())
        print(f"{repo_id}: {size:,} bytes ({size / 1024**3:.2f} GiB)")
    models.commit()
