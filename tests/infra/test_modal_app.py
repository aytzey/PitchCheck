from pathlib import Path
from unittest.mock import patch

import pytest


def test_modal_web_wiring(monkeypatch):
    modal = pytest.importorskip("modal")
    monkeypatch.delenv("PITCHSERVER_MODAL_GPU", raising=False)
    monkeypatch.delenv("PITCHSERVER_MODAL_SCALEDOWN", raising=False)

    dockerfile = Path(__file__).resolve().parents[2] / "tribe_service" / "Dockerfile.server"
    base_image = next(
        line.removeprefix("ARG TRIBE_BASE_IMAGE=")
        for line in dockerfile.read_text().splitlines()
        if line.startswith("ARG TRIBE_BASE_IMAGE=")
    )
    assert "@sha256:" in base_image

    with (
        patch.object(modal.Image, "from_registry", wraps=modal.Image.from_registry) as from_registry,
        patch.object(modal.App, "function", autospec=True, side_effect=modal.App.function) as register,
    ):
        from deploy import modal_app

    from_registry.assert_called_once_with(base_image, platform="linux/amd64")
    (web_options,) = (
        call.kwargs for call in register.call_args_list if call.kwargs.get("image") is modal_app.web_image
    )
    assert web_options["gpu"] == ["L4", "A10"]
    assert web_options["max_containers"] == 1
    assert {path: repr(volume) for path, volume in web_options["volumes"].items()} == {
        "/models": "modal.Volume.from_name('pitchserver-models')",
        "/auth": "modal.Volume.from_name('pitchserver-auth')",
    }
    assert [repr(secret) for secret in web_options["secrets"]] == [
        "modal.Secret.from_name('pitchserver-runtime')",
    ]
