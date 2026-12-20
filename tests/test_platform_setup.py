"""Platform-specific installation and startup checks."""

from __future__ import annotations

import sys

import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only dependency")
def test_linux_install_provides_webgpu_provider() -> None:
    import onnxruntime as ort

    assert "WebGpuExecutionProvider" in ort.get_available_providers()


def test_linux_launcher_is_executable_and_valid_bash() -> None:
    import os
    import subprocess
    from pathlib import Path

    launcher = Path(__file__).resolve().parents[1] / "baslat.sh"
    assert os.access(launcher, os.X_OK)
    subprocess.run(["bash", "-n", str(launcher)], check=True)
    assert ".venv/bin/python run.py" in launcher.read_text(encoding="utf-8")
