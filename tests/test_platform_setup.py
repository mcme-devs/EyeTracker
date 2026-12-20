"""Platform-specific installation and startup checks."""

from __future__ import annotations

import sys

import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux-only dependency")
def test_linux_install_provides_webgpu_provider() -> None:
    import onnxruntime as ort

    assert "WebGpuExecutionProvider" in ort.get_available_providers()
