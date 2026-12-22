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


def test_linux_defaults_qt_platform_to_xcb() -> None:
    from eye_tracker.main import configure_qt_platform

    env: dict[str, str] = {}
    configure_qt_platform(env, "linux")
    assert env == {"QT_QPA_PLATFORM": "xcb"}


def test_user_chosen_qt_platform_is_kept() -> None:
    from eye_tracker.main import configure_qt_platform

    env = {"QT_QPA_PLATFORM": "wayland"}
    configure_qt_platform(env, "linux")
    assert env == {"QT_QPA_PLATFORM": "wayland"}


def test_windows_qt_platform_untouched() -> None:
    from eye_tracker.main import configure_qt_platform

    env: dict[str, str] = {}
    configure_qt_platform(env, "win32")
    assert env == {}


def test_linux_overlay_bypasses_window_manager_placement() -> None:
    from PyQt6.QtCore import Qt

    from eye_tracker.ui.overlay_window import overlay_window_flags

    bypass = Qt.WindowType.X11BypassWindowManagerHint
    assert overlay_window_flags("linux") & bypass
    assert overlay_window_flags("win32") == overlay_window_flags("linux") & ~bypass
