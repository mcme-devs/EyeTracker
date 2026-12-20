"""Each platform loads only its own hotkey backend."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from eye_tracker.ui import win32_overlay
from eye_tracker.ui.main_window import MainWindow


def _stub() -> Any:
    calls: list[str] = []
    stub = SimpleNamespace(
        toggle_overlay=lambda: calls.append("toggle"),
        start_calibration=lambda: calls.append("calibrate"),
        toggle_pause=lambda: calls.append("pause"),
        recenter_gaze=lambda: calls.append("recenter"),
        _app=SimpleNamespace(installNativeEventFilter=lambda f: calls.append("filter")),
        _on_hotkey_status=lambda msg: None,
        calls=calls,
    )
    stub._hotkey_actions = lambda: MainWindow._hotkey_actions(stub)
    return stub


def test_windows_registers_win32_hotkeys_without_portal(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: list[tuple[int, int, int]] = []

    class _FakeWin32:
        HOTKEY_TOGGLE_OVERLAY = 101
        HOTKEY_CALIBRATE = 102
        HOTKEY_PAUSE = 103
        HOTKEY_RECENTER = 104

        def register(self, hk_id: int, mods: int, vk: int, cb: Any) -> bool:
            registered.append((hk_id, mods, vk))
            return True

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(win32_overlay, "GlobalHotkeyManager", _FakeWin32)
    monkeypatch.delitem(sys.modules, "eye_tracker.ui.portal_hotkeys", raising=False)
    stub = _stub()
    MainWindow._setup_hotkeys(stub)
    mods = win32_overlay.MOD_CONTROL | win32_overlay.MOD_SHIFT
    assert registered == [
        (101, mods, win32_overlay.VK_E),
        (102, mods, win32_overlay.VK_C),
        (103, mods, win32_overlay.VK_P),
        (104, mods, win32_overlay.VK_R),
    ]
    assert "filter" in stub.calls
    assert "eye_tracker.ui.portal_hotkeys" not in sys.modules


def test_linux_uses_portal_and_never_win32(monkeypatch: pytest.MonkeyPatch) -> None:
    from eye_tracker.ui import portal_hotkeys

    started: list[list[str]] = []

    class _FakePortal:
        def __init__(self) -> None:
            self.status_changed = SimpleNamespace(connect=lambda cb: None)

        def register_all(self, callbacks: dict[str, Any]) -> None:
            started.append(sorted(callbacks))

    def _no_win32(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("Win32 hotkeys must not be created on Linux")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(portal_hotkeys, "PortalHotkeyManager", _FakePortal)
    monkeypatch.setattr(win32_overlay, "GlobalHotkeyManager", _no_win32)
    stub = _stub()
    MainWindow._setup_hotkeys(stub)
    assert started == [["calibrate", "pause", "recenter", "toggle-overlay"]]
    assert "filter" not in stub.calls


def test_win32_helpers_are_inert_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert win32_overlay.apply_click_through_topmost(1234) is False
    assert win32_overlay.GlobalHotkeyManager().register(1, 0, 0x45, lambda: None) is False
