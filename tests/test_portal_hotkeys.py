"""Linux portal hotkeys: failure paths stay quiet, activations reach the callbacks."""

from __future__ import annotations

import sys

import pytest
from PyQt6.QtCore import QCoreApplication

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux portal only")


def _app() -> QCoreApplication:
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_missing_session_bus_reports_status_without_crashing(monkeypatch: pytest.MonkeyPatch) -> None:
    from eye_tracker.ui.portal_hotkeys import PortalHotkeyManager

    app = _app()
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent/eyetracker-test-bus")
    statuses: list[str] = []
    mgr = PortalHotkeyManager()
    mgr.status_changed.connect(statuses.append)
    mgr.register_all({"toggle-overlay": lambda: None})
    mgr.wait_started(5.0)
    app.processEvents()
    mgr.unregister_all()
    assert len(statuses) == 1
    assert "kullanılamıyor" in statuses[0]


def test_declined_binding_reports_status(monkeypatch: pytest.MonkeyPatch) -> None:
    from eye_tracker.ui import portal_hotkeys

    calls: list[str] = []

    def fake_request(_conn, _addr, method, _sig, _body, _timeout):
        calls.append(method)
        if method == "CreateSession":
            return 0, {"session_handle": ("s", "/org/freedesktop/portal/desktop/session/1_2/x")}
        return 1, {}  # user cancelled the approval dialog

    class _Conn:
        def close(self) -> None:
            pass

    monkeypatch.setattr(portal_hotkeys, "_request", fake_request)
    monkeypatch.setattr(portal_hotkeys, "_call", lambda *a, **k: None)
    app = _app()
    statuses: list[str] = []
    mgr = portal_hotkeys.PortalHotkeyManager(connect=_Conn)
    mgr.status_changed.connect(statuses.append)
    mgr.register_all({})
    mgr.wait_started(5.0)
    app.processEvents()
    assert calls == ["CreateSession", "BindShortcuts"]
    assert len(statuses) == 1 and "reddedildi" in statuses[0]


def test_activation_runs_callback_on_main_thread() -> None:
    from eye_tracker.ui.portal_hotkeys import PortalHotkeyManager

    app = _app()
    fired: list[str] = []
    mgr = PortalHotkeyManager()
    mgr._callbacks = {"toggle-overlay": lambda: fired.append("toggle"), "pause": lambda: fired.append("pause")}
    mgr._activated.emit("toggle-overlay")
    mgr._activated.emit("unknown")
    app.processEvents()
    assert fired == ["toggle"]


def test_shortcut_triggers_match_windows_defaults() -> None:
    from eye_tracker.ui.portal_hotkeys import SHORTCUTS

    assert {sid: trigger.upper() for sid, _, trigger in SHORTCUTS} == {
        "toggle-overlay": "CTRL+SHIFT+E",
        "calibrate": "CTRL+SHIFT+C",
        "pause": "CTRL+SHIFT+P",
        "recenter": "CTRL+SHIFT+R",
    }


def test_desktop_entry_points_at_launcher(tmp_path) -> None:
    from eye_tracker.ui.portal_hotkeys import APP_ID, ensure_desktop_entry

    target = tmp_path / "applications" / f"{APP_ID}.desktop"
    ensure_desktop_entry(target)
    text = target.read_text(encoding="utf-8")
    assert "Name=EyeTracker Overlay" in text
    assert 'baslat.sh"' in text
    mtime = target.stat().st_mtime_ns
    ensure_desktop_entry(target)
    assert target.stat().st_mtime_ns == mtime  # unchanged content is not rewritten
