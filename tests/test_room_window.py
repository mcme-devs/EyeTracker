"""Rooms through the real windows: what the host's screen shows for each guest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtWidgets import QApplication
import pytest

pytest.importorskip("iroh")

from eye_tracker import room_link  # noqa: E402
from eye_tracker.config import AppConfig  # noqa: E402
from eye_tracker.gaze_model import GazeCalibrator  # noqa: E402
from eye_tracker.room import Peer, RoomState  # noqa: E402
from eye_tracker.ui import main_window  # noqa: E402
from eye_tracker.ui.main_window import MainWindow  # noqa: E402
from test_room_link import LocalNetwork, wait  # noqa: E402


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    network = LocalNetwork()
    monkeypatch.setattr(main_window, "enumerate_cameras", lambda: [(0, "Kamera 0")])
    monkeypatch.setattr(main_window, "ROOM_PATH", tmp_path / "room.json")
    monkeypatch.setattr(room_link, "Network", lambda: network)
    monkeypatch.setattr(AppConfig, "load", classmethod(lambda cls: cls()))
    monkeypatch.setattr(AppConfig, "save", lambda self: None)
    monkeypatch.setattr(GazeCalibrator, "load", lambda self: False)
    monkeypatch.setattr(MainWindow, "_setup_hotkeys", lambda self: setattr(self, "_hotkeys", None))
    monkeypatch.setattr(main_window.EyeTrackerThread, "start", lambda self: None)
    opened: list[MainWindow] = []

    def new() -> MainWindow:
        win = MainWindow(app)
        win.show()
        opened.append(win)
        return win

    yield new
    for win in opened:
        win._shutdown()
        win.hide()


def click(win: MainWindow, text: str) -> None:
    buttons = [b for b in win._room_panel.findChildren(main_window.QWidget) if getattr(b, "text", str)() == text]
    assert len(buttons) == 1, text
    buttons[0].click()


def open_and_join(windows: Any) -> tuple[MainWindow, MainWindow]:
    host, guest = windows(), windows()
    host._room_panel._name.setText("Eyo")
    click(host, "Oda aç")
    wait(lambda: host._room_state.phase == "open")
    guest._room_panel._name.setText("Mert")
    guest._room_panel._code.setText(host._room_panel._shown_code.text())
    click(guest, "Odaya katıl")
    wait(lambda: guest._room_state.phase == "open" and host._overlay._guests)
    return host, guest


def test_guest_look_moves_a_named_marker_on_the_host(windows: Any) -> None:
    host, guest = open_and_join(windows)
    (marker,) = host._overlay._guests.values()
    assert marker.name == "Mert" and host._overlay.own.name == "Eyo"
    assert marker._color != host._overlay.own._color

    wait(lambda: (guest._on_gaze_updated(0.2, 0.8, True, False), marker._face_detected)[1])
    assert (marker._target_x, marker._target_y) == pytest.approx((0.2, 0.8), abs=1e-3)
    wait(lambda: (guest._on_gaze_updated(0.5, 0.5, False, False), not marker._face_detected)[1])


def test_guest_screen_with_another_shape_is_corrected(windows: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    host, guest = open_and_join(windows)
    (marker,) = host._overlay._guests.values()
    width, height = host._screen_size()
    monkeypatch.setattr(guest, "_screen_size", lambda: (width * 2, height))  # bars left and right
    wait(lambda: (guest._on_gaze_updated(0.375, 0.5, True, False), marker._face_detected)[1])
    assert marker._target_x == pytest.approx(0.25, abs=1e-3)
    wait(lambda: (guest._on_gaze_updated(0.05, 0.5, True, False), not marker._face_detected)[1])


def test_guest_marker_is_hidden_only_while_in_the_room(windows: Any) -> None:
    host, guest = open_and_join(windows)
    assert not guest._overlay.isVisible() and host._overlay.isVisible()
    guest.toggle_overlay()
    assert guest._overlay.isVisible() and guest._config.overlay_enabled
    guest.toggle_overlay()
    click(guest, "Odadan ayrıl")
    wait(lambda: guest._room is None and not host._overlay._guests)
    assert guest._overlay.isVisible() and host._overlay.own.name == ""


def test_host_can_hide_their_own_marker_and_keep_the_guests(windows: Any) -> None:
    host, _guest = open_and_join(windows)
    host.toggle_overlay()
    assert host._overlay.isVisible() and host._overlay.own not in host._overlay._points()
    host._calibrating = True
    host._refresh_overlay()
    assert not host._overlay.isVisible()  # nothing may distract during calibration
    host._calibrating = False


def test_changing_page_does_not_focus_a_button(windows: Any) -> None:
    win = windows()
    win._tabs[1].click()
    win._room_panel._code.setFocus()
    win._room_panel.show_state(RoomState(role="host", phase="open", code="x", peers=(Peer("a", "Ada", "#C084FC"),)), "")
    focused = QApplication.focusWidget()
    assert not isinstance(focused, main_window.QWidget) or not hasattr(focused, "click")


def test_joining_needs_a_name_and_a_valid_code(windows: Any) -> None:
    win = windows()
    click(win, "Odaya katıl")
    assert "adını" in win._room_panel._error.text() and win._room is None
    win._room_panel._name.setText("Mert")
    win._room_panel._code.setText("merhaba")
    click(win, "Odaya katıl")
    assert "oda kodu değil" in win._room_panel._error.text() and win._room is None


def test_markup_in_a_name_is_shown_as_text(windows: Any) -> None:
    win = windows()
    name = "<img src=//a.co/x>"
    win._on_room_changed(RoomState(role="host", phase="open", code="x"))
    win._on_room_changed(RoomState(role="host", phase="open", code="x", peers=(Peer("a", name, "#C084FC"),)))
    assert "<img" not in win._room_panel._rows[0]._name.toolTip()
    win._room_panel.show_state(RoomState(role="guest", phase="open", host_name=name), "Ekran 1")
    plain = main_window.Qt.TextFormat.PlainText
    for shown in (win._room_panel._rows[0]._name, win._room_panel._guest_title, win._status_title):
        assert "<img" in shown.text() and shown.textFormat() == plain
