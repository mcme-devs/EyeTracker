"""Calibration must open on the chosen monitor even if the window manager picks another."""

from __future__ import annotations

from PyQt6.QtCore import QRect
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
import pytest

from eye_tracker.gaze_model import GazeCalibrator
from eye_tracker.ui.calibration_window import CalibrationWindow


@pytest.fixture
def app():
    yield QApplication.instance() or QApplication([])


def _wait_placed(win: CalibrationWindow, timeout_ms: int) -> bool:
    for _ in range(timeout_ms // 10):
        if win._placed:
            return True
        QTest.qWait(10)
    return win._placed


class _MisplacedWindow(CalibrationWindow):
    """Reports another monitor's geometry for the first `misplaced` fullscreen attempts."""

    PLACEMENT_INTERVAL_MS = 5
    misplaced = 1
    fullscreen_calls = 0

    def showFullScreen(self) -> None:
        self.fullscreen_calls += 1
        super().showFullScreen()

    def geometry(self) -> QRect:
        if self.isFullScreen() and self.fullscreen_calls <= self.misplaced:
            return self._target_geometry.translated(5000, 0)
        return super().geometry()


def test_retries_until_fullscreen_on_target_monitor(app, monkeypatch) -> None:
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "xcb"))
    win = _MisplacedWindow(app.primaryScreen(), GazeCalibrator())
    win.start()
    assert not win._timer.isActive()  # targets must not run while the window is moving
    assert _wait_placed(win, 2000)
    assert win.fullscreen_calls == 2
    assert win.geometry() == app.primaryScreen().geometry()
    assert win._timer.isActive()
    win.close()


def test_starts_anyway_when_the_window_manager_never_complies(app, monkeypatch) -> None:
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "xcb"))
    win = _MisplacedWindow(app.primaryScreen(), GazeCalibrator())
    win.misplaced = 10_000
    win.start()
    assert _wait_placed(win, 3000)
    assert win.isFullScreen() and win._timer.isActive()
    win.close()


def test_other_platforms_go_fullscreen_directly(app, monkeypatch) -> None:
    monkeypatch.setattr(QGuiApplication, "platformName", staticmethod(lambda: "windows"))
    win = CalibrationWindow(app.primaryScreen(), GazeCalibrator())
    win.start()
    assert win._placed and win.isFullScreen() and not win._placement_timer.isActive()
    win.close()
