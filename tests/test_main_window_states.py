"""Control panel states: errors stay put, notices survive frames, colors stay readable."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication
import pytest

from eye_tracker.config import COLOR_PRESETS, AppConfig
from eye_tracker.gaze_model import GazeCalibrator
from eye_tracker.ui import main_window, theme
from eye_tracker.ui.main_window import MainWindow


@pytest.fixture
def window(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(main_window, "enumerate_cameras", lambda: [(0, "Kamera 0")])
    monkeypatch.setattr(AppConfig, "load", classmethod(lambda cls: cls()))
    monkeypatch.setattr(AppConfig, "save", lambda self: None)
    monkeypatch.setattr(GazeCalibrator, "load", lambda self: False)
    monkeypatch.setattr(MainWindow, "_setup_hotkeys", lambda self: setattr(self, "_hotkeys", None))
    monkeypatch.setattr(main_window.EyeTrackerThread, "start", lambda self: None)
    win = MainWindow(app)
    win.show()
    yield win
    win._shutdown()
    win.hide()


def _track(win: MainWindow) -> None:
    win._on_status_changed("ready", "Kamera 0 bağlandı")
    win._on_gaze_updated(0.5, 0.5, True, False)


def test_error_offers_reconnect_and_ignores_automatic_retries(window: MainWindow) -> None:
    window._on_status_changed("error", "Kamera 0 açılamadı. Bağlantıyı kontrol et.")
    assert window._status_title.text() == "Kamera 0 açılamadı"
    assert window._camera_view._button.isVisible()
    window._on_status_changed("loading", "Kamera 0 açılıyor")
    assert window._status_title.text() == "Kamera 0 açılamadı"


def test_failed_model_load_restarts_the_tracker(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    starts: list[bool] = []
    window._tracker = SimpleNamespace(
        isRunning=lambda: False, start=lambda: starts.append(True), stop=lambda: None, wait=lambda ms: None
    )
    window._on_status_changed("error", "Model yüklenemedi: ağ yok")
    window._on_tracker_finished()
    assert "Model yüklenemedi" in window._camera_view._text.text()
    window._camera_view._button.click()
    assert starts == [True]
    assert window._status_title.text() == "Hazırlanıyor"


def test_notice_survives_incoming_frames(window: MainWindow) -> None:
    _track(window)
    window._show_notice("Merkez hizalandı")
    window._on_gaze_updated(0.5, 0.5, True, False)
    window._on_fps_updated(30.0)
    assert window._status_title.text() == "Merkez hizalandı"
    window._clear_notice()
    assert window._status_title.text() == "Takip ediliyor"


def test_camera_view_size_is_the_same_with_and_without_an_image(window: MainWindow) -> None:
    _track(window)
    QApplication.processEvents()
    waiting = window._camera_view.size()
    window._on_frame_ready(QImage(640, 360, QImage.Format.Format_RGB888))
    QApplication.processEvents()
    assert window._camera_view._image is not None
    assert window._camera_view.size() == waiting
    window._preview_toggle.setChecked(False)
    QApplication.processEvents()
    assert window._camera_view._image is None
    assert window._camera_view.size() == waiting


def test_style_and_color_are_selected_independently(window: MainWindow) -> None:
    swatches = window.findChildren(main_window.Swatch)
    window._tiles["ring"].click()
    swatches[0].click()
    assert window._config.overlay_style == "ring" and window._tiles["ring"].isChecked()
    assert window._config.overlay_color == swatches[0].color
    assert [s.isChecked() for s in swatches].count(True) == 1


def test_text_contrast_meets_wcag_aa() -> None:
    for surface in (theme.BASE, theme.RAISED, theme.FIELD, theme.FIELD_HOVER, theme.WELL):
        for color in (theme.TEXT, theme.TEXT_MUTED):
            assert theme.contrast(color, surface) >= 4.5, (color, surface)
    for color in (theme.OK, theme.WARN, theme.ERROR):
        assert theme.contrast(color, theme.BASE) >= 4.5
    for surface in (theme.BASE, theme.RAISED):
        assert theme.contrast(theme.LINE, surface) >= 3.0
    for _name, accent in COLOR_PRESETS.values():
        assert theme.contrast(theme.text_on(accent), accent) >= 4.5


def test_check_before_calibration_uses_the_camera_even_with_the_preview_off(window: MainWindow) -> None:
    window._preview_toggle.setChecked(False)
    window.start_calibration()
    tracker = window._tracker
    assert tracker._measure_camera and tracker._show_preview
    window._calibration_window._end_preparation()
    assert not tracker._measure_camera and not tracker._show_preview

    window._calibration_window._prepare()
    window._calibration_window.close()  # cancelled during the check
    assert not tracker._measure_camera and not tracker._show_preview and window._calibration_window is None
