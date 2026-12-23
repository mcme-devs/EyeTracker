"""Camera readings and the advice before calibration."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from eye_tracker.image_quality import CameraReading, ReadinessMonitor, read_camera

GOOD = CameraReading(
    fps=30.0, frame_brightness=90.0, face_brightness=140.0, background_brightness=80.0, noise=0.8, glare=0.0,
    eye_span=0.1, edge_gap=0.2,
)


def _states(reading: CameraReading) -> dict[str, tuple[bool, str]]:
    monitor = ReadinessMonitor()
    for _ in range(ReadinessMonitor.WINDOW):
        monitor.add(reading)
    states = monitor.states()
    assert len(states) == ReadinessMonitor.ROW_COUNT
    return {s.name: (s.ok, s.text) for s in states}


def test_good_image_has_no_advice() -> None:
    assert all(ok for ok, _text in _states(GOOD).values())


@pytest.mark.parametrize(
    "change, topic, advice",
    [
        ({"face_brightness": 40.0}, "Işık", "Önüne bir ışık koy"),
        ({"face_brightness": 230.0}, "Işık", "aşırı parlak"),
        ({"face_brightness": 82.0, "background_brightness": 150.0}, "Işık", "perdeyi çek"),
        ({"noise": 4.7}, "Işık", "karıncalı"),
        ({"eye_span": 0.05}, "Mesafe", "yaklaş"),
        ({"eye_span": 0.25}, "Mesafe", "geriye çekil"),
        ({"edge_gap": -0.01}, "Yüz", "kadrajdan"),
        ({"glare": 0.2}, "Yüz", "parlama"),
        ({"fps": 12.0}, "Kamera", "12 kare"),
    ],
)
def test_each_problem_gets_its_own_advice(change: dict[str, float], topic: str, advice: str) -> None:
    states = _states(replace(GOOD, **change))
    assert not states[topic][0] and advice in states[topic][1]
    assert all(ok for name, (ok, _text) in states.items() if name != topic)


def test_dark_room_without_a_face_asks_for_light() -> None:
    states = _states(CameraReading(fps=30.0, frame_brightness=8.0))
    assert not states["Yüz"][0] and "çok karanlık" in states["Işık"][1]


def test_single_bad_frame_does_not_change_the_advice() -> None:
    monitor = ReadinessMonitor()
    for _ in range(8):
        monitor.add(GOOD)
    monitor.add(CameraReading(fps=30.0, frame_brightness=90.0))
    monitor.add(replace(GOOD, face_brightness=10.0))
    assert monitor.face_visible and all(state.ok for state in monitor.states())


def _landmarks(x0: float, x1: float, y0: float, y1: float) -> list[SimpleNamespace]:
    points = [SimpleNamespace(x=(x0 + x1) / 2, y=(y0 + y1) / 2) for _ in range(478)]
    points[0], points[1] = SimpleNamespace(x=x0, y=y0), SimpleNamespace(x=x1, y=y1)
    w, eye_y = x1 - x0, y0 + 0.4 * (y1 - y0)
    for i, share in ((33, 0.2), (133, 0.4), (159, 0.3), (145, 0.3), (362, 0.6), (263, 0.8), (386, 0.7), (374, 0.7)):
        points[i] = SimpleNamespace(x=x0 + share * w, y=eye_y)
    return points


def test_reading_measures_face_background_and_framing() -> None:
    frame = np.full((1080, 1920, 3), 200, np.uint8)
    frame[270:810, 768:1152] = 60  # face
    reading = read_camera(frame, _landmarks(0.4, 0.6, 0.25, 0.75), 25.0)
    assert reading.face_brightness == pytest.approx(60, abs=1)
    assert reading.background_brightness == pytest.approx(200, abs=1)
    assert reading.eye_span == pytest.approx(0.12, abs=1e-6)
    assert reading.edge_gap == pytest.approx(0.25)
    assert reading.noise == 0.0 and reading.glare == 0.0

    noisy = np.clip(frame + np.random.default_rng(0).normal(0, 6, frame.shape[:2])[..., None], 0, 255)
    noise = read_camera(noisy.astype(np.uint8), _landmarks(0.4, 0.6, 0.25, 0.75), 25.0).noise
    assert noise == pytest.approx(6, abs=0.6)


@pytest.mark.parametrize("box", [(-0.2, 0.1, 0.2, 0.8), (0.9, 1.3, 0.2, 0.8), (-0.3, 1.3, -0.3, 1.4), (1.1, 1.4, 1.1, 1.4)])
def test_face_partly_or_fully_outside_the_image_is_read(box: tuple[float, float, float, float]) -> None:
    reading = read_camera(np.zeros((480, 640, 3), np.uint8), _landmarks(*box), 30.0)
    assert reading.edge_gap < 0


def test_every_advice_fits_its_line() -> None:
    from PyQt6.QtGui import QFont, QFontMetrics
    from PyQt6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    font = QFont()
    font.setPixelSize(14)
    problems = (
        {"face_brightness": 40.0}, {"face_brightness": 230.0}, {"face_brightness": 82.0, "background_brightness": 150.0},
        {"noise": 4.7}, {"eye_span": 0.05}, {"eye_span": 0.25}, {"edge_gap": -0.01}, {"glare": 0.2}, {"fps": 12.0},
    )
    texts = [text for change in problems for _ok, text in _states(replace(GOOD, **change)).values()]
    assert max(QFontMetrics(font).horizontalAdvance(text) for text in texts) <= 440
