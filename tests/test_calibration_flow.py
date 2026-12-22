"""A synthetic user goes through the calibration window: preparation, targets, repeats, check, result."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton
import pytest

from eye_tracker.gaze_model import (
    CHECK_TARGETS,
    CheckPoint,
    GazeCalibrator,
    GazeObservation,
    build_calibration_targets,
)
from eye_tracker.image_quality import CameraReading
from eye_tracker.ui import calibration_window
from eye_tracker.ui.calibration_window import CalibrationWindow

# Screen 70 x 40 cm at 65 cm.
_X, _Y = 70 / 65, 40 / 65
FRAME = 1 / 30


def observe(target: tuple[float, float], head: tuple[float, float], rng: np.random.Generator) -> GazeObservation:
    """Gaze angle is head angle plus eye angle; the features see the eye angle and the head angle."""
    yaw, pitch = head
    ex = math.atan((target[0] - 0.5) * _X) - yaw
    ey = math.atan((target[1] - 0.5) * _Y) - pitch
    features = np.array([0.16 * ex, 0.8 * ex, yaw, 0.05 * ey, 0.15 * ey, 0.5 * ey, pitch])
    features += rng.normal(0, [0.004, 0.03, 0.005, 0.002, 0.008, 0.02, 0.005])
    return GazeObservation(
        features=features,
        head_fwd_xy=(0.0, 0.0),
        nose_xy=(0.5, 0.5),
        blink_score=0.0,
        is_blinking=False,
        right_iris_xy=(0.4, 0.4),
        left_iris_xy=(0.6, 0.4),
        eye_corners_xy=[],
        head_yaw=yaw,
        head_pitch=pitch,
    )


class User:
    """Follows the instructions on a fake clock, 30 camera frames a second."""

    def __init__(self, win: CalibrationWindow, clock: list[float]) -> None:
        self.win, self.clock = win, clock
        self.rng = np.random.default_rng(3)
        self.looks_at: Callable[[], tuple[float, float]] = lambda: win._curr_pos
        self.follows = True  # turns the head towards the target after the eyes
        self.habit = 0.3  # usual share of the head in reaching a target

    def head(self) -> tuple[float, float]:
        share = self.habit
        if self.follows and self.win._current_step.kind == "look":
            share = 0.1 + 0.6 * len(self.win._samples) / self.win._current_step.samples_needed
        x, y = self.looks_at()
        # The resting pose is not zero: the camera is not level with the eyes.
        return 0.05 + share * math.atan((x - 0.5) * _X), -0.04 + share * math.atan((y - 0.5) * _Y)

    def frame(self) -> None:
        self.clock[0] += FRAME
        self.win._on_tick()
        self.win.on_observation(observe(self.looks_at(), self.head(), self.rng))

    def run(self, until: Callable[[], bool], limit: float = 200.0) -> None:
        end = self.clock[0] + limit
        while not until():
            assert self.clock[0] < end, f"stuck in {self.win._phase} at step {self.win._idx}"
            self.frame()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [100.0]
    monkeypatch.setattr(calibration_window.time, "perf_counter", lambda: now[0])
    return now


@pytest.fixture
def make(clock: list[float], monkeypatch: pytest.MonkeyPatch):
    app = QApplication.instance() or QApplication([])
    saves: list[GazeCalibrator] = []
    monkeypatch.setattr(GazeCalibrator, "save", lambda self, path=None: saves.append(self))
    monkeypatch.setattr(GazeCalibrator, "save_samples", lambda self, path=None: None)
    windows = []

    def build(calibrator: Optional[GazeCalibrator] = None, **kwargs) -> User:
        win = CalibrationWindow(app.primaryScreen(), calibrator or GazeCalibrator(), **kwargs)
        windows.append(win)
        win.show()
        user = User(win, clock)
        user.saves = saves
        return user

    yield build
    for win in windows:
        win.close()


def _finish(user: User) -> None:
    user.run(lambda: user.win._phase == "result")


def _click(win: CalibrationWindow, text: str) -> None:
    next(b for b in win._result.findChildren(QPushButton) if b.text() == text).click()


def test_result_is_measured_and_saved_only_on_request(make) -> None:
    calibrator = GazeCalibrator()
    user = make(calibrator)
    done: list[object] = []
    user.win.calibration_completed.connect(done.append)
    _finish(user)

    assert not calibrator.is_calibrated and user.saves == [] and done == []
    summary = user.win._draft.summary
    assert [point.target for point in summary.checks] == list(CHECK_TARGETS)
    assert max(summary.check_errors(1.0, 1.0, fused=True)) < 0.08

    _click(user.win, "Kaydet")
    assert calibrator.is_calibrated and user.saves == [calibrator] and done == [summary]


def test_model_separates_eyes_from_head(make) -> None:
    """Turning the head while looking at one spot must not move the prediction."""
    user = make()
    _finish(user)
    rng = np.random.default_rng(0)
    for head in ((-0.10, -0.04), (0.20, -0.04), (0.05, 0.05)):
        features = np.mean([observe((0.5, 0.5), head, rng).features for _ in range(20)], axis=0)
        assert user.win._draft.predict(features) == pytest.approx((0.5, 0.5), abs=0.08)


def test_check_uses_the_head_setting_of_the_user(make) -> None:
    """With the head's effect off, a turned head must show up as a measured error."""
    errors = {}
    for gain in (0.0, 1.0):
        user = make(head_gain=gain)
        _finish(user)
        errors[gain] = np.mean(user.win._draft.summary.check_errors(1.0, 1.0, fused=True))
    assert errors[0.0] > 2 * errors[1.0]


def test_user_who_keeps_the_head_still_gets_a_usable_model(make) -> None:
    user = make()
    user.follows, user.habit = False, 0.0
    _finish(user)
    assert max(user.win._draft.summary.check_errors(1.0, 1.0, fused=True)) < 0.1


def test_target_the_user_did_not_look_at_is_measured_again(make) -> None:
    user = make()
    win = user.win
    missed = 6
    # Looks at the opposite corner the first time that target is shown.
    user.looks_at = lambda: (0.8, 0.2) if win._idx == missed else win._curr_pos
    user.run(lambda: bool(win._repeat_of))
    assert missed in win._repeat_of.values()
    assert win._progress_text().startswith("Tekrar 1 /")
    _finish(user)
    assert len(win._draft._target_groups) == len(build_calibration_targets("13-point"))
    assert max(win._draft.summary.check_errors(1.0, 1.0, fused=True)) < 0.08


def test_poor_result_offers_another_run_first(make) -> None:
    user = make()
    win = user.win
    kept = user.looks_at
    user.looks_at = lambda: (0.5, 0.95) if win._current_step.kind == "check" else kept()
    _finish(user)
    assert win._result_primary.text() == "Tekrar kalibre et"
    QTest.keyClick(win, Qt.Key.Key_Return)
    assert win._phase == "prepare" and win._idx == 0 and win._result is None
    assert not win._draft.is_calibrated
    win._end_preparation()
    win._timer.stop()  # the test drives the clock itself
    user.looks_at = kept
    _finish(user)
    assert win._result_primary.text() == "Kaydet"


@pytest.mark.parametrize("phase", ["collect", "result"])
def test_escape_keeps_the_previous_calibration(make, phase: str) -> None:
    calibrator = GazeCalibrator()
    rng = np.random.default_rng(1)
    for target in build_calibration_targets("9-point"):
        calibrator.add_target_samples(target, [observe(target, (0, 0), rng).features for _ in range(10)])
    calibrator.fit()
    before = calibrator.iris
    user = make(calibrator)
    reasons: list[str] = []
    user.win.calibration_cancelled.connect(reasons.append)
    user.run(lambda: user.win._phase == phase)
    QTest.keyClick(user.win, Qt.Key.Key_Escape)
    assert calibrator.iris is before and user.saves == [] and len(reasons) == 1


def _shifted(calibrator_error: float) -> GazeCalibrator:
    """A calibration in use that is off sideways by a share of the screen width."""
    calibrator = GazeCalibrator()
    rng = np.random.default_rng(1)
    for x, y in build_calibration_targets("16-point"):
        for share in (0.1, 0.4, 0.7):
            head = 0.05 + share * math.atan((x - 0.5) * _X), -0.04 + share * math.atan((y - 0.5) * _Y)
            samples = [observe((x, y), head, rng).features for _ in range(10)]
            calibrator.add_target_samples((x, y), samples)
    calibrator.fit()
    calibrator.iris.bias_offset = (calibrator_error, 0.0)
    return calibrator


def test_worse_result_recommends_keeping_the_calibration_in_use(make) -> None:
    calibrator = _shifted(0.0)
    user = make(calibrator)
    kept = user.looks_at
    # Looks beside the targets, so the new model learns a constant error.
    user.looks_at = lambda: (kept()[0] - 0.12, kept()[1]) if user.win._current_step.kind == "look" else kept()
    _finish(user)
    assert user.win._result_primary.text() == "Eskisini koru"
    before = calibrator.iris
    user.win._result_primary.click()
    assert calibrator.iris is before and user.saves == []


def test_better_result_recommends_saving_and_names_the_old_error(make) -> None:
    user = make(_shifted(0.12))
    _finish(user)
    assert user.win._result_primary.text() == "Kaydet"
    texts = [w.text() for w in user.win._result.findChildren(QLabel)]
    assert any("Şu anki kalibrasyonun aynı noktalarda" in text and "Eskisi" not in text for text in texts)


GOOD = CameraReading(
    fps=30.0, frame_brightness=90.0, face_brightness=140.0, background_brightness=80.0, noise=0.8, glare=0.0,
    eye_span=0.1, edge_gap=0.2,
)


def test_preparation_waits_for_a_face_and_for_the_user(make) -> None:
    user = make()
    win = user.win
    asked: list[bool] = []
    win.preparing_changed.connect(asked.append)
    win._prepare()
    assert win.focusWidget() in (None, win)  # Space must not land on the cancel button
    for _ in range(60):
        win.on_reading(CameraReading(fps=30.0, frame_brightness=90.0))
        user.frame()
    assert win._phase == "prepare" and not win._start_btn.isEnabled()
    QTest.keyClick(win, Qt.Key.Key_Return)
    assert win._phase == "prepare"

    for _ in range(10):
        win.on_reading(replace(GOOD, face_brightness=30.0))
    assert win._start_btn.isEnabled() and win._start_btn.text() == "Yine de başla"
    for _ in range(10):
        win.on_reading(GOOD)
    assert win._start_btn.text() == "Başla"
    QTest.keyClick(win, Qt.Key.Key_Return)
    assert win._phase == "intro" and asked == [True, False]
    assert win._preparation is None
    _finish(user)


def test_panel_stays_centered_when_the_window_changes_size(make) -> None:
    win = make().win
    win._prepare()
    for size in ((1400, 900), (1000, 800)):
        win.resize(*size)
        QApplication.processEvents()
        center = win._preparation.geometry().center()
        assert (center.x(), center.y()) == pytest.approx((win.width() / 2, win.height() / 2), abs=2)


def test_window_closed_from_outside_counts_as_cancelled(make) -> None:
    user = make()
    reasons: list[str] = []
    user.win.calibration_cancelled.connect(reasons.append)
    user.win.close()
    assert reasons == ["Kalibrasyon iptal edildi"]


@pytest.mark.parametrize("mode", ["9-point", "13-point", "16-point"])
def test_check_targets_are_away_from_calibration_targets(mode: str) -> None:
    for check in CHECK_TARGETS:
        assert min(math.dist(check, target) for target in build_calibration_targets(mode)) > 0.1


def test_checks_survive_saving_and_damaged_checks_are_dropped(tmp_path) -> None:
    cal = GazeCalibrator()
    rng = np.random.default_rng(1)
    for target in build_calibration_targets("9-point"):
        samples = [np.append(observe(target, (0, 0), rng).features, [target[0], target[1]]) for _ in range(10)]
        cal.add_target_samples(target, samples)
    cal.fit()
    cal.add_check((0.3, 0.3), [np.append(observe((0.3, 0.3), (0, 0), rng).features, [0.3, 0.3])] * 5)
    path = tmp_path / "calibration.json"
    cal.save(path)

    loaded = GazeCalibrator()
    assert loaded.load(path) and loaded.summary.checks == cal.summary.checks
    assert isinstance(loaded.summary.checks[0], CheckPoint) and loaded.summary.checks[0].fused is not None

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["summary"]["checks"] = [{"target": [0.3]}]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert loaded.load(path) and loaded.is_calibrated and loaded.summary.checks == ()


def test_samples_file_holds_targets_and_checks(tmp_path) -> None:
    cal = _shifted(0.0)
    cal.add_check((0.3, 0.3), [observe((0.3, 0.3), (0.0, 0.0), np.random.default_rng(2)).features] * 5)
    path = tmp_path / "samples.json"
    cal.save_samples(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert len(raw["targets"]) == 51 and len(raw["targets"][0]["features"][0]) == 7
    assert raw["checks"][0]["target"] == [0.3, 0.3] and len(raw["checks"][0]["features"]) == 5
