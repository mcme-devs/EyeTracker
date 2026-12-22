"""A synthetic user goes through the calibration window: look, head turns, repeats, check, result."""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton
import pytest

from eye_tracker.gaze_model import (
    CHECK_TARGETS,
    HEAD_SAMPLES_PER_DIRECTION,
    HEAD_TARGETS,
    CheckPoint,
    GazeCalibrator,
    GazeObservation,
    build_calibration_targets,
)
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
        self.head_when_looking: tuple[float, float] = (0.05, -0.04)  # resting pose, not zero
        self.looks_at: Callable[[], tuple[float, float]] = lambda: win._curr_pos
        self.turns = True

    def head(self) -> tuple[float, float]:
        yaw, pitch = self.head_when_looking
        if self.win._current_step.kind == "head" and self.turns:
            t = self.clock[0] * 2.0
            return yaw + 0.22 * math.cos(t), pitch + 0.16 * math.sin(t)
        return yaw, pitch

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
    for head in ((-0.15, 0.0), (0.25, 0.0), (0.05, 0.08)):
        features = np.mean([observe((0.5, 0.5), head, rng).features for _ in range(20)], axis=0)
        assert user.win._draft.predict(features) == pytest.approx((0.5, 0.5), abs=0.06)


def test_check_uses_the_head_setting_of_the_user(make) -> None:
    """With the head's effect off, a turned head must show up as a measured error."""
    errors = {}
    for gain in (0.0, 1.0):
        user = make(head_gain=gain)
        user.run(lambda: user.win._current_step.kind == "check")
        user.head_when_looking = (0.30, -0.04)
        _finish(user)
        errors[gain] = np.mean(user.win._draft.summary.check_errors(1.0, 1.0, fused=True))
    assert errors[0.0] > 2 * errors[1.0]


def test_turned_head_pauses_a_look_step(make) -> None:
    user = make()
    win = user.win
    user.run(lambda: win._idx == 2 and win._phase == "collect" and len(win._samples) > 3)
    user.head_when_looking = (0.05 + 0.25, -0.04)
    user.frame()
    assert win._samples == []
    assert "Başın döndü" in win._guidance(win._current_step)[1]
    user.head_when_looking = (0.05, -0.04)
    user.run(lambda: win._idx == 3, limit=3.0)


def test_new_sitting_position_is_accepted_after_a_while(make) -> None:
    user = make()
    win = user.win
    user.run(lambda: win._idx == 2 and win._phase == "collect")
    user.head_when_looking = (0.30, -0.04)
    user.run(lambda: win._idx == 3, limit=win.HEAD_RESETTLE_SECONDS + 3.0)


def test_head_step_waits_for_every_direction(make) -> None:
    user = make()
    win = user.win
    user.run(lambda: win._current_step.kind == "head" and win._phase == "collect")
    first = win._idx
    user.turns = False
    user.run(lambda: win._idx > first or user.clock[0] - win._stage_start > win.HEAD_STEP_LIMIT - 1)
    assert win._idx == first
    user.turns = True
    user.run(lambda: any(len(group) == HEAD_SAMPLES_PER_DIRECTION for group in win._head_samples), limit=5.0)
    assert "Kalan yön" in win._guidance(win._current_step)[1]


def test_user_who_cannot_turn_the_head_still_finishes(make) -> None:
    user = make()
    user.turns = False
    _finish(user)
    assert len(user.win._draft._target_groups) == len(build_calibration_targets("13-point"))


@pytest.mark.parametrize("mirrored, direction", [(True, 0), (False, 2)])
def test_arc_follows_the_side_the_user_turned_to(make, mirrored: bool, direction: int) -> None:
    user = make(mirrored=mirrored)
    win = user.win
    user.run(lambda: win._current_step.kind == "head" and win._phase == "collect")
    user.turns = False
    user.head_when_looking = (0.30, -0.04)
    user.frame()
    assert [i for i, group in enumerate(win._head_samples) if group] == [direction]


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
    assert len(win._draft._target_groups) == len(build_calibration_targets("13-point")) + 4 * len(HEAD_TARGETS)
    assert max(win._draft.summary.check_errors(1.0, 1.0, fused=True)) < 0.08


def test_poor_result_offers_another_run_first(make) -> None:
    user = make()
    win = user.win
    kept = user.looks_at
    user.looks_at = lambda: (0.5, 0.95) if win._current_step.kind == "check" else kept()
    _finish(user)
    assert win._result_primary.text() == "Tekrar kalibre et"
    QTest.keyClick(win, Qt.Key.Key_Return)
    assert win._phase == "intro" and win._idx == 0 and win._result is None
    assert not win._draft.is_calibrated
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
    import json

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
