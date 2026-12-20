"""The tracking thread feeds the ResNet34 signal into calibration and falls back to iris."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pytest

from eye_tracker.gaze_model import RAW_FEATURE_DIM, GazeCalibrator, GazeObservation, build_calibration_targets
from eye_tracker.tracker_thread import EyeTrackerThread


class _FakeEstimator:
    def __init__(self, ai_enabled: bool = True, fail: bool = False, reason: Optional[str] = None) -> None:
        self.ai_enabled = ai_enabled
        self.disabled_reason = reason if not ai_enabled else None
        self.backend_label = "GPU (WebGPU)"
        self.latency_ms = 16.0
        self._fail = fail
        self.crops: list[tuple[int, int]] = []

    def compute_face_bbox(self, _lms: Any, fw: int, fh: int) -> tuple[int, int, int, int]:
        return 10, 20, min(fw, 110), min(fh, 140)

    def estimate_from_crop_bgr(self, crop: np.ndarray) -> Optional[tuple[float, float]]:
        self.crops.append(crop.shape[:2])
        if self._fail:
            self.ai_enabled = False
            self.disabled_reason = "error"
            return None
        return 0.25, -0.1

    def reset_bbox_filter(self) -> None:
        pass

    def close(self) -> None:
        pass


def _observation() -> GazeObservation:
    return GazeObservation(
        features=np.full(RAW_FEATURE_DIM, 0.01),
        head_fwd_xy=(0.0, 0.0),
        nose_xy=(0.5, 0.5),
        blink_score=0.0,
        is_blinking=False,
        right_iris_xy=(0.4, 0.4),
        left_iris_xy=(0.6, 0.4),
        eye_corners_xy=[],
        head_yaw=0.0,
        head_pitch=0.0,
    )


def _fused_calibrator() -> GazeCalibrator:
    rng = np.random.default_rng(1)
    cal = GazeCalibrator()
    for tx, ty in build_calibration_targets("13-point"):
        dx, dy = tx - 0.5, ty - 0.5
        cal.add_target_samples(
            (tx, ty),
            [
                np.concatenate(
                    [
                        np.array([0.2 * dx, 0.5 * dx, 0.2 * dx, 0.15 * dy, 0.2 * dy, 0.5 * dy, 0.15 * dy])
                        + rng.normal(0, 0.02, 7),
                        np.array([0.6 * dx, 0.4 * dy]) + rng.normal(0, 0.003, 2),
                    ]
                )
                for _ in range(20)
            ],
        )
    cal.fit()
    return cal


def _thread(estimator: Optional[_FakeEstimator], cal: Optional[GazeCalibrator] = None) -> EyeTrackerThread:
    t = EyeTrackerThread(cal or GazeCalibrator(), neural_factory=lambda: estimator)
    t._init_neural()
    return t


def test_ai_on_fills_neural_and_predicts_with_fused_model() -> None:
    est = _FakeEstimator()
    cal = _fused_calibrator()
    t = _thread(est, cal)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    obs = _observation()
    obs.neural = t._neural_signal(frame, [])
    assert obs.neural is not None and obs.neural.tolist() == [0.25, -0.1]
    assert est.crops == [(120, 100)]
    feats = obs.model_features()
    assert feats.shape == (9,)
    assert cal.predict(feats) != pytest.approx(cal.predict(feats[:RAW_FEATURE_DIM]), abs=1e-6)
    assert t.backend_label() == "Iris + AI · GPU (WebGPU)"
    assert t.ai_enabled


def test_runtime_failure_falls_back_to_iris_and_reports_once() -> None:
    est = _FakeEstimator(fail=True)
    t = _thread(est)
    statuses: list[tuple[str, str]] = []
    labels: list[str] = []
    ai_states: list[bool] = []
    t.status_changed.connect(lambda code, msg: statuses.append((code, msg)))
    t.backend_changed.connect(labels.append)
    t.ai_state_changed.connect(ai_states.append)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    assert t._neural_signal(frame, []) is None
    assert t._neural_signal(frame, []) is None  # does not call the model again
    assert len(est.crops) == 1
    assert len(statuses) == 1 and "iris" in statuses[0][1]
    assert labels == ["Iris · AI hata verdi"]
    assert ai_states == [False]
    assert not t.ai_enabled


def test_ai_off_estimator_is_never_called() -> None:
    est = _FakeEstimator(ai_enabled=False, reason="no_gpu")
    est.backend_label = "CPU"
    t = _thread(est)
    assert t._neural_signal(np.zeros((480, 640, 3), dtype=np.uint8), []) is None
    assert est.crops == []
    assert t.backend_label() == "Iris · CPU"


def test_slow_gpu_label() -> None:
    est = _FakeEstimator(ai_enabled=False, reason="slow")
    est.latency_ms = 41.0
    assert _thread(est).backend_label() == "Iris · GPU (WebGPU) yavas (41 ms)"


def test_model_load_failure_keeps_iris_only() -> None:
    def broken() -> Any:
        raise RuntimeError("no onnxruntime")

    t = EyeTrackerThread(GazeCalibrator(), neural_factory=broken)
    t._init_neural()
    assert not t.ai_enabled
    assert t.backend_label() == "Iris · CPU"
    assert t._neural_signal(np.zeros((10, 10, 3), dtype=np.uint8), []) is None


def test_calibration_window_collects_ai_features() -> None:
    from PyQt6.QtWidgets import QApplication

    from eye_tracker.ui.calibration_window import CalibrationWindow

    app = QApplication.instance() or QApplication([])
    screen = app.primaryScreen()
    assert screen is not None
    win = CalibrationWindow(screen, GazeCalibrator(), mode="9-point")
    win._phase = "collect"
    obs = _observation()
    obs.neural = np.array([0.1, 0.2])
    win.on_observation(obs)
    assert win._samples[-1].shape == (9,)
    win.close()
