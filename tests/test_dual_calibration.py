"""Iris-only and iris+AI calibration models fitted from one calibration."""

from __future__ import annotations

import numpy as np
import pytest

from eye_tracker.gaze_model import (
    FUSED_FEATURE_DIM,
    RAW_FEATURE_DIM,
    GazeCalibrator,
    GazeObservation,
    build_calibration_targets,
)


def _features(tx: float, ty: float, rng: np.random.Generator, with_ai: bool) -> np.ndarray:
    """Iris features are noisy; the AI yaw/pitch track the target closely."""
    dx, dy = tx - 0.5, ty - 0.5
    iris = np.array(
        [0.20 * dx, 0.50 * dx, 0.20 * dx, 0.15 * dy, 0.20 * dy, 0.50 * dy, 0.15 * dy]
    ) + rng.normal(0.0, 0.03, size=RAW_FEATURE_DIM)
    if not with_ai:
        return iris
    nn = np.array([0.6 * dx, 0.4 * dy]) + rng.normal(0.0, 0.002, size=2)
    return np.concatenate([iris, nn])


def _calibrate(with_ai: bool, seed: int = 11) -> GazeCalibrator:
    rng = np.random.default_rng(seed)
    cal = GazeCalibrator()
    for tx, ty in build_calibration_targets("13-point"):
        cal.add_target_samples((tx, ty), [_features(tx, ty, rng, with_ai) for _ in range(30)])
    cal.fit()
    return cal


def test_calibration_with_ai_fits_both_models() -> None:
    cal = _calibrate(with_ai=True)
    assert cal.is_calibrated and cal.has_fused
    summary = cal.summary
    assert summary is not None and summary.fused_cv_rmse_norm is not None
    # The precise AI signal must make the fused model the better one, and the label follows it.
    assert summary.fused_cv_rmse_norm < summary.cv_rmse_norm
    assert summary.quality_label == "Yuksek Hassasiyet"


def test_calibration_without_ai_fits_iris_only() -> None:
    cal = _calibrate(with_ai=False)
    assert cal.is_calibrated and not cal.has_fused
    assert cal.summary is not None and cal.summary.fused_cv_rmse_norm is None


def test_too_few_ai_samples_skip_the_fused_model() -> None:
    rng = np.random.default_rng(5)
    cal = GazeCalibrator()
    for i, (tx, ty) in enumerate(build_calibration_targets("13-point")):
        with_ai = i != 0  # AI dropped out during the first point
        cal.add_target_samples((tx, ty), [_features(tx, ty, rng, with_ai) for _ in range(30)])
    cal.fit()
    assert cal.is_calibrated and not cal.has_fused


def test_seven_dim_input_uses_iris_model_when_fused_exists() -> None:
    """Calibrated with AI, then the AI signal is off (no GPU, or it failed mid-session)."""
    with_ai = _calibrate(with_ai=True)
    rng = np.random.default_rng(11)
    iris_only = GazeCalibrator()
    for tx, ty in build_calibration_targets("13-point"):
        samples = [_features(tx, ty, rng, True)[:RAW_FEATURE_DIM] for _ in range(30)]
        iris_only.add_target_samples((tx, ty), samples)
    iris_only.fit()

    probe9 = _features(0.8, 0.3, np.random.default_rng(1), True)
    probe7 = probe9[:RAW_FEATURE_DIM]
    assert with_ai.predict(probe7) == pytest.approx(iris_only.predict(probe7), abs=1e-12)
    assert with_ai.predict(probe9) != pytest.approx(with_ai.predict(probe7), abs=1e-6)


def test_fused_model_is_closer_to_target() -> None:
    cal = _calibrate(with_ai=True)
    rng = np.random.default_rng(99)
    err9, err7 = [], []
    for tx, ty in [(0.2, 0.3), (0.7, 0.8), (0.5, 0.5), (0.9, 0.1)]:
        f = _features(tx, ty, rng, True)
        err9.append(np.hypot(*(np.array(cal.predict(f)) - (tx, ty))))
        err7.append(np.hypot(*(np.array(cal.predict(f[:RAW_FEATURE_DIM])) - (tx, ty))))
    assert np.mean(err9) < np.mean(err7)


def test_recenter_shifts_only_the_model_in_use() -> None:
    cal = _calibrate(with_ai=True)
    probe9 = _features(0.6, 0.4, np.random.default_rng(3), True)
    before7 = cal.predict(probe9[:RAW_FEATURE_DIM])
    cal.recenter_to_center(probe9)
    assert cal.predict(probe9) == pytest.approx((0.5, 0.5), abs=1e-4)
    assert cal.predict(probe9[:RAW_FEATURE_DIM]) == pytest.approx(before7, abs=1e-12)


def test_observation_model_features() -> None:
    feats = np.arange(RAW_FEATURE_DIM, dtype=np.float64)
    obs = GazeObservation(
        features=feats,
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
    assert obs.model_features().shape == (RAW_FEATURE_DIM,)
    obs.neural = np.array([0.1, -0.2])
    full = obs.model_features()
    assert full.shape == (FUSED_FEATURE_DIM,)
    assert full[-2:] == pytest.approx([0.1, -0.2])
