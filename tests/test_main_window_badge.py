"""Calibration status text for AI on/off and iris-only calibrations."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from eye_tracker.gaze_model import GazeCalibrator, build_calibration_targets
from eye_tracker.ui import theme
from eye_tracker.ui.main_window import calibration_status

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DIAG = 2203.0  # 1920x1080


def _fused() -> GazeCalibrator:
    rng = np.random.default_rng(6)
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


def _v6(tmp_path: Path) -> GazeCalibrator:
    path = tmp_path / "calibration.json"
    shutil.copyfile(FIXTURES / "calibration_v6.json", path)
    cal = GazeCalibrator()
    assert cal.load(path)
    return cal


def test_ai_on_with_fused_model_shows_both_errors() -> None:
    status = calibration_status(_fused(), ai_enabled=True, screen_diag_px=DIAG)
    assert "Ortalama sapma" in status.detail and "iris ile" in status.detail
    assert "yeniden kalibre" not in status.detail
    assert status.title == "Yüksek doğruluk" and status.color == theme.OK
    assert f"sapma {status.error_px} px" in status.detail


def test_ai_on_with_old_v6_calibration_suggests_recalibration(tmp_path: Path) -> None:
    status = calibration_status(_v6(tmp_path), ai_enabled=True, screen_diag_px=DIAG)
    assert "AI için yeniden kalibre et" in status.detail
    assert status.color == theme.WARN


def test_ai_off_with_old_v6_calibration_does_not_mention_ai(tmp_path: Path) -> None:
    status = calibration_status(_v6(tmp_path), ai_enabled=False, screen_diag_px=DIAG)
    assert status.title == "Yüksek doğruluk"
    assert "AI" not in status.detail
    assert status.color == theme.OK


def test_ai_off_with_fused_model_reports_iris_in_use() -> None:
    cal = _fused()
    status = calibration_status(cal, ai_enabled=False, screen_diag_px=DIAG)
    assert status.detail.startswith("AI kapalı")
    assert cal.summary is not None
    assert status.error_px == round(cal.summary.cv_rmse_norm * DIAG * 0.7)


def test_uncalibrated() -> None:
    status = calibration_status(GazeCalibrator(), ai_enabled=True, screen_diag_px=DIAG)
    assert status.title == "Kalibre edilmedi" and status.color == theme.WARN
    assert status.error_px is None
