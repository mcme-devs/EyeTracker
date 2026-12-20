"""Calibration badge text for AI on/off and iris-only calibrations."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from eye_tracker.gaze_model import GazeCalibrator, build_calibration_targets
from eye_tracker.ui.main_window import calibration_badge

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
    text, color = calibration_badge(_fused(), ai_enabled=True, screen_diag_px=DIAG)
    assert "AI ~" in text and "Iris ~" in text
    assert "yeniden kalibre" not in text
    assert color == "#34D399"


def test_ai_on_with_old_v6_calibration_suggests_recalibration(tmp_path: Path) -> None:
    text, color = calibration_badge(_v6(tmp_path), ai_enabled=True, screen_diag_px=DIAG)
    assert "AI icin yeniden kalibre et" in text
    assert color == "#FBBF24"


def test_ai_off_with_old_v6_calibration_looks_as_before(tmp_path: Path) -> None:
    cal = _v6(tmp_path)
    text, color = calibration_badge(cal, ai_enabled=False, screen_diag_px=DIAG)
    assert cal.summary is not None
    assert text.startswith(cal.summary.quality_label)
    assert "AI" not in text
    assert color == "#34D399"


def test_ai_off_with_fused_model_reports_iris_in_use() -> None:
    text, _ = calibration_badge(_fused(), ai_enabled=False, screen_diag_px=DIAG)
    assert text.startswith("Iris ~") and "AI kapali" in text


def test_uncalibrated() -> None:
    text, color = calibration_badge(GazeCalibrator(), ai_enabled=True, screen_diag_px=DIAG)
    assert text == "Kalibre edilmedi (Tahmini mod)" and color == "#FBBF24"
