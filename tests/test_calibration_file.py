"""Calibration file format: version 7 round trip and version 6 compatibility."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from eye_tracker.gaze_model import GazeCalibrator, build_calibration_targets

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _calibrate_with_ai() -> GazeCalibrator:
    rng = np.random.default_rng(4)
    cal = GazeCalibrator()
    for tx, ty in build_calibration_targets("13-point"):
        dx, dy = tx - 0.5, ty - 0.5
        samples = [
            np.concatenate(
                [
                    np.array([0.2 * dx, 0.5 * dx, 0.2 * dx, 0.15 * dy, 0.2 * dy, 0.5 * dy, 0.15 * dy])
                    + rng.normal(0, 0.02, 7),
                    np.array([0.6 * dx, 0.4 * dy]) + rng.normal(0, 0.003, 2),
                ]
            )
            for _ in range(30)
        ]
        cal.add_target_samples((tx, ty), samples)
    cal.fit()
    return cal


def _probes() -> list[np.ndarray]:
    rng = np.random.default_rng(8)
    return [rng.normal(0, 0.05, 9) for _ in range(5)]


def test_v7_save_and_reload_gives_same_predictions(tmp_path: Path) -> None:
    cal = _calibrate_with_ai()
    cal.recenter_to_center(_probes()[0])
    path = tmp_path / "calibration.json"
    cal.save(path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == 7
    assert raw["iris"] is not None and raw["fused"] is not None

    loaded = GazeCalibrator()
    assert loaded.load(path)
    assert loaded.has_fused
    for p in _probes():
        for gain in (0.0, 1.0, 1.6):
            assert loaded.predict(p, gain) == pytest.approx(cal.predict(p, gain), abs=1e-12)
            assert loaded.predict(p[:7], gain) == pytest.approx(cal.predict(p[:7], gain), abs=1e-12)
    assert loaded.summary is not None and cal.summary is not None
    assert loaded.summary.fused_cv_rmse_norm == pytest.approx(cal.summary.fused_cv_rmse_norm)


def test_iris_only_calibration_saves_no_fused_model(tmp_path: Path) -> None:
    cal = GazeCalibrator()
    rng = np.random.default_rng(2)
    for tx, ty in build_calibration_targets("9-point"):
        cal.add_target_samples((tx, ty), [rng.normal(0, 0.05, 7) + (tx - 0.5) for _ in range(20)])
    cal.fit()
    path = tmp_path / "calibration.json"
    cal.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["fused"] is None
    loaded = GazeCalibrator()
    assert loaded.load(path) and not loaded.has_fused


def test_v6_file_loads_as_iris_model_with_identical_predictions(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    shutil.copyfile(FIXTURES / "calibration_v6.json", path)
    before = path.read_bytes()

    cal = GazeCalibrator()
    assert cal.load(path)
    assert cal.is_calibrated and not cal.has_fused

    expected = json.loads((FIXTURES / "calibration_v6_expected.json").read_text(encoding="utf-8"))
    for case in expected:
        features = np.asarray(case["features"])
        got = cal.predict(features, head_gain=case["head_gain"])
        assert got == pytest.approx(tuple(case["prediction"]), abs=1e-9)
        # Even with the AI signal on, a v6 calibration falls back to the iris model.
        nine = np.concatenate([features, [0.3, -0.1]])
        assert cal.predict(nine, head_gain=case["head_gain"]) == pytest.approx(got, abs=1e-12)

    assert path.read_bytes() == before


def test_wrong_shapes_are_rejected(tmp_path: Path) -> None:
    raw = json.loads((FIXTURES / "calibration_v6.json").read_text(encoding="utf-8"))
    raw["weights_x"] = raw["weights_x"][:-1]
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    cal = GazeCalibrator()
    assert not cal.load(path)
    assert not cal.is_calibrated


def test_unknown_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"version": 5}), encoding="utf-8")
    assert not GazeCalibrator().load(path)


def test_damaged_fused_section_keeps_iris_model(tmp_path: Path) -> None:
    cal = _calibrate_with_ai()
    path = tmp_path / "calibration.json"
    cal.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["fused"]["weights_y"] = [1.0, 2.0]
    path.write_text(json.dumps(raw), encoding="utf-8")

    loaded = GazeCalibrator()
    assert loaded.load(path)
    assert loaded.is_calibrated and not loaded.has_fused
    p = _probes()[1]
    assert loaded.predict(p) == pytest.approx(cal.predict(p[:7]), abs=1e-12)
    assert loaded.summary is not None and loaded.summary.fused_cv_rmse_norm is None


def test_damaged_iris_section_is_rejected(tmp_path: Path) -> None:
    cal = _calibrate_with_ai()
    path = tmp_path / "calibration.json"
    cal.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["iris"]["mean"] = [0.0]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert not GazeCalibrator().load(path)
