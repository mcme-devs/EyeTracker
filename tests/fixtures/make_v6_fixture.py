"""Generate the v6 calibration golden files with the pre-v7 GazeCalibrator.

Run once at commit e3c0f9a (before the v7 file format) from the repo root:
    .venv/bin/python tests/fixtures/make_v6_fixture.py
Later code saves v7, so re-running it would no longer produce a v6 file.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from eye_tracker.gaze_model import GazeCalibrator, build_calibration_targets  # noqa: E402

FIXTURES = Path(__file__).resolve().parent


def synthetic_features(tx: float, ty: float, rng: np.random.Generator) -> np.ndarray:
    """7D features roughly linear in the target, with sensor-like noise."""
    base = np.array(
        [
            0.18 * (tx - 0.5),  # iris_x
            0.40 * (tx - 0.5),  # blend_x
            0.25 * (tx - 0.5),  # head_yaw
            0.12 * (ty - 0.5),  # iris_y
            0.05 * (ty - 0.5),  # lid_y
            0.35 * (ty - 0.5),  # blend_y
            0.20 * (ty - 0.5),  # head_pitch
        ]
    )
    return base + rng.normal(0.0, 0.004, size=7)


def main() -> None:
    rng = np.random.default_rng(20261220)
    cal = GazeCalibrator()
    for tx, ty in build_calibration_targets("13-point"):
        cal.add_target_samples((tx, ty), [synthetic_features(tx, ty, rng) for _ in range(30)])
    cal.fit()
    cal.bias_offset = (0.0125, -0.02)
    cal.save(FIXTURES / "calibration_v6.json")

    probes = [synthetic_features(tx, ty, rng) for tx, ty in [(0.5, 0.5), (0.1, 0.2), (0.9, 0.85), (0.3, 0.7)]]
    expected = [
        {
            "features": f.tolist(),
            "head_gain": gain,
            "prediction": list(cal.predict(f, head_gain=gain)),
        }
        for f in probes
        for gain in (1.0, 1.4)
    ]
    (FIXTURES / "calibration_v6_expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
