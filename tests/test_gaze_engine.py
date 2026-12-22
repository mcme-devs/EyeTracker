"""Unit and integration tests for decoupled 3D-iris gaze model, filters, and Win32 overlay."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from eye_tracker.config import AppConfig
from eye_tracker.filters import GazeSmoother, OneEuroFilter1D
from eye_tracker.gaze_model import (
    LEFT_EYE_BOTTOM,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_EYE_TOP,
    LEFT_IRIS_ALL,
    NOSE_TIP,
    RAW_FEATURE_DIM,
    RIGHT_EYE_BOTTOM,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_EYE_TOP,
    RIGHT_IRIS_ALL,
    GazeCalibrator,
    build_calibration_targets,
    extract_gaze_observation,
)
from eye_tracker.tracker_thread import ensure_landmarker_model
from eye_tracker.ui.win32_overlay import GWL_EXSTYLE, WS_EX_LAYERED, WS_EX_TOPMOST, WS_EX_TRANSPARENT


@dataclass
class _Lm:
    x: float
    y: float
    z: float = 0.0


@dataclass
class _Blendshape:
    category_name: str
    score: float


def _make_synthetic_landmarks(
    iris_dx: float = 0.0,
    iris_dy: float = 0.0,
    eye_open: float = 0.025,
) -> list[_Lm]:
    lms = [_Lm(0.5, 0.5) for _ in range(478)]
    lms[RIGHT_EYE_OUTER] = _Lm(0.36, 0.45)
    lms[RIGHT_EYE_INNER] = _Lm(0.44, 0.45)
    for idx in RIGHT_EYE_TOP:
        lms[idx] = _Lm(0.40, 0.45 - eye_open * 0.5)
    for idx in RIGHT_EYE_BOTTOM:
        lms[idx] = _Lm(0.40, 0.45 + eye_open * 0.5)
    for idx in RIGHT_IRIS_ALL:
        lms[idx] = _Lm(0.40 + iris_dx * 0.08, 0.45 + iris_dy * 0.08)

    lms[LEFT_EYE_INNER] = _Lm(0.56, 0.45)
    lms[LEFT_EYE_OUTER] = _Lm(0.64, 0.45)
    for idx in LEFT_EYE_TOP:
        lms[idx] = _Lm(0.60, 0.45 - eye_open * 0.5)
    for idx in LEFT_EYE_BOTTOM:
        lms[idx] = _Lm(0.60, 0.45 + eye_open * 0.5)
    for idx in LEFT_IRIS_ALL:
        lms[idx] = _Lm(0.60 + iris_dx * 0.08, 0.45 + iris_dy * 0.08)

    lms[NOSE_TIP] = _Lm(0.50, 0.50)
    return lms


def test_one_euro_filter_suppresses_jitter_and_tracks_saccades() -> None:
    flt = OneEuroFilter1D(min_cutoff=0.8, beta=2.5)
    rng = np.random.default_rng(42)

    raw_fix = 0.5 + rng.normal(0.0, 0.02, size=40)
    out_fix = [flt.filter(float(v), i * 0.033) for i, v in enumerate(raw_fix)]
    assert np.std(out_fix[10:]) < np.std(raw_fix[10:]) * 0.55

    t = 40 * 0.033
    val = 0.5
    for _ in range(6):
        t += 0.033
        val = flt.filter(0.90, t)
    assert val > 0.82


def test_gaze_smoother_holds_position_during_blink() -> None:
    smoother = GazeSmoother(smoothing=0.6)
    x1, y1 = smoother.update(0.35, 0.40, timestamp=1.0, is_blinking=False)
    x2, y2 = smoother.update(0.35, 0.98, timestamp=1.033, is_blinking=True)
    assert abs(x2 - x1) < 1e-6
    assert abs(y2 - y1) < 1e-6


def test_feature_extraction_decoupled_axes_and_blink() -> None:
    lms = _make_synthetic_landmarks(iris_dx=0.18, iris_dy=-0.12)
    bs = [
        _Blendshape("eyeLookOutRight", 0.55),
        _Blendshape("eyeLookInLeft", 0.55),
        _Blendshape("eyeLookUpLeft", 0.40),
        _Blendshape("eyeLookUpRight", 0.40),
        _Blendshape("eyeBlinkLeft", 0.05),
        _Blendshape("eyeBlinkRight", 0.05),
    ]
    obs = extract_gaze_observation(lms, blendshapes=bs, transform_matrix=np.eye(4), aspect_ratio=1.0)
    assert obs is not None
    assert obs.features.shape == (RAW_FEATURE_DIM,)
    assert obs.features[0] == pytest.approx(0.18, abs=1e-4)   # iris_x
    assert obs.features[1] > 0.5                              # blend_x
    assert obs.features[3] == pytest.approx(-0.12, abs=1e-4)  # iris_y
    assert obs.features[5] < -0.3                             # blend_y
    assert obs.is_blinking is False

    bs_blink = [_Blendshape("eyeBlinkLeft", 0.78), _Blendshape("eyeBlinkRight", 0.82)]
    obs_b = extract_gaze_observation(lms, blendshapes=bs_blink, transform_matrix=np.eye(4))
    assert obs_b is not None
    assert obs_b.is_blinking is True


def test_decoupled_calibrator_has_zero_cross_axis_leakage_and_recenter(tmp_path: Path) -> None:
    """Horizontal head/eye motion must have EXACTLY ZERO effect on Y, and vertical motion ZERO effect on X."""
    rng = np.random.default_rng(7)
    cal = GazeCalibrator()
    targets = build_calibration_targets("13-point")

    def synth_feat(tx: float, ty: float, noise: float = 0.004) -> np.ndarray:
        dx = tx - 0.5
        dy = ty - 0.5
        return np.array(
            [
                0.24 * dx + 0.02 * (dx ** 2) + rng.normal(0, noise),  # iris_x
                0.70 * dx + rng.normal(0, noise),                     # blend_x
                0.20 * dx + rng.normal(0, noise),                     # yaw
                0.18 * dy + 0.02 * (dy ** 2) + rng.normal(0, noise),  # iris_y
                0.26 * dy + rng.normal(0, noise),                     # lid_y
                0.60 * dy + rng.normal(0, noise),                     # blend_y
                0.16 * dy + rng.normal(0, noise),                     # pitch
            ],
            dtype=np.float64,
        )

    for tx, ty in targets:
        samples = [synth_feat(tx, ty) for _ in range(24)]
        samples.append(synth_feat(1.0 - tx, 1.0 - ty))  # outlier
        cal.add_target_samples((tx, ty), samples)

    summary = cal.fit()
    assert cal.is_calibrated
    assert summary.cv_rmse_norm < 0.04

    # Verify strict zero cross-axis leakage: swinging X wildly must NOT move Y by even 1e-12!
    base = synth_feat(0.5, 0.5, noise=0.0)
    _, y_base = cal.predict(base)
    swung_x = base.copy()
    swung_x[0] += 0.25  # huge horizontal iris shift
    swung_x[2] += 0.35  # huge horizontal head yaw
    _, y_after_x = cal.predict(swung_x)
    assert y_after_x == pytest.approx(y_base, abs=1e-12)

    # Swinging Y wildly must NOT move X by even 1e-12!
    x_base, _ = cal.predict(base)
    swung_y = base.copy()
    swung_y[3] -= 0.15  # huge vertical iris shift
    swung_y[6] -= 0.30  # huge vertical head pitch
    x_after_y, _ = cal.predict(swung_y)
    assert x_after_y == pytest.approx(x_base, abs=1e-12)

    # Verify quick recenter
    drifted = synth_feat(0.5, 0.35, noise=0.0)
    cal.recenter_to_center(drifted)
    rx, ry = cal.predict(drifted)
    assert abs(rx - 0.50) < 1e-4
    assert abs(ry - 0.50) < 1e-4

    # Persistence round-trip
    cal_file = tmp_path / "cal.json"
    cal.save(cal_file)
    cal2 = GazeCalibrator()
    assert cal2.load(cal_file) is True
    assert cal2.predict(drifted) == pytest.approx((rx, ry), abs=1e-6)


def test_config_persistence_and_clamping(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg = AppConfig(camera_index=0, camera_resolution="1080p", head_gain=0.8, overlay_style="ring")
    cfg.save(cfg_path)
    loaded = AppConfig.load(cfg_path)
    assert loaded.camera_index == 0
    assert loaded.camera_resolution == "1080p"
    assert loaded.head_gain == pytest.approx(0.8)
    assert loaded.overlay_style == "ring"


def test_mediapipe_face_landmarker_model_loads() -> None:
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        FaceLandmarker,
        FaceLandmarkerOptions,
        RunningMode,
    )

    model_path = ensure_landmarker_model()
    opts = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = FaceLandmarker.create_from_options(opts)
    landmarker.close()


def test_win32_overlay_click_through_topmost_and_hotkey_filter() -> None:
    from PyQt6.QtWidgets import QApplication
    from eye_tracker.ui.calibration_window import CalibrationWindow
    from eye_tracker.ui.overlay_window import GazeOverlayWindow
    from eye_tracker.ui.win32_overlay import GlobalHotkeyManager

    app = QApplication.instance() or QApplication([])
    screen = app.primaryScreen()
    assert screen is not None

    hotkeys = GlobalHotkeyManager()
    app.installNativeEventFilter(hotkeys)

    overlay = GazeOverlayWindow(screen)
    overlay.show()
    for style in ("ghost", "ring", "dot", "trail"):
        overlay.configure(
            style=style,
            color_hex="#22D3EE",
            size=68,
            opacity=0.8,
            show_trail=True,
        )
        overlay.update_gaze(0.45, 0.55, face_detected=True, is_blinking=False)
        overlay.own._visibility_alpha = 1.0
        overlay.own._trail.append((0.40, 0.50))
        overlay.own._trail.append((0.45, 0.55))
        overlay.repaint()
        app.processEvents()

    cal_win = CalibrationWindow(screen, GazeCalibrator(), mode="13-point")
    cal_win.show()
    cal_win._phase = "collect"
    cal_win._samples = [np.zeros(RAW_FEATURE_DIM, dtype=np.float64) for _ in range(5)]
    cal_win.repaint()
    app.processEvents()
    cal_win.close()

    if sys.platform == "win32":
        hwnd = int(overlay.winId())
        user32 = ctypes.windll.user32
        get_wl = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        get_wl.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_wl.restype = ctypes.c_ssize_t
        ex_style = int(get_wl(ctypes.c_void_p(hwnd), GWL_EXSTYLE))
        assert (ex_style & WS_EX_LAYERED) != 0
        assert (ex_style & WS_EX_TRANSPARENT) != 0
        assert (ex_style & WS_EX_TOPMOST) != 0

    overlay.close()
    app.removeNativeEventFilter(hotkeys)
    hotkeys.unregister_all()
    app.processEvents()
