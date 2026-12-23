"""Strictly decoupled X/Y 3D-iris + head-angle gaze model, optionally fused with ResNet34 gaze.

Designed for desktop monitors including below-monitor phone/webcam setups:
- X axis uses ONLY horizontal signals: [iris_x, blend_x, head_yaw]
- Y axis uses ONLY vertical signals:   [iris_y, lid_y, blend_y, head_pitch]
- Zero cross-axis weights (X never leaks into Y; head roll & chair translation are excluded).
- Uses 3D eye landmarks (when z is available) to prevent 2D foreshortening when turning head.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np

from .config import CALIBRATION_PATH, CALIBRATION_SAMPLES_PATH

# MediaPipe FaceLandmarker 478-point canonical indices.
RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
RIGHT_EYE_TOP = (158, 159, 160)
RIGHT_EYE_BOTTOM = (144, 145, 153)
RIGHT_IRIS_ALL = (468, 469, 470, 471, 472)

LEFT_EYE_OUTER = 263
LEFT_EYE_INNER = 362
LEFT_EYE_TOP = (385, 386, 387)
LEFT_EYE_BOTTOM = (373, 374, 380)
LEFT_IRIS_ALL = (473, 474, 475, 476, 477)

NOSE_TIP = 1
FOREHEAD = 10
CHIN = 152

# Strictly separated feature layout (7 raw scalars total):
#   X group (indices 0, 1, 2): [iris_x, blend_x, head_yaw]
#   Y group (indices 3, 4, 5, 6): [iris_y, lid_y, blend_y, head_pitch]
RAW_FEATURE_DIM = 7
X_BASIS_DIM = 5  # [1, iris_x, blend_x, head_yaw, iris_x^2]
Y_BASIS_DIM = 6  # [1, iris_y, lid_y, blend_y, head_pitch, iris_y^2]


@dataclass
class GazeObservation:
    """Extracted per-frame decoupled eye + 3D head orientation features."""

    features: np.ndarray  # shape (7,): [iris_x, blend_x, yaw, iris_y, lid_y, blend_y, pitch]
    head_fwd_xy: tuple[float, float]  # 2D forward arrow in image coords for camera preview
    nose_xy: tuple[float, float]
    blink_score: float
    is_blinking: bool
    right_iris_xy: tuple[float, float]
    left_iris_xy: tuple[float, float]
    eye_corners_xy: list[tuple[float, float]]
    head_yaw: float
    head_pitch: float
    neural: Optional[np.ndarray] = None  # shape (2,): ResNet34 [yaw, pitch] in radians, AI signal only

    def model_features(self) -> np.ndarray:
        """9D [*features, nn_yaw, nn_pitch] while the AI signal is present, else the 7D features."""
        if self.neural is None:
            return self.features
        return np.concatenate([self.features, np.asarray(self.neural, dtype=np.float64)])


@dataclass
class CalibrationStep:
    """Single target point in the calibration sequence.

    look:  the eyes go to the target first and the head follows slowly.
    check: measures the fitted model at a point it was not fitted on.
    """

    target_xy: tuple[float, float]
    instruction: str
    settle_seconds: float = 0.42
    samples_needed: int = 30
    kind: Literal["look", "check"] = "look"


@dataclass(frozen=True)
class CheckPoint:
    """Where each model pointed while the user looked at a known target (all 0..1)."""

    target: tuple[float, float]
    iris: tuple[float, float]
    fused: Optional[tuple[float, float]] = None


def check_errors(checks: Sequence[CheckPoint], width: float, height: float, fused: bool) -> list[float]:
    """Distance between target and prediction per check point, in the unit of width/height."""
    errors = []
    for point in checks:
        got = point.fused if fused and point.fused is not None else point.iris
        errors.append(math.hypot((got[0] - point.target[0]) * width, (got[1] - point.target[1]) * height))
    return errors


@dataclass
class CalibrationSummary:
    """Diagnostic summary returned after fitting a calibration model."""

    num_targets: int
    total_samples: int
    cv_rmse_norm: float  # iris-only model
    best_alpha: float
    quality_label: str  # from the model used after this calibration (iris+AI when fitted)
    fused_cv_rmse_norm: Optional[float] = None  # iris+AI model, when fitted
    checks: tuple[CheckPoint, ...] = ()  # measured after fitting; empty in older files

    def check_errors(self, width: float, height: float, fused: bool) -> list[float]:
        return check_errors(self.checks, width, height, fused)


def _lm_3d(landmarks: Sequence[Any], idx: int, aspect_ratio: float) -> np.ndarray:
    """Isotropic 3D point (x*aspect, y, z*aspect) where MediaPipe z shares x scale."""
    lm = landmarks[idx]
    z_val = float(getattr(lm, "z", 0.0))
    return np.array([float(lm.x) * aspect_ratio, float(lm.y), z_val * aspect_ratio], dtype=np.float64)


def _iris_centroid_3d(
    landmarks: Sequence[Any],
    iris_indices: tuple[int, ...],
    aspect_ratio: float,
) -> tuple[np.ndarray, tuple[float, float]]:
    weights = np.array([2.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    pts_norm = np.array(
        [[float(landmarks[i].x), float(landmarks[i].y), float(getattr(landmarks[i], "z", 0.0))] for i in iris_indices],
        dtype=np.float64,
    )
    mean_p = np.average(pts_norm, axis=0, weights=weights)
    p3d = np.array([mean_p[0] * aspect_ratio, mean_p[1], mean_p[2] * aspect_ratio], dtype=np.float64)
    return p3d, (float(mean_p[0]), float(mean_p[1]))


def _eye_local_coords_3d(
    landmarks: Sequence[Any],
    outer_idx: int,
    inner_idx: int,
    iris_indices: tuple[int, ...],
    top_indices: tuple[int, ...],
    bottom_indices: tuple[int, ...],
    aspect_ratio: float,
) -> tuple[float, float, float, float, tuple[float, float]]:
    """Compute foreshortening-resistant 3D eye-socket coordinates (rx, ry_corner, ry_lid, ear)."""
    p_outer = _lm_3d(landmarks, outer_idx, aspect_ratio)
    p_inner = _lm_3d(landmarks, inner_idx, aspect_ratio)
    p_iris, iris_norm_xy = _iris_centroid_3d(landmarks, iris_indices, aspect_ratio)

    # Orient local horizontal axis left-to-right in image space.
    if p_outer[0] <= p_inner[0]:
        p_left, p_right = p_outer, p_inner
    else:
        p_left, p_right = p_inner, p_outer

    # True 3D eye width avoids 2D cos(yaw) foreshortening when user turns head!
    axis_x = p_right - p_left
    eye_width = float(np.linalg.norm(axis_x))
    if eye_width < 1e-5:
        return 0.0, 0.0, 0.0, 0.25, iris_norm_xy

    u = axis_x / eye_width

    # Build vertical axis perpendicular to u in the eye-socket plane (+y downward in image).
    top_mean = np.mean([_lm_3d(landmarks, i, aspect_ratio) for i in top_indices], axis=0)
    bot_mean = np.mean([_lm_3d(landmarks, i, aspect_ratio) for i in bottom_indices], axis=0)
    lid_vec = bot_mean - top_mean
    # Orthogonalize lid_vec against u for a clean roll-compensated vertical unit vector.
    v_raw = lid_vec - np.dot(lid_vec, u) * u
    v_norm = float(np.linalg.norm(v_raw))
    if v_norm > 1e-5:
        v = v_raw / v_norm
    else:
        v = np.array([-u[1], u[0], 0.0], dtype=np.float64)
        vn = float(np.linalg.norm(v))
        v = v / max(vn, 1e-5)
    if v[1] < 0.0:
        v = -v

    eye_mid = 0.5 * (p_left + p_right)
    rel = p_iris - eye_mid
    rx = float(np.dot(rel, u) / eye_width)
    ry_corner = float(np.dot(rel, v) / eye_width)

    eye_height = float(np.linalg.norm(lid_vec))
    ear = eye_height / eye_width

    lid_mid = 0.5 * (top_mean + bot_mean)
    ry_lid = float(np.dot(p_iris - lid_mid, v) / max(eye_height, eye_width * 0.15))

    return rx, ry_corner, ry_lid, ear, iris_norm_xy


def _extract_head_yaw_pitch(
    face_landmarks: Sequence[Any],
    transform_matrix: Optional[np.ndarray],
    aspect_ratio: float,
) -> tuple[float, float, tuple[float, float]]:
    """Extract pure 3D head (yaw, pitch) from MediaPipe rotation matrix (zero translation drift)."""
    if transform_matrix is not None:
        mat = np.asarray(transform_matrix, dtype=np.float64)
        if mat.shape == (4, 4):
            r = mat[:3, :3]
            fwd = r @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            fx, fy, fz = float(fwd[0]), float(fwd[1]), float(fwd[2])
            if fz < 0.0:
                fx, fy, fz = -fx, -fy, -fz
            fz_safe = max(fz, 0.30)
            yaw = float(math.atan2(fx, fz_safe))
            pitch = float(math.atan2(-fy, fz_safe))  # +down, -up
            return yaw, pitch, (float(fx / fz_safe), float(-fy / fz_safe))

    # Geometric landmark fallback.
    p_nose = _lm_3d(face_landmarks, NOSE_TIP, aspect_ratio)[:2]
    p_r = _lm_3d(face_landmarks, RIGHT_EYE_OUTER, aspect_ratio)[:2]
    p_l = _lm_3d(face_landmarks, LEFT_EYE_OUTER, aspect_ratio)[:2]
    p_fh = _lm_3d(face_landmarks, FOREHEAD, aspect_ratio)[:2]
    p_ch = _lm_3d(face_landmarks, CHIN, aspect_ratio)[:2]

    iod = max(float(np.linalg.norm(p_l - p_r)), 1e-4)
    eye_mid = 0.5 * (p_l + p_r)
    face_mid_y = 0.5 * (p_fh[1] + p_ch[1])
    face_h = max(abs(p_ch[1] - p_fh[1]), 1e-4)

    yaw = float((p_nose[0] - eye_mid[0]) / iod)
    pitch = float((p_nose[1] - face_mid_y) / face_h)
    return yaw, pitch, (yaw, pitch)


def extract_gaze_observation(
    face_landmarks: Sequence[Any],
    blendshapes: Optional[Sequence[Any]] = None,
    transform_matrix: Optional[np.ndarray] = None,
    blink_threshold: float = 0.52,
    aspect_ratio: float = 16.0 / 9.0,
) -> Optional[GazeObservation]:
    """Extract strictly decoupled 7D eye + pure 3D head orientation features."""
    if len(face_landmarks) < 478:
        return None

    r_rx, r_ry, r_ry_lid, r_ear, r_iris_xy = _eye_local_coords_3d(
        face_landmarks,
        RIGHT_EYE_OUTER,
        RIGHT_EYE_INNER,
        RIGHT_IRIS_ALL,
        RIGHT_EYE_TOP,
        RIGHT_EYE_BOTTOM,
        aspect_ratio=aspect_ratio,
    )
    l_rx, l_ry, l_ry_lid, l_ear, l_iris_xy = _eye_local_coords_3d(
        face_landmarks,
        LEFT_EYE_OUTER,
        LEFT_EYE_INNER,
        LEFT_IRIS_ALL,
        LEFT_EYE_TOP,
        LEFT_EYE_BOTTOM,
        aspect_ratio=aspect_ratio,
    )

    iris_x = 0.5 * (r_rx + l_rx)
    iris_y = 0.5 * (r_ry + l_ry)
    lid_y = 0.5 * (r_ry_lid + l_ry_lid)

    bs: dict[str, float] = {}
    if blendshapes:
        for item in blendshapes:
            bs[str(item.category_name)] = float(item.score)

    look_right = 0.5 * (bs.get("eyeLookOutRight", 0.0) + bs.get("eyeLookInLeft", 0.0))
    look_left = 0.5 * (bs.get("eyeLookInRight", 0.0) + bs.get("eyeLookOutLeft", 0.0))
    blend_x = look_right - look_left

    look_down = 0.5 * (bs.get("eyeLookDownLeft", 0.0) + bs.get("eyeLookDownRight", 0.0))
    look_up = 0.5 * (bs.get("eyeLookUpLeft", 0.0) + bs.get("eyeLookUpRight", 0.0))
    blend_y = look_down - look_up

    mean_ear = 0.5 * (r_ear + l_ear)
    if "eyeBlinkLeft" in bs and "eyeBlinkRight" in bs:
        blink_score = 0.5 * (bs["eyeBlinkLeft"] + bs["eyeBlinkRight"])
    else:
        blink_score = float(np.clip((0.24 - mean_ear) / 0.14, 0.0, 1.0))
    is_blinking = blink_score >= blink_threshold or mean_ear < 0.14

    yaw, pitch, fwd_xy = _extract_head_yaw_pitch(face_landmarks, transform_matrix, aspect_ratio)

    features = np.array(
        [
            iris_x,   # 0 (X)
            blend_x,  # 1 (X)
            yaw,      # 2 (X)
            iris_y,   # 3 (Y)
            lid_y,    # 4 (Y)
            blend_y,  # 5 (Y)
            pitch,    # 6 (Y)
        ],
        dtype=np.float64,
    )

    eye_corners = [
        (float(face_landmarks[RIGHT_EYE_OUTER].x), float(face_landmarks[RIGHT_EYE_OUTER].y)),
        (float(face_landmarks[RIGHT_EYE_INNER].x), float(face_landmarks[RIGHT_EYE_INNER].y)),
        (float(face_landmarks[LEFT_EYE_INNER].x), float(face_landmarks[LEFT_EYE_INNER].y)),
        (float(face_landmarks[LEFT_EYE_OUTER].x), float(face_landmarks[LEFT_EYE_OUTER].y)),
    ]
    nose_xy = (float(face_landmarks[NOSE_TIP].x), float(face_landmarks[NOSE_TIP].y))

    return GazeObservation(
        features=features,
        head_fwd_xy=fwd_xy,
        nose_xy=nose_xy,
        blink_score=float(blink_score),
        is_blinking=is_blinking,
        right_iris_xy=r_iris_xy,
        left_iris_xy=l_iris_xy,
        eye_corners_xy=eye_corners,
        head_yaw=yaw,
        head_pitch=pitch,
    )


def _expand_x_basis(z_x: np.ndarray) -> np.ndarray:
    """Strictly horizontal basis: [1, iris_x, blend_x, head_yaw, iris_x^2]."""
    single = z_x.ndim == 1
    mat = z_x[None, :] if single else z_x
    ones = np.ones((mat.shape[0], 1), dtype=np.float64)
    quad = mat[:, 0:1] * mat[:, 0:1]
    out = np.hstack([ones, mat, quad])
    return out[0] if single else out


def _expand_y_basis(z_y: np.ndarray) -> np.ndarray:
    """Strictly vertical basis: [1, iris_y, lid_y, blend_y, head_pitch, iris_y^2]."""
    single = z_y.ndim == 1
    mat = z_y[None, :] if single else z_y
    ones = np.ones((mat.shape[0], 1), dtype=np.float64)
    quad = mat[:, 0:1] * mat[:, 0:1]
    out = np.hstack([ones, mat, quad])
    return out[0] if single else out


def _trim_outliers(samples: np.ndarray) -> np.ndarray:
    if len(samples) < 5:
        return samples
    median = np.median(samples, axis=0)
    dists = np.linalg.norm(samples - median, axis=1)
    mad = float(np.median(dists))
    if mad < 1e-6:
        return samples
    keep = dists <= max(2.2 * 1.4826 * mad, np.percentile(dists, 72))
    filtered = samples[keep]
    return filtered if len(filtered) >= 4 else samples


def _solve_ridge_1d(design: np.ndarray, target_1d: np.ndarray, alpha: float) -> np.ndarray:
    d = design.shape[1]
    pen = np.ones(d, dtype=np.float64)
    pen[0] = 0.0      # never regularize intercept
    pen[-1] = 4.0     # extra shrinkage on quadratic term to prevent edge overshoot
    reg = np.diag(pen * alpha)
    return np.linalg.solve(design.T @ design + reg, design.T @ target_1d)


def build_calibration_targets(mode: str = "13-point") -> list[tuple[float, float]]:
    """Generate evenly spaced screen targets for 9, 13, or 16-point calibration."""
    if mode == "16-point":
        xs = [0.06, 0.35, 0.65, 0.94]
        ys = [0.08, 0.36, 0.64, 0.92]
        grid: list[tuple[float, float]] = [(0.50, 0.50)]
        for row_idx, y in enumerate(ys):
            row_xs = xs if row_idx % 2 == 0 else list(reversed(xs))
            for x in row_xs:
                grid.append((x, y))
        return grid

    xs = [0.07, 0.50, 0.93]
    ys = [0.09, 0.50, 0.91]
    grid = [
        (0.50, 0.50),
        (xs[0], ys[0]),
        (xs[1], ys[0]),
        (xs[2], ys[0]),
        (xs[2], ys[1]),
        (xs[0], ys[1]),
        (xs[0], ys[2]),
        (xs[1], ys[2]),
        (xs[2], ys[2]),
    ]
    if mode == "13-point":
        grid.extend(
            [
                (0.28, 0.28),
                (0.72, 0.28),
                (0.72, 0.72),
                (0.28, 0.72),
            ]
        )
    return grid


# Looked at after fitting. Away from every calibration target, so they show the real error.
CHECK_TARGETS = ((0.50, 0.24), (0.82, 0.38), (0.62, 0.80), (0.20, 0.80), (0.18, 0.46))


def build_calibration_steps(mode: str = "13-point") -> list[CalibrationStep]:
    """The grid, then the check points.

    On every grid target the eyes arrive first and the head follows. The same target is then seen
    with several head angles, which lets the fit tell eye and head movement apart, and the angles
    stay in the range of everyday use. Users who keep the head still or turn it at once still
    give valid samples.
    """
    steps = [
        CalibrationStep(pt, "Noktaya bak, başını da yavaşça ona doğru çevir.", samples_needed=42)
        for pt in build_calibration_targets(mode)
    ]
    steps += [
        CalibrationStep(pt, "Noktaya her zamanki gibi bak.", samples_needed=20, kind="check")
        for pt in CHECK_TARGETS
    ]
    return steps


# Noise-floor std per feature to prevent micro-jitter amplification on low-variance axes.
_STD_FLOOR = np.array([0.025, 0.08, 0.05, 0.010, 0.018, 0.045, 0.04], dtype=np.float64)
# ResNet yaw/pitch are radians; a ~1.7 degree floor keeps model noise from being amplified.
_NN_STD_FLOOR = np.array([0.03, 0.03], dtype=np.float64)

FUSED_FEATURE_DIM = RAW_FEATURE_DIM + 2  # + [nn_yaw, nn_pitch]
FUSED_X_BASIS_DIM = X_BASIS_DIM + 1  # [1, iris_x, blend_x, head_yaw, nn_yaw, iris_x^2]
FUSED_Y_BASIS_DIM = Y_BASIS_DIM + 1  # [1, iris_y, lid_y, blend_y, head_pitch, nn_pitch, iris_y^2]
# The iris+AI model is fitted only when every target point has at least this many 9D samples.
_MIN_FUSED_SAMPLES_PER_POINT = 4
# Positions of head_yaw / head_pitch inside each axis group; only these are scaled by head_gain.
_HEAD_X_POS = 2
_HEAD_Y_POS = 3


@dataclass(frozen=True, eq=False)
class _FeatureLayout:
    """Which raw feature columns feed the X and Y models."""

    dim: int
    x_idx: tuple[int, ...]
    y_idx: tuple[int, ...]
    std_floor: np.ndarray

    @property
    def x_basis_dim(self) -> int:
        return len(self.x_idx) + 2

    @property
    def y_basis_dim(self) -> int:
        return len(self.y_idx) + 2


IRIS_LAYOUT = _FeatureLayout(RAW_FEATURE_DIM, (0, 1, 2), (3, 4, 5, 6), _STD_FLOOR)
FUSED_LAYOUT = _FeatureLayout(
    FUSED_FEATURE_DIM, (0, 1, 2, 7), (3, 4, 5, 6, 8), np.concatenate([_STD_FLOOR, _NN_STD_FLOOR])
)


@dataclass
class _RidgeModel:
    """One fitted decoupled X/Y ridge model over a feature layout."""

    layout: _FeatureLayout
    mean: np.ndarray
    std: np.ndarray
    weights_x: np.ndarray
    weights_y: np.ndarray
    cv_rmse: float
    best_alpha: float
    n_samples: int = 0
    bias_offset: tuple[float, float] = (0.0, 0.0)
    group_errors: tuple[float, ...] = ()  # error at each fitted target when it is left out

    def predict_raw(self, features: np.ndarray, head_gain: float = 1.0) -> tuple[float, float]:
        z = (np.asarray(features[: self.layout.dim], dtype=np.float64) - self.mean) / self.std
        gain = max(0.0, min(1.8, float(head_gain)))
        z_x = z[list(self.layout.x_idx)]
        z_y = z[list(self.layout.y_idx)]
        z_x[_HEAD_X_POS] *= gain
        z_y[_HEAD_Y_POS] *= gain
        z_x = np.clip(z_x, -3.5, 3.5)
        z_y = np.clip(z_y, -3.5, 3.5)
        px = float(_expand_x_basis(z_x) @ self.weights_x)
        py = float(_expand_y_basis(z_y) @ self.weights_y)
        return px, py

    def predict(self, features: np.ndarray, head_gain: float = 1.0) -> tuple[float, float]:
        rx, ry = self.predict_raw(features, head_gain=head_gain)
        return (
            float(np.clip(rx + self.bias_offset[0], 0.0, 1.0)),
            float(np.clip(ry + self.bias_offset[1], 0.0, 1.0)),
        )


def _quality_label(cv_rmse: float) -> str:
    if cv_rmse <= 0.085:
        return "Yuksek Hassasiyet"
    if cv_rmse <= 0.145:
        return "Iyi"
    return "Orta (Tekrar kalibre edilebilir)"


def _fit_model(
    layout: _FeatureLayout,
    groups: Sequence[tuple[tuple[float, float], np.ndarray]],
) -> _RidgeModel:
    """Fit independent X and Y ridge models via Leave-One-Point-Out CV."""
    x_idx = list(layout.x_idx)
    y_idx = list(layout.y_idx)
    per_point_f: list[np.ndarray] = []
    per_point_t: list[np.ndarray] = []
    point_means_f: list[np.ndarray] = []
    point_means_t: list[np.ndarray] = []

    for target_xy, samples in groups:
        arr = _trim_outliers(samples[:, : layout.dim])
        t_arr = np.tile(np.array(target_xy, dtype=np.float64), (len(arr), 1))
        per_point_f.append(arr)
        per_point_t.append(t_arr)
        point_means_f.append(np.mean(arr, axis=0))
        point_means_t.append(np.array(target_xy, dtype=np.float64))

    all_f = np.vstack(per_point_f)
    all_t = np.vstack(per_point_t)
    mean = np.mean(all_f, axis=0)
    std = np.maximum(np.std(all_f, axis=0), layout.std_floor)

    # Strong regularization grid (>= 0.35) prevents tiny head movements from exploding.
    alphas = (0.35, 0.8, 1.8, 4.0, 9.0, 20.0)
    n_points = len(per_point_f)

    # Precompute folds for X and Y separately.
    folds_x: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    folds_y: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for hold_idx in range(n_points):
        tr_f = np.vstack([per_point_f[i] for i in range(n_points) if i != hold_idx])
        tr_t = np.vstack([per_point_t[i] for i in range(n_points) if i != hold_idx])
        f_mean = np.mean(tr_f, axis=0)
        f_std = np.maximum(np.std(tr_f, axis=0), layout.std_floor)
        z_tr = (tr_f - f_mean) / f_std
        z_val = (point_means_f[hold_idx] - f_mean) / f_std

        folds_x.append(
            (_expand_x_basis(z_tr[:, x_idx]), tr_t[:, 0], _expand_x_basis(z_val[x_idx]), float(point_means_t[hold_idx][0]))
        )
        folds_y.append(
            (_expand_y_basis(z_tr[:, y_idx]), tr_t[:, 1], _expand_y_basis(z_val[y_idx]), float(point_means_t[hold_idx][1]))
        )

    def best_alpha_for(
        folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ) -> tuple[float, np.ndarray]:
        """The alpha with the lowest left-out error, and its squared error per target."""
        best_alpha, best_mse, best_errs = 1.8, float("inf"), np.zeros(n_points)
        for alpha in alphas:
            errs = []
            for d_tr, y_tr, d_val, y_val in folds:
                scale = len(d_tr) / max(n_points, 1)
                w = _solve_ridge_1d(d_tr, y_tr, alpha * scale)
                diff = float(d_val @ w) - y_val
                errs.append(diff * diff)
            mse = float(np.mean(errs))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha
                best_errs = np.asarray(errs)
        return best_alpha, best_errs

    best_alpha_x, sq_x = best_alpha_for(folds_x)
    best_alpha_y, sq_y = best_alpha_for(folds_y)

    z_all = (all_f - mean) / std
    scale_all = len(all_f) / max(n_points, 1)
    wx = _solve_ridge_1d(_expand_x_basis(z_all[:, x_idx]), all_t[:, 0], best_alpha_x * scale_all)
    wy = _solve_ridge_1d(_expand_y_basis(z_all[:, y_idx]), all_t[:, 1], best_alpha_y * scale_all)

    return _RidgeModel(
        layout=layout,
        mean=mean,
        std=std,
        weights_x=wx,
        weights_y=wy,
        cv_rmse=math.sqrt(float(np.mean(sq_x) + np.mean(sq_y))),
        best_alpha=float(0.5 * (best_alpha_x + best_alpha_y)),
        n_samples=int(len(all_f)),
        group_errors=tuple(np.sqrt(sq_x + sq_y).tolist()),
    )


CALIBRATION_FILE_VERSION = 7


def _model_to_json(model: _RidgeModel) -> dict[str, Any]:
    return {
        "mean": model.mean.tolist(),
        "std": model.std.tolist(),
        "weights_x": model.weights_x.tolist(),
        "weights_y": model.weights_y.tolist(),
        "bias_offset": [model.bias_offset[0], model.bias_offset[1]],
        "cv_rmse": model.cv_rmse,
        "best_alpha": model.best_alpha,
    }


def _model_from_json(
    layout: _FeatureLayout,
    raw: Any,
    default_cv_rmse: float = 0.0,
) -> Optional[_RidgeModel]:
    """Parse one model; None when it is missing or its shapes do not match the layout."""
    if not isinstance(raw, dict):
        return None
    try:
        mean = np.asarray(raw["mean"], dtype=np.float64)
        std = np.asarray(raw["std"], dtype=np.float64)
        wx = np.asarray(raw["weights_x"], dtype=np.float64)
        wy = np.asarray(raw["weights_y"], dtype=np.float64)
        bo = raw.get("bias_offset", [0.0, 0.0])
        bias = (float(bo[0]), float(bo[1]))
        cv_rmse = float(raw.get("cv_rmse", default_cv_rmse))
        best_alpha = float(raw.get("best_alpha", 1.8))
    except (KeyError, ValueError, TypeError, IndexError):
        return None
    if (
        mean.shape != (layout.dim,)
        or std.shape != (layout.dim,)
        or wx.shape != (layout.x_basis_dim,)
        or wy.shape != (layout.y_basis_dim,)
        or not np.all(np.isfinite(std))
        or np.any(std <= 0.0)
    ):
        return None
    return _RidgeModel(
        layout=layout,
        mean=mean,
        std=std,
        weights_x=wx,
        weights_y=wy,
        cv_rmse=cv_rmse,
        best_alpha=best_alpha,
        bias_offset=bias,
    )


def _summary_from_json(raw: Any) -> Optional[CalibrationSummary]:
    if not isinstance(raw, dict):
        return None
    fused_rmse = raw.get("fused_cv_rmse_norm")
    return CalibrationSummary(
        num_targets=int(raw.get("num_targets", 13)),
        total_samples=int(raw.get("total_samples", 0)),
        cv_rmse_norm=float(raw.get("cv_rmse_norm", 0.0)),
        best_alpha=float(raw.get("best_alpha", 1.8)),
        quality_label=str(raw.get("quality_label", "Kayitli")),
        fused_cv_rmse_norm=float(fused_rmse) if fused_rmse is not None else None,
        checks=_checks_from_json(raw.get("checks")),
    )


def _checks_from_json(raw: Any) -> tuple[CheckPoint, ...]:
    """Check points of a file; none when they are missing or damaged, the models still load."""

    def pair(value: Any) -> tuple[float, float]:
        x, y = value
        return float(x), float(y)

    try:
        return tuple(
            CheckPoint(pair(c["target"]), pair(c["iris"]), pair(c["fused"]) if c.get("fused") is not None else None)
            for c in raw or ()
        )
    except (AttributeError, KeyError, TypeError, ValueError):
        return ()


# A target is measured again when its left-out error is this far above the usual one.
_REPEAT_RATIO = 2.0
_REPEAT_MIN_ERROR = 0.10


@dataclass
class GazeCalibrator:
    """Decoupled X/Y ridge calibrator: an iris-only model (7D) and, when the AI signal was
    present during calibration, an iris+AI model (9D) fitted from the same samples.

    `predict` uses the iris+AI model for 9D input when it exists, otherwise the iris model.
    """

    iris: Optional[_RidgeModel] = None
    fused: Optional[_RidgeModel] = None
    summary: Optional[CalibrationSummary] = None
    _target_groups: list[tuple[tuple[float, float], list[np.ndarray]]] = field(
        default_factory=list, repr=False
    )
    _check_groups: list[tuple[tuple[float, float], list[np.ndarray]]] = field(
        default_factory=list, repr=False
    )

    @property
    def is_calibrated(self) -> bool:
        return self.iris is not None

    @property
    def has_fused(self) -> bool:
        return self.fused is not None

    def clear_samples(self) -> None:
        self._target_groups.clear()

    def add_target_samples(
        self,
        target_xy: tuple[float, float],
        feature_list: Sequence[np.ndarray],
    ) -> None:
        cleaned = [
            np.asarray(f, dtype=np.float64)
            for f in feature_list
            if len(f) in (RAW_FEATURE_DIM, FUSED_FEATURE_DIM)
        ]
        if cleaned:
            self._target_groups.append(((float(target_xy[0]), float(target_xy[1])), cleaned))

    def replace_target_samples(self, index: int, feature_list: Sequence[np.ndarray]) -> None:
        """Swap the samples of the `index`-th added target for a new measurement of it."""
        target, _old = self._target_groups[index]
        self.add_target_samples(target, feature_list)
        self._target_groups[index] = self._target_groups.pop()

    def targets_to_repeat(self, first: int, limit: int = 3) -> list[int]:
        """Which of the `first` targets do not fit the others (user looked away), worst first."""
        model = self.fused if self.fused is not None else self.iris
        if model is None:
            return []
        errors = np.asarray(model.group_errors[:first])
        threshold = max(_REPEAT_MIN_ERROR, _REPEAT_RATIO * float(np.median(errors)))
        return [int(i) for i in np.argsort(-errors)[:limit] if errors[i] > threshold]

    def measure(
        self, target_xy: tuple[float, float], feature_list: Sequence[np.ndarray], head_gain: float = 1.0
    ) -> CheckPoint:
        """Where the fitted models point while the user looks at `target_xy`."""
        if self.iris is None:
            raise ValueError("Kontrol noktasından önce kalibrasyon hesaplanmalı.")
        nine = [f for f in feature_list if len(f) == FUSED_FEATURE_DIM]
        with_ai = self.fused is not None and len(nine) >= _MIN_FUSED_SAMPLES_PER_POINT
        return CheckPoint(
            target=(float(target_xy[0]), float(target_xy[1])),
            iris=self.iris.predict(np.median([f[:RAW_FEATURE_DIM] for f in feature_list], axis=0), head_gain),
            fused=self.fused.predict(np.median(nine, axis=0), head_gain) if with_ai else None,
        )

    def add_check(
        self, target_xy: tuple[float, float], feature_list: Sequence[np.ndarray], head_gain: float = 1.0
    ) -> None:
        """Measure one check point; the measured error replaces the estimate from fitting."""
        point = self.measure(target_xy, feature_list, head_gain)
        assert self.summary is not None
        self._check_groups.append((point.target, list(feature_list)))
        self.summary.checks += (point,)
        used = [p.fused if p.fused is not None else p.iris for p in self.summary.checks]
        diff = np.array(used) - np.array([p.target for p in self.summary.checks])
        self.summary.quality_label = _quality_label(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))

    def save_samples(self, path: Path = CALIBRATION_SAMPLES_PATH) -> None:
        """Write the measured angles behind this calibration (no images)."""

        def rows(groups: list[tuple[tuple[float, float], list[np.ndarray]]]) -> list[dict[str, Any]]:
            return [
                {"target": target, "features": [[round(float(v), 5) for v in f] for f in samples]}
                for target, samples in groups
            ]

        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "targets": rows(self._target_groups), "checks": rows(self._check_groups)}
        path.write_text(json.dumps(payload), encoding="utf-8")

    def adopt(self, other: "GazeCalibrator") -> None:
        """Take over the fitted models of `other`."""
        self.iris, self.fused, self.summary = other.iris, other.fused, other.summary

    def fit(self) -> CalibrationSummary:
        """Fit the iris model from every sample, and the iris+AI model when 9D samples cover every point."""
        if len(self._target_groups) < 5:
            raise ValueError("Kalibrasyon için en az 5 hedef nokta gerekli.")

        iris_groups = [
            (target, np.vstack([f[:RAW_FEATURE_DIM] for f in samples]))
            for target, samples in self._target_groups
        ]
        fused_groups: Optional[list[tuple[tuple[float, float], np.ndarray]]] = []
        for target, samples in self._target_groups:
            nine = [f for f in samples if len(f) == FUSED_FEATURE_DIM]
            if len(nine) < _MIN_FUSED_SAMPLES_PER_POINT:
                fused_groups = None
                break
            fused_groups.append((target, np.vstack(nine)))

        iris = _fit_model(IRIS_LAYOUT, iris_groups)
        fused = _fit_model(FUSED_LAYOUT, fused_groups) if fused_groups else None

        self.iris = iris
        self.fused = fused
        used = fused if fused is not None else iris
        self.summary = CalibrationSummary(
            num_targets=len(iris_groups),
            total_samples=iris.n_samples,
            cv_rmse_norm=float(iris.cv_rmse),
            best_alpha=float(used.best_alpha),
            quality_label=_quality_label(used.cv_rmse),
            fused_cv_rmse_norm=float(fused.cv_rmse) if fused is not None else None,
        )
        return self.summary

    def _model_for(self, features: np.ndarray) -> Optional[_RidgeModel]:
        if len(features) == FUSED_FEATURE_DIM and self.fused is not None:
            return self.fused
        return self.iris

    def recenter_to_center(self, current_features: np.ndarray, head_gain: float = 1.0) -> None:
        """Shift the bias of the model that `current_features` would use so it maps to center."""
        model = self._model_for(current_features)
        if model is None:
            return
        rx, ry = model.predict_raw(current_features, head_gain=head_gain)
        dx = float(np.clip(0.5 - rx, -0.35, 0.35))
        dy = float(np.clip(0.5 - ry, -0.35, 0.35))
        model.bias_offset = (dx, dy)

    def predict(self, features: np.ndarray, head_gain: float = 1.0) -> tuple[float, float]:
        model = self._model_for(features)
        if model is not None:
            return model.predict(features, head_gain=head_gain)

        # Uncalibrated heuristic fallback.
        gain = max(0.0, min(1.8, float(head_gain)))
        est_x = 0.5 + 2.2 * float(features[0]) + 0.35 * float(features[1]) + 0.7 * gain * float(features[2])
        est_y = 0.5 + 3.0 * float(features[3]) + 0.35 * float(features[5]) + 0.9 * gain * float(features[6])
        return float(np.clip(est_x, 0.0, 1.0)), float(np.clip(est_y, 0.0, 1.0))

    def save(self, path: Path = CALIBRATION_PATH) -> None:
        """Write the calibration as version 7: the iris model, and the iris+AI model when fitted."""
        if self.iris is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": CALIBRATION_FILE_VERSION,
            "iris": _model_to_json(self.iris),
            "fused": _model_to_json(self.fused) if self.fused is not None else None,
        }
        if self.summary is not None:
            payload["summary"] = {
                "num_targets": self.summary.num_targets,
                "total_samples": self.summary.total_samples,
                "cv_rmse_norm": self.summary.cv_rmse_norm,
                "best_alpha": self.summary.best_alpha,
                "quality_label": self.summary.quality_label,
                "fused_cv_rmse_norm": self.summary.fused_cv_rmse_norm,
                "checks": [asdict(point) for point in self.summary.checks],
            }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: Path = CALIBRATION_PATH) -> bool:
        """Load a version 7 file, or a version 6 file as the iris model; the file is never rewritten here."""
        if not path.exists():
            return False
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return False
            summary = _summary_from_json(raw.get("summary"))
            version = int(raw.get("version", 0))
            if version == 6:
                iris = _model_from_json(IRIS_LAYOUT, raw, summary.cv_rmse_norm if summary else 0.0)
                fused = None
            elif version == CALIBRATION_FILE_VERSION:
                iris = _model_from_json(IRIS_LAYOUT, raw.get("iris"))
                # A damaged iris+AI section only drops that model; the iris model still loads.
                fused = _model_from_json(FUSED_LAYOUT, raw.get("fused"))
            else:
                return False
            if iris is None:
                return False
            if fused is None and summary is not None:
                summary.fused_cv_rmse_norm = None
            self.iris = iris
            self.fused = fused
            self.summary = summary
            return True
        except (OSError, KeyError, ValueError, TypeError):
            return False

    def reset_calibration(self, path: Path = CALIBRATION_PATH) -> None:
        self.iris = None
        self.fused = None
        self.summary = None
        self._target_groups.clear()
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
