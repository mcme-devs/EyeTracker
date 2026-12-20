"""Strictly decoupled X/Y 3D-iris + head-angle gaze model (v6).

Designed for desktop monitors including below-monitor phone/webcam setups:
- X axis uses ONLY horizontal signals: [iris_x, blend_x, head_yaw]
- Y axis uses ONLY vertical signals:   [iris_y, lid_y, blend_y, head_pitch]
- Zero cross-axis weights (X never leaks into Y; head roll & chair translation are excluded).
- Uses 3D eye landmarks (when z is available) to prevent 2D foreshortening when turning head.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .config import CALIBRATION_PATH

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


@dataclass
class CalibrationStep:
    """Single target point in the calibration sequence."""

    target_xy: tuple[float, float]
    instruction: str
    settle_seconds: float = 0.42
    samples_needed: int = 30
    is_head_step: bool = False


@dataclass
class CalibrationSummary:
    """Diagnostic summary returned after fitting a calibration model."""

    num_targets: int
    total_samples: int
    cv_rmse_norm: float
    best_alpha: float
    quality_label: str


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


def build_calibration_steps(mode: str = "13-point") -> list[CalibrationStep]:
    """Build smooth spatial calibration steps suited for natural eye+head viewing."""
    return [
        CalibrationStep(
            target_xy=pt,
            instruction="Parlayan noktaya rahatca bakin — ust/yan noktalar icin basini hafifce cevirebilirsin. Iptal: Esc",
            settle_seconds=0.42,
            samples_needed=28,
            is_head_step=False,
        )
        for pt in build_calibration_targets(mode)
    ]


# Noise-floor std per feature to prevent micro-jitter amplification on low-variance axes.
_STD_FLOOR = np.array([0.025, 0.08, 0.05, 0.010, 0.018, 0.045, 0.04], dtype=np.float64)


@dataclass
class GazeCalibrator:
    """Strictly decoupled horizontal & vertical Ridge gaze calibrator (v6)."""

    mean: Optional[np.ndarray] = None      # shape (7,)
    std: Optional[np.ndarray] = None       # shape (7,)
    weights_x: Optional[np.ndarray] = None  # shape (5,)
    weights_y: Optional[np.ndarray] = None  # shape (6,)
    bias_offset: tuple[float, float] = (0.0, 0.0)
    summary: Optional[CalibrationSummary] = None
    _target_groups: list[tuple[tuple[float, float], list[np.ndarray]]] = field(
        default_factory=list, repr=False
    )

    @property
    def is_calibrated(self) -> bool:
        return (
            self.mean is not None
            and self.std is not None
            and self.weights_x is not None
            and self.weights_y is not None
            and self.weights_x.shape == (X_BASIS_DIM,)
            and self.weights_y.shape == (Y_BASIS_DIM,)
        )

    def clear_samples(self) -> None:
        self._target_groups.clear()

    def add_target_samples(
        self,
        target_xy: tuple[float, float],
        feature_list: Sequence[np.ndarray],
    ) -> None:
        cleaned = [np.asarray(f, dtype=np.float64) for f in feature_list if len(f) == RAW_FEATURE_DIM]
        if cleaned:
            self._target_groups.append(((float(target_xy[0]), float(target_xy[1])), cleaned))

    def fit(self) -> CalibrationSummary:
        """Fit completely independent X and Y models via Leave-One-Point-Out CV."""
        if len(self._target_groups) < 5:
            raise ValueError("Kalibrasyon icin en az 5 hedef nokta gerekli.")

        per_point_f: list[np.ndarray] = []
        per_point_t: list[np.ndarray] = []
        point_means_f: list[np.ndarray] = []
        point_means_t: list[np.ndarray] = []

        for target_xy, raw_samples in self._target_groups:
            arr = _trim_outliers(np.vstack(raw_samples))
            t_arr = np.tile(np.array(target_xy, dtype=np.float64), (len(arr), 1))
            per_point_f.append(arr)
            per_point_t.append(t_arr)
            point_means_f.append(np.mean(arr, axis=0))
            point_means_t.append(np.array(target_xy, dtype=np.float64))

        all_f = np.vstack(per_point_f)
        all_t = np.vstack(per_point_t)
        mean = np.mean(all_f, axis=0)
        std = np.maximum(np.std(all_f, axis=0), _STD_FLOOR)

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
            f_std = np.maximum(np.std(tr_f, axis=0), _STD_FLOOR)
            z_tr = (tr_f - f_mean) / f_std
            z_val = (point_means_f[hold_idx] - f_mean) / f_std

            folds_x.append(
                (_expand_x_basis(z_tr[:, :3]), tr_t[:, 0], _expand_x_basis(z_val[:3]), float(point_means_t[hold_idx][0]))
            )
            folds_y.append(
                (_expand_y_basis(z_tr[:, 3:]), tr_t[:, 1], _expand_y_basis(z_val[3:]), float(point_means_t[hold_idx][1]))
            )

        best_alpha_x, best_mse_x = 1.8, float("inf")
        for alpha in alphas:
            errs = []
            for d_tr, y_tr, d_val, y_val in folds_x:
                scale = len(d_tr) / max(n_points, 1)
                w = _solve_ridge_1d(d_tr, y_tr, alpha * scale)
                diff = float(d_val @ w) - y_val
                errs.append(diff * diff)
            mse = float(np.mean(errs))
            if mse < best_mse_x:
                best_mse_x = mse
                best_alpha_x = alpha

        best_alpha_y, best_mse_y = 1.8, float("inf")
        for alpha in alphas:
            errs = []
            for d_tr, y_tr, d_val, y_val in folds_y:
                scale = len(d_tr) / max(n_points, 1)
                w = _solve_ridge_1d(d_tr, y_tr, alpha * scale)
                diff = float(d_val @ w) - y_val
                errs.append(diff * diff)
            mse = float(np.mean(errs))
            if mse < best_mse_y:
                best_mse_y = mse
                best_alpha_y = alpha

        z_all = (all_f - mean) / std
        scale_all = len(all_f) / max(n_points, 1)
        wx = _solve_ridge_1d(_expand_x_basis(z_all[:, :3]), all_t[:, 0], best_alpha_x * scale_all)
        wy = _solve_ridge_1d(_expand_y_basis(z_all[:, 3:]), all_t[:, 1], best_alpha_y * scale_all)

        cv_rmse = math.sqrt(best_mse_x + best_mse_y)
        if cv_rmse <= 0.085:
            quality = "Yuksek Hassasiyet"
        elif cv_rmse <= 0.145:
            quality = "Iyi"
        else:
            quality = "Orta (Tekrar kalibre edilebilir)"

        self.mean = mean
        self.std = std
        self.weights_x = wx
        self.weights_y = wy
        self.bias_offset = (0.0, 0.0)
        self.summary = CalibrationSummary(
            num_targets=n_points,
            total_samples=int(len(all_f)),
            cv_rmse_norm=float(cv_rmse),
            best_alpha=float(0.5 * (best_alpha_x + best_alpha_y)),
            quality_label=quality,
        )
        return self.summary

    def recenter_to_center(self, current_features: np.ndarray, head_gain: float = 1.0) -> None:
        if not self.is_calibrated:
            return
        rx, ry = self._predict_raw(current_features, head_gain=head_gain)
        dx = float(np.clip(0.5 - rx, -0.35, 0.35))
        dy = float(np.clip(0.5 - ry, -0.35, 0.35))
        self.bias_offset = (dx, dy)

    def _predict_raw(self, features: np.ndarray, head_gain: float = 1.0) -> tuple[float, float]:
        assert (
            self.mean is not None
            and self.std is not None
            and self.weights_x is not None
            and self.weights_y is not None
        )
        z = (features - self.mean) / self.std
        gain = max(0.0, min(1.8, float(head_gain)))
        z_x = np.array([z[0], z[1], z[2] * gain], dtype=np.float64)
        z_y = np.array([z[3], z[4], z[5], z[6] * gain], dtype=np.float64)
        z_x = np.clip(z_x, -3.5, 3.5)
        z_y = np.clip(z_y, -3.5, 3.5)
        px = float(_expand_x_basis(z_x) @ self.weights_x)
        py = float(_expand_y_basis(z_y) @ self.weights_y)
        return px, py

    def predict(self, features: np.ndarray, head_gain: float = 1.0) -> tuple[float, float]:
        if self.is_calibrated:
            rx, ry = self._predict_raw(features, head_gain=head_gain)
            return (
                float(np.clip(rx + self.bias_offset[0], 0.0, 1.0)),
                float(np.clip(ry + self.bias_offset[1], 0.0, 1.0)),
            )

        # Uncalibrated heuristic fallback.
        gain = max(0.0, min(1.8, float(head_gain)))
        est_x = 0.5 + 2.2 * float(features[0]) + 0.35 * float(features[1]) + 0.7 * gain * float(features[2])
        est_y = 0.5 + 3.0 * float(features[3]) + 0.35 * float(features[5]) + 0.9 * gain * float(features[6])
        return float(np.clip(est_x, 0.0, 1.0)), float(np.clip(est_y, 0.0, 1.0))

    def save(self, path: Path = CALIBRATION_PATH) -> None:
        if not self.is_calibrated:
            return
        assert (
            self.mean is not None
            and self.std is not None
            and self.weights_x is not None
            and self.weights_y is not None
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 6,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights_x": self.weights_x.tolist(),
            "weights_y": self.weights_y.tolist(),
            "bias_offset": [self.bias_offset[0], self.bias_offset[1]],
        }
        if self.summary is not None:
            payload["summary"] = {
                "num_targets": self.summary.num_targets,
                "total_samples": self.summary.total_samples,
                "cv_rmse_norm": self.summary.cv_rmse_norm,
                "best_alpha": self.summary.best_alpha,
                "quality_label": self.summary.quality_label,
            }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: Path = CALIBRATION_PATH) -> bool:
        if not path.exists():
            return False
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if int(raw.get("version", 0)) != 6:
                return False
            mean = np.asarray(raw["mean"], dtype=np.float64)
            std = np.asarray(raw["std"], dtype=np.float64)
            wx = np.asarray(raw["weights_x"], dtype=np.float64)
            wy = np.asarray(raw["weights_y"], dtype=np.float64)
            if (
                mean.shape != (RAW_FEATURE_DIM,)
                or std.shape != (RAW_FEATURE_DIM,)
                or wx.shape != (X_BASIS_DIM,)
                or wy.shape != (Y_BASIS_DIM,)
            ):
                return False
            self.mean = mean
            self.std = std
            self.weights_x = wx
            self.weights_y = wy
            bo = raw.get("bias_offset", [0.0, 0.0])
            self.bias_offset = (float(bo[0]), float(bo[1]))
            if isinstance(raw.get("summary"), dict):
                s = raw["summary"]
                self.summary = CalibrationSummary(
                    num_targets=int(s.get("num_targets", 13)),
                    total_samples=int(s.get("total_samples", 0)),
                    cv_rmse_norm=float(s.get("cv_rmse_norm", 0.0)),
                    best_alpha=float(s.get("best_alpha", 1.8)),
                    quality_label=str(s.get("quality_label", "Kayitli")),
                )
            return True
        except (OSError, KeyError, ValueError, TypeError):
            return False

    def reset_calibration(self, path: Path = CALIBRATION_PATH) -> None:
        self.mean = None
        self.std = None
        self.weights_x = None
        self.weights_y = None
        self.bias_offset = (0.0, 0.0)
        self.summary = None
        self._target_groups.clear()
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass
