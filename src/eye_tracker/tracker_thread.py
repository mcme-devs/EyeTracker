"""Fast 30 FPS 1080p MediaPipe 3D-iris + head-angle tracking thread."""

from __future__ import annotations

import os
import sys
import threading
import time
import urllib.request
from typing import Any, Callable, Optional, Sequence

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from .config import FACE_LANDMARKER_MODEL_PATH, FACE_LANDMARKER_MODEL_URL
from .filters import GazeSmoother
from .gaze_model import GazeCalibrator, GazeObservation, extract_gaze_observation
from .image_quality import read_camera

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


def _camera_attempts(target_width: int) -> list[tuple[int, bool]]:
    """Return (backend, use_mjpg) pairs to try in order for this platform.

    MJPG is tried first at 1280 px and above, where raw YUYV cannot hold 30 FPS over USB.
    """
    want_mjpg = target_width >= 1280
    if sys.platform.startswith("linux"):
        return [
            (cv2.CAP_V4L2, want_mjpg),
            (cv2.CAP_V4L2, False),
            (cv2.CAP_ANY, False),
        ]
    if sys.platform == "win32":
        return [
            (cv2.CAP_DSHOW, want_mjpg),
            (cv2.CAP_DSHOW, False),
            (cv2.CAP_MSMF, False),
            (cv2.CAP_ANY, False),
        ]
    return [(cv2.CAP_ANY, False)]


def enumerate_cameras(max_index: int = 4) -> list[tuple[int, str]]:
    """Probe available camera indices with the platform's primary capture backend."""
    primary_backend = _camera_attempts(0)[0][0]
    found: list[tuple[int, str]] = []
    for idx in range(max_index + 1):
        cap = cv2.VideoCapture(idx, primary_backend)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            found.append((idx, f"Kamera {idx}"))
    if not found:
        found.append((0, "Kamera 0 (varsayılan)"))
    return found


def ensure_landmarker_model() -> str:
    """Ensure the MediaPipe face_landmarker.task bundle exists locally."""
    if FACE_LANDMARKER_MODEL_PATH.exists() and FACE_LANDMARKER_MODEL_PATH.stat().st_size > 1_000_000:
        return str(FACE_LANDMARKER_MODEL_PATH)
    FACE_LANDMARKER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = FACE_LANDMARKER_MODEL_PATH.with_suffix(".task.tmp")
    urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, tmp_path)
    tmp_path.replace(FACE_LANDMARKER_MODEL_PATH)
    return str(FACE_LANDMARKER_MODEL_PATH)


def _open_camera(
    index: int,
    target_width: int = 1920,
    target_height: int = 1080,
) -> tuple[Optional[cv2.VideoCapture], int, int]:
    """Open webcam at target resolution, preferring MJPG for locked 30 FPS 1080p."""
    for backend, use_mjpg in _camera_attempts(target_width):
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        if use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        for _ in range(6):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                return cap, int(w), int(h)
            time.sleep(0.03)
        cap.release()
    return None, 0, 0


def _load_neural_estimator() -> Any:
    """Import lazily so a missing or broken onnxruntime only turns the AI signal off."""
    from .neural_gaze import NeuralGazeEstimator

    return NeuralGazeEstimator()


class EyeTrackerThread(QThread):
    """Captures 1080p frames and extracts decoupled 3D iris + head-angle gaze at ~30 FPS."""

    gaze_updated = pyqtSignal(float, float, bool, bool)  # x_norm, y_norm, face_ok, is_blinking
    observation_ready = pyqtSignal(object)  # GazeObservation
    reading_ready = pyqtSignal(object)  # CameraReading, while set_measure_camera is on
    frame_ready = pyqtSignal(QImage)
    status_changed = pyqtSignal(str, str)  # state_code, human_message
    resolution_changed = pyqtSignal(int, int)
    backend_changed = pyqtSignal(str)
    ai_state_changed = pyqtSignal(bool)  # True while the ResNet34 signal feeds tracking
    fps_updated = pyqtSignal(float)

    def __init__(
        self,
        calibrator: GazeCalibrator,
        camera_index: int = 0,
        target_width: int = 1920,
        target_height: int = 1080,
        mirror_camera: bool = True,
        smoothing: float = 0.65,
        head_gain: float = 1.0,
        blink_threshold: float = 0.52,
        show_preview: bool = True,
        neural_factory: Optional[Callable[[], Any]] = _load_neural_estimator,
    ) -> None:
        super().__init__()
        self._calibrator = calibrator
        self._smoother = GazeSmoother(smoothing=smoothing)
        self._lock = threading.Lock()

        self._camera_index = camera_index
        self._target_width = int(target_width)
        self._target_height = int(target_height)
        self._mirror_camera = mirror_camera
        self._head_gain = max(0.0, min(1.8, float(head_gain)))
        self._blink_threshold = blink_threshold
        self._show_preview = show_preview
        self._measure_camera = False
        self._paused = False
        self._running = True
        self._restart_camera = False
        self._last_features: Optional[np.ndarray] = None
        self._neural_factory = neural_factory
        self._neural: Optional[Any] = None  # NeuralGazeEstimator, or None when it failed to load

    @property
    def ai_enabled(self) -> bool:
        return self._neural is not None and bool(self._neural.ai_enabled)

    def backend_label(self) -> str:
        """Which signal tracks the gaze and on what hardware, e.g. "İris + AI · GPU (WebGPU)"."""
        neural = self._neural
        if neural is None:
            return "İris · CPU"
        if neural.ai_enabled:
            return f"İris + AI · {neural.backend_label}"
        if neural.disabled_reason == "slow":
            return f"İris · {neural.backend_label} yavaş ({neural.latency_ms:.0f} ms)"
        if neural.disabled_reason == "error":
            return "İris · AI hata verdi"
        return f"İris · {neural.backend_label}"

    def _init_neural(self) -> None:
        """Load the ResNet34 gaze model; any failure leaves tracking iris-only."""
        self._neural = None
        if self._neural_factory is None:
            return
        self.status_changed.emit("loading", "GPU bakış modeli hazırlanıyor")
        try:
            self._neural = self._neural_factory()
        except Exception:
            self._neural = None

    def _neural_signal(
        self,
        frame_bgr: np.ndarray,
        landmarks: Sequence[Any],
    ) -> Optional[np.ndarray]:
        """ResNet34 [yaw, pitch] for this frame, or None while the AI signal is off."""
        neural = self._neural
        if neural is None or not neural.ai_enabled:
            return None
        fh, fw = frame_bgr.shape[:2]
        bbox = neural.compute_face_bbox(landmarks, fw, fh)
        if bbox is None:
            return None
        x1, y1, x2, y2 = bbox
        result = neural.estimate_from_crop_bgr(frame_bgr[y1:y2, x1:x2])
        if result is None:
            if not neural.ai_enabled:
                self.status_changed.emit(
                    "ready", "GPU modeli hata verdi, iris takibiyle sürüyor"
                )
                self.backend_changed.emit(self.backend_label())
                self.ai_state_changed.emit(False)
            return None
        return np.array(result, dtype=np.float64)

    def recenter_now(self) -> bool:
        """Snap current gaze features to screen center (0.5, 0.5) to cancel posture drift."""
        with self._lock:
            feat = self._last_features
            gain = self._head_gain
        if feat is None or not self._calibrator.is_calibrated:
            return False
        self._calibrator.recenter_to_center(feat, head_gain=gain)
        self._calibrator.save()
        with self._lock:
            self._smoother.reset()
        return True

    def set_camera_index(self, index: int) -> None:
        with self._lock:
            if self._camera_index != index:
                self._camera_index = index
                self._restart_camera = True

    def set_resolution(self, width: int, height: int) -> None:
        with self._lock:
            if self._target_width != width or self._target_height != height:
                self._target_width = int(width)
                self._target_height = int(height)
                self._restart_camera = True

    def request_reconnect(self) -> None:
        with self._lock:
            self._restart_camera = True

    def set_mirror_camera(self, enabled: bool) -> None:
        with self._lock:
            self._mirror_camera = bool(enabled)

    def set_smoothing(self, value: float) -> None:
        with self._lock:
            self._smoother.set_smoothing(value)

    def set_head_gain(self, value: float) -> None:
        with self._lock:
            self._head_gain = max(0.0, min(1.8, float(value)))

    def set_show_preview(self, enabled: bool) -> None:
        with self._lock:
            self._show_preview = bool(enabled)

    def set_measure_camera(self, enabled: bool) -> None:
        """Emit `reading_ready` with light, distance and framing of the camera image."""
        with self._lock:
            self._measure_camera = bool(enabled)

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            if not paused:
                self._smoother.reset()

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def _create_landmarker(self, model_path: str) -> FaceLandmarker:
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        return FaceLandmarker.create_from_options(options)

    def _draw_preview(
        self,
        frame_rgb: np.ndarray,
        obs: Optional[GazeObservation],
    ) -> QImage:
        """Downscale 1080p frame to compact preview size and draw iris + 3D head-direction cues."""
        src_h, src_w = frame_rgb.shape[:2]
        preview_w = 640
        preview_h = max(1, int(round(src_h * (preview_w / max(src_w, 1)))))
        if src_w > preview_w:
            preview = cv2.resize(frame_rgb, (preview_w, preview_h), interpolation=cv2.INTER_LINEAR)
        else:
            preview = frame_rgb.copy()

        h, w, _ = preview.shape

        if obs is not None:
            for cx, cy in obs.eye_corners_xy:
                cv2.circle(preview, (int(cx * w), int(cy * h)), 2, (148, 163, 184), -1, cv2.LINE_AA)

            iris_color = (245, 158, 11) if obs.is_blinking else (34, 211, 238)
            for ix, iy in (obs.right_iris_xy, obs.left_iris_xy):
                px, py = int(ix * w), int(iy * h)
                cv2.circle(preview, (px, py), 5, iris_color, 1, cv2.LINE_AA)
                cv2.circle(preview, (px, py), 2, iris_color, -1, cv2.LINE_AA)

            nx, ny = int(obs.nose_xy[0] * w), int(obs.nose_xy[1] * h)
            vx, vy = obs.head_fwd_xy
            cv2.arrowedLine(
                preview,
                (nx, ny),
                (int(nx + vx * 80.0), int(ny + vy * 80.0)),
                (248, 250, 252),
                2,
                cv2.LINE_AA,
                tipLength=0.25,
            )

        qimg = QImage(preview.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        return qimg.copy()

    def run(self) -> None:
        self.status_changed.emit("loading", "Yüz modeli hazırlanıyor")
        try:
            lm_path = ensure_landmarker_model()
            landmarker = self._create_landmarker(lm_path)
        except Exception as exc:
            self.status_changed.emit("error", f"Model yüklenemedi: {exc}")
            return
        self._init_neural()
        self.backend_changed.emit(self.backend_label())
        self.ai_state_changed.emit(self.ai_enabled)

        cap: Optional[cv2.VideoCapture] = None
        last_ts_ms = 0
        fps_frames = 0
        frame_index = 0
        last_fps = 0.0
        fps_start = time.perf_counter()
        consecutive_failures = 0

        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    paused = self._paused
                    cam_idx = self._camera_index
                    target_w = self._target_width
                    target_h = self._target_height
                    mirror = self._mirror_camera
                    head_gain = self._head_gain
                    show_preview = self._show_preview
                    measure_camera = self._measure_camera
                    blink_thr = self._blink_threshold
                    need_restart = self._restart_camera
                    self._restart_camera = False

                if need_restart and cap is not None:
                    cap.release()
                    cap = None

                if cap is None:
                    self.status_changed.emit(
                        "loading",
                        f"Kamera {cam_idx} açılıyor ({target_w} × {target_h})",
                    )
                    cap, act_w, act_h = _open_camera(cam_idx, target_w, target_h)
                    if cap is None:
                        self.resolution_changed.emit(0, 0)
                        self.status_changed.emit(
                            "error",
                            f"Kamera {cam_idx} açılamadı. Webcam bağlantısını ya da telefondaki kamera uygulamasını kontrol et.",
                        )
                        for _ in range(15):
                            with self._lock:
                                if not self._running or self._restart_camera:
                                    break
                            time.sleep(0.1)
                        continue
                    consecutive_failures = 0
                    self.resolution_changed.emit(act_w, act_h)
                    self.status_changed.emit("ready", f"Kamera {cam_idx} bağlandı ({act_w} × {act_h})")

                if paused:
                    time.sleep(0.05)
                    continue

                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None or frame_bgr.size == 0:
                    consecutive_failures += 1
                    if consecutive_failures >= 25:
                        cap.release()
                        cap = None
                        self.status_changed.emit(
                            "error",
                            "Kamera akışı kesildi. Kablo ya da Wi-Fi bağlantısını kontrol et.",
                        )
                    else:
                        time.sleep(0.02)
                    continue

                consecutive_failures = 0
                if mirror:
                    frame_bgr = cv2.flip(frame_bgr, 1)

                fh, fw = frame_bgr.shape[:2]
                aspect_ratio = float(fw) / float(max(fh, 1))

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                now = time.perf_counter()
                ts_ms = int(now * 1000)
                if ts_ms <= last_ts_ms:
                    ts_ms = last_ts_ms + 1
                last_ts_ms = ts_ms

                result = landmarker.detect_for_video(mp_image, ts_ms)

                obs: Optional[GazeObservation] = None
                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    blendshapes = result.face_blendshapes[0] if result.face_blendshapes else None
                    transform = (
                        np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
                        if result.facial_transformation_matrixes
                        else None
                    )
                    obs = extract_gaze_observation(
                        landmarks,
                        blendshapes=blendshapes,
                        transform_matrix=transform,
                        blink_threshold=blink_thr,
                        aspect_ratio=aspect_ratio,
                    )

                if obs is not None:
                    obs.neural = self._neural_signal(frame_bgr, landmarks)
                    model_features = obs.model_features()
                    with self._lock:
                        self._last_features = model_features.copy()
                    self.observation_ready.emit(obs)
                    raw_x, raw_y = self._calibrator.predict(model_features, head_gain=head_gain)
                    with self._lock:
                        sx, sy = self._smoother.update(
                            raw_x,
                            raw_y,
                            timestamp=now,
                            is_blinking=obs.is_blinking,
                        )
                    self.gaze_updated.emit(sx, sy, True, obs.is_blinking)
                else:
                    if self._neural is not None:
                        self._neural.reset_bbox_filter()
                    self.gaze_updated.emit(0.5, 0.5, False, False)

                frame_index += 1
                if measure_camera and frame_index % 3 == 0:
                    found = result.face_landmarks[0] if result.face_landmarks else None
                    self.reading_ready.emit(read_camera(frame_bgr, found, last_fps))

                if show_preview:
                    self.frame_ready.emit(self._draw_preview(frame_rgb, obs))

                fps_frames += 1
                elapsed = now - fps_start
                if elapsed >= 0.6:
                    last_fps = fps_frames / elapsed
                    self.fps_updated.emit(last_fps)
                    fps_frames = 0
                    fps_start = now
        finally:
            if cap is not None:
                cap.release()
            landmarker.close()
            if self._neural is not None:
                self._neural.close()
