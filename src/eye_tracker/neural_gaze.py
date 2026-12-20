"""Deep-learning 3D gaze estimation powered by ResNet-34 (Gaze360) via ONNX Runtime."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort

from .config import GAZE_ONNX_MODEL_PATH, GAZE_ONNX_MODEL_URL

# ImageNet mean in [0..255] RGB order for fast C++ fused subtraction in cv2.dnn.blobFromImage.
_IMAGENET_MEAN_255 = (123.675, 116.28, 103.53)
_INV_STD_255 = (
    np.float32(1.0 / (255.0 * 0.229)),
    np.float32(1.0 / (255.0 * 0.224)),
    np.float32(1.0 / (255.0 * 0.225)),
)
_IDX_TENSOR = np.arange(90, dtype=np.float32)


def ensure_gaze_onnx_model() -> str:
    """Ensure the pre-trained ResNet-34 Gaze360 ONNX model exists locally."""
    if GAZE_ONNX_MODEL_PATH.exists() and GAZE_ONNX_MODEL_PATH.stat().st_size > 20_000_000:
        return str(GAZE_ONNX_MODEL_PATH)
    GAZE_ONNX_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = GAZE_ONNX_MODEL_PATH.with_suffix(".onnx.tmp")
    urllib.request.urlretrieve(GAZE_ONNX_MODEL_URL, tmp_path)
    tmp_path.replace(GAZE_ONNX_MODEL_PATH)
    return str(GAZE_ONNX_MODEL_PATH)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class NeuralGazeEstimator:
    """Runs ResNet-34 (Gaze360, 448x448) on DirectML GPU (~14 ms) or CPU.

    Uses DirectML-tuned session options (`enable_mem_pattern=False`, `ORT_SEQUENTIAL`)
    and C++ SIMD `cv2.dnn.blobFromImage` for minimal latency and CPU load.
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        resolved = model_path or ensure_gaze_onnx_model()
        sess_opts = ort.SessionOptions()
        # Crucial for DirectML GPU performance: cuts GTX 1070 latency from ~28ms to ~14ms.
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        preferred = ["DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        available = ort.get_available_providers()
        providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]

        self._session = ort.InferenceSession(resolved, sess_options=sess_opts, providers=providers)
        active = self._session.get_providers()
        if "DmlExecutionProvider" in active:
            self.backend_label = "GPU (DirectML)"
        elif "CUDAExecutionProvider" in active:
            self.backend_label = "GPU (CUDA)"
        else:
            self.backend_label = "CPU"

        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 448
        w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 448
        self._input_size = (w, h)
        self._output_names = [o.name for o in self._session.get_outputs()]
        self._smooth_bbox: Optional[np.ndarray] = None

    def reset_bbox_filter(self) -> None:
        self._smooth_bbox = None

    def compute_face_bbox(
        self,
        face_landmarks: Sequence[Any],
        frame_w: int,
        frame_h: int,
    ) -> Optional[tuple[int, int, int, int]]:
        """Build a temporally smoothed RetinaFace-like face crop box from MediaPipe landmarks."""
        if len(face_landmarks) < 468:
            return None

        xs = np.fromiter((float(face_landmarks[i].x) for i in range(468)), dtype=np.float32, count=468)
        ys = np.fromiter((float(face_landmarks[i].y) for i in range(468)), dtype=np.float32, count=468)

        x_min = float(np.min(xs)) * frame_w
        x_max = float(np.max(xs)) * frame_w
        y_min = float(np.min(ys)) * frame_h
        y_max = float(np.max(ys)) * frame_h

        bw = max(x_max - x_min, 16.0)
        bh = max(y_max - y_min, 16.0)

        x1 = x_min - 0.12 * bw
        x2 = x_max + 0.12 * bw
        y1 = y_min - 0.18 * bh
        y2 = y_max + 0.08 * bh

        raw_box = np.array([x1, y1, x2, y2], dtype=np.float32)
        if self._smooth_bbox is None:
            self._smooth_bbox = raw_box
        else:
            self._smooth_bbox = 0.45 * raw_box + 0.55 * self._smooth_bbox

        ix1 = max(0, min(frame_w - 2, int(round(float(self._smooth_bbox[0])))))
        iy1 = max(0, min(frame_h - 2, int(round(float(self._smooth_bbox[1])))))
        ix2 = max(ix1 + 2, min(frame_w, int(round(float(self._smooth_bbox[2])))))
        iy2 = max(iy1 + 2, min(frame_h, int(round(float(self._smooth_bbox[3])))))
        if (ix2 - ix1) < 24 or (iy2 - iy1) < 24:
            return None
        return ix1, iy1, ix2, iy2

    def _run_blob(self, blob: np.ndarray) -> tuple[float, float]:
        blob[0, 0] *= _INV_STD_255[0]
        blob[0, 1] *= _INV_STD_255[1]
        blob[0, 2] *= _INV_STD_255[2]

        yaw_logits, pitch_logits = self._session.run(
            self._output_names,
            {self._input_name: blob},
        )
        yaw_probs = _softmax(yaw_logits)
        pitch_probs = _softmax(pitch_logits)

        yaw_deg = float(np.sum(yaw_probs * _IDX_TENSOR, axis=1)[0] * 4.0 - 180.0)
        pitch_deg = float(np.sum(pitch_probs * _IDX_TENSOR, axis=1)[0] * 4.0 - 180.0)
        return math.radians(yaw_deg), math.radians(pitch_deg)

    def estimate_from_crop_bgr(self, face_crop_bgr: np.ndarray) -> tuple[float, float]:
        """Predict 3D gaze (yaw_rad, pitch_rad) directly from a BGR face crop using C++ blobFromImage."""
        # swapRB=True converts BGR -> RGB; mean is applied in BGR order before swapRB.
        blob = cv2.dnn.blobFromImage(
            face_crop_bgr,
            scalefactor=1.0,
            size=self._input_size,
            mean=(_IMAGENET_MEAN_255[2], _IMAGENET_MEAN_255[1], _IMAGENET_MEAN_255[0]),
            swapRB=True,
            crop=False,
        )
        return self._run_blob(blob)

    def estimate_from_crop_rgb(self, face_crop_rgb: np.ndarray) -> tuple[float, float]:
        """Predict 3D gaze (yaw_rad, pitch_rad) from an RGB face crop."""
        blob = cv2.dnn.blobFromImage(
            face_crop_rgb,
            scalefactor=1.0,
            size=self._input_size,
            mean=_IMAGENET_MEAN_255,
            swapRB=False,
            crop=False,
        )
        return self._run_blob(blob)

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]
