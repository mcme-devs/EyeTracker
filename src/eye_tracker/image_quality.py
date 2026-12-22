"""Is the camera image good enough to calibrate? Light, distance, framing and frame rate.

Lengths are fractions of the image width, so they do not depend on the resolution. Limits come
from test images with simulated sensor noise and distance; they lead to advice, never to a block.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import cv2
import numpy as np

_EYE_OUTER = (33, 263)
_EYE_RINGS = ((33, 133, 159, 145), (263, 362, 386, 374))

# Outer eye corners, about 9 cm apart: 1 m away at the far limit, 30 cm at the near one, for a
# camera that sees 68 degrees.
FAR_EYE_SPAN = 0.065
NEAR_EYE_SPAN = 0.21
DARK_FACE = 70.0  # mean brightness, 0..255
BRIGHT_FACE = 215.0
NOISY_FACE = 3.5  # sensor noise, same scale: a dark room brightened by the camera
BACKLIGHT_RATIO = 1.6  # background against face, when the camera darkened the face for it
GLARE_SHARE = 0.06
MIN_FPS = 20.0
EDGE_MARGIN = 0.02


@dataclass(frozen=True)
class CameraReading:
    """Measurements of one camera image; everything about the face is None without a face."""

    fps: float
    frame_brightness: float
    face_brightness: Optional[float] = None
    background_brightness: Optional[float] = None
    noise: Optional[float] = None
    glare: Optional[float] = None  # share of blown-out pixels around the eyes
    eye_span: Optional[float] = None
    edge_gap: Optional[float] = None  # smallest gap between face and image edge, below 0 when cut off


@dataclass(frozen=True)
class Readiness:
    """One line of advice."""

    name: str
    ok: bool
    text: str


def _noise(gray: np.ndarray) -> float:
    """Noise level from a filter that cancels edges and slopes (Immerkaer); robust to detail."""
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = cv2.filter2D(gray.astype(np.float32), -1, kernel)[1:-1, 1:-1]
    return float(np.median(np.abs(response)) / (0.6745 * 6.0)) if response.size else 0.0


def read_camera(frame_bgr: np.ndarray, landmarks: Optional[Sequence[Any]], fps: float) -> CameraReading:
    height, width = frame_bgr.shape[:2]
    small = cv2.cvtColor(cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    brightness = float(small.mean())
    if landmarks is None:
        return CameraReading(fps=fps, frame_brightness=brightness)

    xs = np.array([p.x for p in landmarks])
    ys = np.array([p.y for p in landmarks])
    left, right, top, bottom = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())

    def crop(x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
        area = frame_bgr[
            max(0, int(y0 * height)) : max(0, int(math.ceil(y1 * height))),
            max(0, int(x0 * width)) : max(0, int(math.ceil(x1 * width))),
        ]
        return cv2.cvtColor(area, cv2.COLOR_BGR2GRAY) if area.size else np.zeros((3, 3), np.uint8)

    # The middle of the face, without hair and background.
    w, h = right - left, bottom - top
    face = crop(left + 0.15 * w, right - 0.15 * w, top + 0.15 * h, bottom - 0.1 * h)
    blown = []
    for ring in _EYE_RINGS:
        ex, ey = xs[list(ring)], ys[list(ring)]
        pad = 0.5 * float(ex.max() - ex.min())
        blown.append(float(np.mean(crop(ex.min() - pad, ex.max() + pad, ey.min() - pad, ey.max() + pad) >= 250)))

    outside = np.ones(small.shape, dtype=bool)
    outside[
        max(0, int((top - 0.4 * h) * 90)) :, max(0, int((left - 0.3 * w) * 160)) : max(0, int((right + 0.3 * w) * 160))
    ] = False  # head and body
    background = float(np.percentile(small[outside], 75)) if outside.sum() >= 200 else None

    a, b = (landmarks[i] for i in _EYE_OUTER)
    span = math.hypot(a.x - b.x, (a.y - b.y) * height / width)
    return CameraReading(
        fps=fps,
        frame_brightness=brightness,
        face_brightness=float(face.mean()),
        background_brightness=background,
        noise=_noise(face),
        glare=max(blown),
        eye_span=span,
        edge_gap=min(left, 1.0 - right, top, 1.0 - bottom),
    )


class ReadinessMonitor:
    """Turns the readings of the last second into stable advice, one line per topic."""

    ROW_COUNT = 4
    WINDOW = 10

    def __init__(self) -> None:
        self._readings: deque[CameraReading] = deque(maxlen=self.WINDOW)

    def add(self, reading: CameraReading) -> None:
        self._readings.append(reading)

    @property
    def face_visible(self) -> bool:
        seen = sum(r.eye_span is not None for r in self._readings)
        return seen > 0 and seen * 2 >= len(self._readings)

    def _typical(self, name: str) -> Optional[float]:
        values = [v for r in self._readings if (v := getattr(r, name)) is not None]
        return float(np.median(values)) if values else None

    def states(self) -> list[Readiness]:
        if not self._readings:
            return [Readiness(name, False, "Kamera bekleniyor") for name in ("Yüz", "Mesafe", "Işık", "Kamera")]
        face, distance, light = self._without_face()
        if self.face_visible:
            face, distance, light = self._face(), self._distance(), self._light()
        return [
            Readiness("Yüz", *face),
            Readiness("Mesafe", *distance),
            Readiness("Işık", *light),
            Readiness("Kamera", *self._camera()),
        ]

    def _without_face(self) -> tuple[tuple[bool, str], ...]:
        dark = (self._typical("frame_brightness") or 0.0) < DARK_FACE / 2
        return (
            (False, "Yüzün görünmüyor. Kameraya dön."),
            (False, "Yüzün görününce ölçülür."),
            (False, "Görüntü çok karanlık. Işığı aç." if dark else "Yüzün görününce ölçülür."),
        )

    def _face(self) -> tuple[bool, str]:
        if (self._typical("edge_gap") or 0.0) < EDGE_MARGIN:
            return False, "Yüzün kadrajdan taşıyor. Kamerayı ortala."
        if (self._typical("glare") or 0.0) > GLARE_SHARE:
            return False, "Göz çevresinde parlama var. Işığın açısını değiştir."
        return True, "Tamamı görünüyor."

    def _distance(self) -> tuple[bool, str]:
        span = self._typical("eye_span") or 0.0
        if span < FAR_EYE_SPAN:
            return False, "Uzaktasın. Kameraya biraz yaklaş."
        if span > NEAR_EYE_SPAN:
            return False, "Çok yakınsın. Biraz geriye çekil."
        return True, "Uygun. Kullanırken de bu mesafede otur."

    def _light(self) -> tuple[bool, str]:
        face = self._typical("face_brightness") or 0.0
        background = self._typical("background_brightness")
        if background is not None and background > max(110.0, BACKLIGHT_RATIO * face) and face < 120.0:
            return False, "Arkan yüzünden parlak. Arkadaki ışığı kapat ya da perdeyi çek."
        if face < DARK_FACE:
            return False, "Yüzün karanlık. Önüne bir ışık koy."
        if face > BRIGHT_FACE:
            return False, "Yüzün aşırı parlak. Işığı biraz uzaklaştır."
        if (self._typical("noise") or 0.0) > NOISY_FACE:
            return False, "Görüntü karıncalı. Önüne bir ışık koy."
        return True, "Yeterli. Kullanırken de aynı ışığı aç."

    def _camera(self) -> tuple[bool, str]:
        fps = self._typical("fps") or 0.0
        if fps <= 0.0:
            return True, "Hız ölçülüyor."
        if fps < MIN_FPS:
            return False, f"Saniyede {fps:.0f} kare geliyor. Işığı artır, çözünürlüğü düşür."
        return True, f"Saniyede {fps:.0f} kare geliyor."
