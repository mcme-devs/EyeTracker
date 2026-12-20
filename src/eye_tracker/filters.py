"""Adaptive signal filters for jitter-free, low-latency gaze smoothing."""

from __future__ import annotations

import math
from typing import Optional


class _LowPassFilter:
    """First-order exponential low-pass filter."""

    def __init__(self) -> None:
        self._initialized = False
        self._hat_x = 0.0

    def reset(self) -> None:
        self._initialized = False
        self._hat_x = 0.0

    def filter(self, value: float, alpha: float) -> float:
        if not self._initialized:
            self._initialized = True
            self._hat_x = value
            return value
        self._hat_x = alpha * value + (1.0 - alpha) * self._hat_x
        return self._hat_x

    @property
    def last_value(self) -> float:
        return self._hat_x


class OneEuroFilter1D:
    """One-Euro adaptive low-pass filter (Casiez et al., CHI 2012).

    Provides heavy jitter suppression during gaze fixations while preserving
    crisp, low-latency responsiveness during rapid saccades.
    """

    def __init__(
        self,
        min_cutoff: float = 0.9,
        beta: float = 1.8,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time: Optional[float] = None
        self._last_raw: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None
        self._last_raw = None

    def update_params(self, min_cutoff: float, beta: float) -> None:
        self.min_cutoff = max(0.05, float(min_cutoff))
        self.beta = max(0.0, float(beta))

    def filter(self, value: float, timestamp: float) -> float:
        if self._last_time is None or self._last_raw is None:
            self._last_time = timestamp
            self._last_raw = value
            return self._x_filter.filter(value, 1.0)

        dt = max(timestamp - self._last_time, 1e-3)
        self._last_time = timestamp

        dx = (value - self._last_raw) / dt
        self._last_raw = value

        a_d = self._alpha(self.d_cutoff, dt)
        edx = self._dx_filter.filter(dx, a_d)

        cutoff = self.min_cutoff + self.beta * abs(edx)
        a_x = self._alpha(cutoff, dt)
        return self._x_filter.filter(value, a_x)


class GazeSmoother:
    """2D gaze smoother combining One-Euro filtering and blink-hold gating."""

    def __init__(self, smoothing: float = 0.65) -> None:
        self._x_filter = OneEuroFilter1D()
        self._y_filter = OneEuroFilter1D()
        self._last_point: Optional[tuple[float, float]] = None
        self._blink_hold_until: float = 0.0
        self.set_smoothing(smoothing)

    def set_smoothing(self, smoothing: float) -> None:
        """Map user smoothing knob [0.0..1.0] to One-Euro parameters.

        Higher smoothing lowers min_cutoff (steadier fixation) and moderates beta.
        """
        s = max(0.0, min(1.0, float(smoothing)))
        # At s=0.0: min_cutoff=3.5, beta=6.0 (fast, minimal lag)
        # At s=0.65: min_cutoff=0.85, beta=2.2 (balanced streamer feel)
        # At s=1.0: min_cutoff=0.28, beta=0.7 (ultra-smooth cinematic bubble)
        min_cutoff = 3.5 * ((0.08) ** s)
        beta = 6.0 * ((0.12) ** s)
        self._x_filter.update_params(min_cutoff, beta)
        self._y_filter.update_params(min_cutoff, beta)

    def reset(self) -> None:
        self._x_filter.reset()
        self._y_filter.reset()
        self._last_point = None
        self._blink_hold_until = 0.0

    def update(
        self,
        x: float,
        y: float,
        timestamp: float,
        is_blinking: bool = False,
    ) -> tuple[float, float]:
        """Filter raw normalized gaze (x, y) in [0..1] with blink stabilization."""
        if is_blinking:
            # Hold the last stable gaze for a brief grace window after blinking
            # so eyelid closure never yanks the cursor downward.
            self._blink_hold_until = timestamp + 0.14
            if self._last_point is not None:
                return self._last_point

        if timestamp < self._blink_hold_until and self._last_point is not None:
            return self._last_point

        sx = self._x_filter.filter(x, timestamp)
        sy = self._y_filter.filter(y, timestamp)
        sx = max(0.0, min(1.0, sx))
        sy = max(0.0, min(1.0, sy))
        self._last_point = (sx, sy)
        return sx, sy
