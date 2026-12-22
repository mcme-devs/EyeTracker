"""Fullscreen 2-phase dwell calibration window (spatial grid + 4 head-tilt VOR anchors)."""

from __future__ import annotations

import time

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QKeyEvent, QPainter, QPen, QScreen
from PyQt6.QtWidgets import QWidget

from ..gaze_model import (
    CalibrationStep,
    CalibrationSummary,
    GazeCalibrator,
    GazeObservation,
    build_calibration_steps,
)


class CalibrationWindow(QWidget):
    """Guides the user through spatial gaze points + 4 center head-movement calibration steps."""

    calibration_completed = pyqtSignal(object)  # CalibrationSummary
    calibration_cancelled = pyqtSignal(str)

    TRAVEL_SECONDS = 0.32
    # X11 placement: how often to check the window's position, and when to give up.
    PLACEMENT_INTERVAL_MS = 100
    PLACEMENT_MAX_CHECKS = 40

    def __init__(
        self,
        screen: QScreen,
        calibrator: GazeCalibrator,
        mode: str = "13-point",
        accent_color: str = "#22D3EE",
    ) -> None:
        super().__init__(None)
        self.setWindowTitle("EyeTracker Kalibrasyon")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Window
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._target_geometry = screen.geometry()
        self.setGeometry(self._target_geometry)
        self.setCursor(Qt.CursorShape.BlankCursor)

        self._calibrator = calibrator
        self._steps: list[CalibrationStep] = build_calibration_steps(mode)
        self._accent = QColor(accent_color)
        self._head_accent = QColor("#F59E0B")

        self._idx = 0
        self._prev_pos = (0.5, 0.5)
        self._curr_pos = self._steps[0].target_xy
        self._display_pos = self._steps[0].target_xy
        self._stage_start = time.perf_counter()
        self._phase = "settle"  # "travel" -> "settle" -> "collect"
        self._samples: list[np.ndarray] = []

        self._face_seen_at = 0.0
        self._last_blinking = False
        self._finished = False

        self._calibrator.clear_samples()

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)

        self._placed = False
        self._placement_checks = 0
        self._stable_checks = 0
        self._placement_timer = QTimer(self)
        self._placement_timer.setInterval(self.PLACEMENT_INTERVAL_MS)
        self._placement_timer.timeout.connect(self._check_placement)

    @property
    def _current_step(self) -> CalibrationStep:
        return self._steps[min(self._idx, len(self._steps) - 1)]

    def start(self) -> None:
        if QGuiApplication.platformName() != "xcb":
            self.showFullScreen()
            self._begin()
            return
        # X11 window managers may open a new window on the active monitor and make it
        # fullscreen there. Open it small, move it to the target, then go fullscreen.
        self._move_onto_target()
        self.show()
        self._placement_timer.start()

    def _begin(self) -> None:
        self._placement_timer.stop()
        self._placed = True
        self.raise_()
        self.activateWindow()
        self._stage_start = time.perf_counter()
        self._timer.start()

    def _move_onto_target(self) -> None:
        geo = self._target_geometry
        dx, dy = geo.width() // 8, geo.height() // 8
        self.setGeometry(geo.adjusted(dx, dy, -dx, -dy))
        self._stable_checks = 0

    def _check_placement(self) -> None:
        """Repeat until the window has settled fullscreen on the target monitor."""
        if not self.isVisible():
            self._placement_timer.stop()
            return
        self._placement_checks += 1
        if self._placement_checks >= self.PLACEMENT_MAX_CHECKS:
            self.showFullScreen()
            self._begin()
            return
        if self.isFullScreen():
            if self.geometry() != self._target_geometry:
                self.showNormal()
                self._move_onto_target()
                return
            self._stable_checks += 1
            if self._stable_checks >= 2:
                self._begin()
            return
        if not self._target_geometry.contains(self.geometry()) or self._placement_checks == 2:
            # The first move can be lost while the window manager is still mapping the window.
            self._move_onto_target()
            return
        self._stable_checks += 1
        if self._stable_checks >= 2:
            self._stable_checks = 0
            self.showFullScreen()

    def on_observation(self, obs: GazeObservation) -> None:
        """Receive live GazeObservation from tracker thread during calibration."""
        if self._finished:
            return
        self._face_seen_at = time.perf_counter()
        self._last_blinking = obs.is_blinking

        if self._phase != "collect" or obs.is_blinking:
            return

        self._samples.append(obs.model_features().copy())
        if len(self._samples) >= self._current_step.samples_needed:
            self._commit_current_target()

    def _commit_current_target(self) -> None:
        self._calibrator.add_target_samples(self._curr_pos, self._samples)
        self._samples = []
        self._idx += 1

        if self._idx >= len(self._steps):
            self._finish_calibration()
            return

        self._prev_pos = self._curr_pos
        self._curr_pos = self._steps[self._idx].target_xy
        if self._prev_pos == self._curr_pos:
            self._display_pos = self._curr_pos
            self._phase = "settle"
        else:
            self._phase = "travel"
        self._stage_start = time.perf_counter()

    def _finish_calibration(self) -> None:
        self._finished = True
        self._timer.stop()
        try:
            summary: CalibrationSummary = self._calibrator.fit()
            self._calibrator.save()
            self.close()
            self.calibration_completed.emit(summary)
        except Exception as exc:
            self.close()
            self.calibration_cancelled.emit(f"Kalibrasyon hesaplanamadi: {exc}")

    def _on_tick(self) -> None:
        if self._finished:
            return
        now = time.perf_counter()
        elapsed = now - self._stage_start
        step = self._current_step

        if self._phase == "travel":
            t = min(1.0, elapsed / self.TRAVEL_SECONDS)
            eased = 1.0 - (1.0 - t) ** 3
            self._display_pos = (
                self._prev_pos[0] + (self._curr_pos[0] - self._prev_pos[0]) * eased,
                self._prev_pos[1] + (self._curr_pos[1] - self._prev_pos[1]) * eased,
            )
            if t >= 1.0:
                self._display_pos = self._curr_pos
                self._phase = "settle"
                self._stage_start = now
        elif self._phase == "settle":
            self._display_pos = self._curr_pos
            if elapsed >= step.settle_seconds:
                self._phase = "collect"
                self._samples.clear()
                self._stage_start = now
        else:
            self._display_pos = self._curr_pos

        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:
            self._finished = True
            self._timer.stop()
            self._placement_timer.stop()
            self.close()
            self.calibration_cancelled.emit("Kalibrasyon iptal edildi.")
            return
        if event.key() == Qt.Key.Key_Space and self._phase == "collect":
            self._samples.clear()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        step = self._current_step
        active_color = self._head_accent if step.is_head_step else self._accent

        painter.fillRect(self.rect(), QColor(12, 14, 18, 234))

        # Subtle reference crosshair.
        painter.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
        painter.drawLine(int(w * 0.5), 0, int(w * 0.5), int(h))
        painter.drawLine(0, int(h * 0.5), int(w), int(h * 0.5))

        # Top guidance header.
        title_font = QFont("Segoe UI", 13, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(241, 245, 249))
        stage_label = "Kafa Ayari" if step.is_head_step else "Kalibrasyon"
        header = f"{stage_label}  —  Adim {min(self._idx + 1, len(self._steps))} / {len(self._steps)}"
        painter.drawText(
            QRectF(0, 32, w, 30),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            header,
        )

        sub_font = QFont("Segoe UI", 11 if step.is_head_step else 10, QFont.Weight.DemiBold if step.is_head_step else QFont.Weight.Normal)
        painter.setFont(sub_font)
        now = time.perf_counter()
        face_recent = (now - self._face_seen_at) < 0.7

        if not face_recent:
            painter.setPen(QColor(248, 113, 113))
            sub_text = "Yuz algilanamiyor. Kameraya dogru oturun ve isigin yeterli oldugundan emin olun."
        elif self._last_blinking:
            painter.setPen(QColor(251, 191, 36))
            sub_text = "Goz kirpma algilandi, noktaya bakmaya devam edin..."
        else:
            painter.setPen(QColor(253, 224, 71) if step.is_head_step else QColor(148, 163, 184))
            sub_text = step.instruction

        painter.drawText(
            QRectF(24, 68, w - 48, 30),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            sub_text,
        )

        # Target dot & progress ring.
        cx = self._display_pos[0] * w
        cy = self._display_pos[1] * h
        progress = len(self._samples) / float(max(step.samples_needed, 1))

        outer_r = 28.0 if self._phase != "collect" else 23.0 - 4.0 * progress
        halo = QColor(active_color)
        halo.setAlpha(44)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(halo)
        painter.drawEllipse(QPointF(cx, cy), outer_r + 10.0, outer_r + 10.0)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 58), 3.0))
        painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        if self._phase == "collect" and progress > 0.0:
            arc_rect = QRectF(cx - outer_r, cy - outer_r, outer_r * 2.0, outer_r * 2.0)
            painter.setPen(QPen(active_color, 4.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(arc_rect, 90 * 16, -int(360 * 16 * progress))

        # High-contrast center fixation dot.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(QPointF(cx, cy), 5.5, 5.5)
        painter.setBrush(active_color)
        painter.drawEllipse(QPointF(cx, cy), 2.5, 2.5)

        painter.end()
