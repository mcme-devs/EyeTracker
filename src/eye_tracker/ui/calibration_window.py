"""Fullscreen calibration: camera and light check, a grid of targets, then a measured check.

If the head always turns by the same share of the way to a target, head angle and gaze angle
rise together and the fit cannot tell them apart. So on each target the head follows slowly
while the eyes already rest on it.
"""

from __future__ import annotations

from dataclasses import replace
import time
from typing import Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QImage, QKeyEvent, QPainter, QPen, QScreen
from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ..gaze_model import (
    CalibrationStep,
    CalibrationSummary,
    CheckPoint,
    GazeCalibrator,
    GazeObservation,
    build_calibration_steps,
    check_errors,
)
from ..image_quality import CameraReading, ReadinessMonitor
from . import theme
from .widgets import CameraView, ReadinessRow, button, format_distance, label, pixels_per_cm, set_button_icon

# Heading and explanation shown before the first step of each kind.
_INTRO = {
    "look": ("Noktayı izle", "Önce gözünle bak, sonra başını da yavaşça noktaya doğru çevir."),
    "check": ("Son kontrol", "Noktalara her zamanki gibi bak, sapmayı ölçüyoruz."),
}
_STAGE_NAME = {"look": "Nokta", "check": "Kontrol"}
# The previous calibration is recommended when the new one is worse by more than this; five
# check points cannot tell smaller differences from chance.
_WORSE_RATIO = 1.2


class CalibrationWindow(QWidget):
    """Runs the calibration steps and shows the measured error.

    The calibrator passed in keeps its current models until the user saves the result.
    """

    calibration_completed = pyqtSignal(object)  # CalibrationSummary
    calibration_cancelled = pyqtSignal(str)
    preparing_changed = pyqtSignal(bool)  # needs camera images and readings while True

    TRAVEL_SECONDS = 0.32
    INTRO_SECONDS = 3.5
    # X11 placement: how often to check the window's position, and when to give up.
    PLACEMENT_INTERVAL_MS = 100
    PLACEMENT_MAX_CHECKS = 40

    def __init__(
        self,
        screen: QScreen,
        calibrator: GazeCalibrator,
        mode: str = "13-point",
        accent_color: str = "#22D3EE",
        head_gain: float = 1.0,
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
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._calibrator = calibrator
        self._mode = mode
        self._accent = QColor(accent_color)
        self._head_gain = head_gain  # the check measures with the user's own setting
        self._px_per_cm = pixels_per_cm(screen)
        self._preparation: Optional[QWidget] = None
        self._result: Optional[QWidget] = None
        self._result_primary: Optional[QWidget] = None
        self.setStyleSheet(theme.stylesheet(accent_color))
        self._reset_run()

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)

        self._placed = False
        self._placement_checks = 0
        self._stable_checks = 0
        self._placement_timer = QTimer(self)
        self._placement_timer.setInterval(self.PLACEMENT_INTERVAL_MS)
        self._placement_timer.timeout.connect(self._check_placement)

    def _reset_run(self) -> None:
        self._draft = GazeCalibrator()
        self._steps: list[CalibrationStep] = build_calibration_steps(self._mode)
        self._look_count = sum(step.kind == "look" for step in self._steps)
        self._repeat_of: dict[int, int] = {}  # step index -> target measured again there
        self._repeats_planned = False

        self._idx = 0
        self._prev_pos = (0.5, 0.5)
        self._curr_pos = self._steps[0].target_xy
        self._display_pos = self._steps[0].target_xy
        self._stage_start = time.perf_counter()
        # "prepare" -> "intro" -> "settle" -> "collect" -> "travel" -> ... -> "result"
        self._phase = "intro"
        self._samples: list[np.ndarray] = []
        self._previous_checks: list[CheckPoint] = []  # the calibration in use, same check points

        self._face_seen_at = time.perf_counter()
        self._last_blinking = False
        self._finished = False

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
        self._prepare()
        self._timer.start()

    # --- Preparation ---

    def _prepare(self) -> None:
        """Show the camera image and what to improve; the user decides when to start."""
        self._phase = "prepare"
        self._monitor = ReadinessMonitor()
        panel = QWidget(self)
        panel.setObjectName("Settings")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        panel.setFixedWidth(600)
        column = QVBoxLayout(panel)
        column.setContentsMargins(theme.SPACE_6, theme.SPACE_6, theme.SPACE_6, theme.SPACE_6)
        column.setSpacing(theme.SPACE_3)
        column.addWidget(label("Başlamadan önce", "Title"))
        self._camera_view = CameraView()
        self._camera_view.setFixedHeight(288)
        self._camera_view.show_message("loader", "Görüntü bekleniyor")
        column.addWidget(self._camera_view)
        self._rows = [ReadinessRow() for _ in range(ReadinessMonitor.ROW_COUNT)]
        for row in self._rows:
            column.addWidget(row)
        self._start_btn = button("Yine de başla", "target", "Primary", self._end_preparation)
        self._start_btn.setMinimumWidth(self._start_btn.sizeHint().width() + theme.SPACE_6)
        set_button_icon(self._start_btn, "target", theme.text_on(self._accent.name()))
        buttons = QHBoxLayout()
        buttons.addWidget(self._start_btn)
        buttons.addStretch(1)
        buttons.addWidget(button("Vazgeç", "", "", lambda: self._stop("Kalibrasyon iptal edildi")))
        column.addSpacing(theme.SPACE_1)
        column.addLayout(buttons)
        self._preparation = panel
        self._refresh_preparation()
        self._show_panel(panel)
        self.setFocus()  # not on a button: Space and Enter mean start
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.preparing_changed.emit(True)

    def _show_panel(self, panel: QWidget) -> None:
        panel.adjustSize()
        self._center(panel)
        panel.show()

    def _center(self, panel: QWidget) -> None:
        panel.move((self.width() - panel.width()) // 2, (self.height() - panel.height()) // 2)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)  # going fullscreen can finish after a panel is shown
        for panel in (self._preparation, self._result):
            if panel is not None:
                self._center(panel)

    def on_frame(self, image: QImage) -> None:
        if self._phase == "prepare":
            self._camera_view.show_image(image)

    def on_reading(self, reading: CameraReading) -> None:
        if self._phase == "prepare":
            self._monitor.add(reading)
            self._refresh_preparation()

    def _refresh_preparation(self) -> None:
        states = self._monitor.states()
        for row, state in zip(self._rows, states):
            row.show_state(state)
        self._start_btn.setEnabled(self._monitor.face_visible)
        self._start_btn.setText("Başla" if all(state.ok for state in states) else "Yine de başla")

    def _end_preparation(self) -> None:
        if self._preparation is not None:
            self._preparation.hide()
            self._preparation.deleteLater()
            self._preparation = None
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.setFocus()
        self._phase = "intro"
        self._stage_start = time.perf_counter()
        self.preparing_changed.emit(False)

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
        now = time.perf_counter()
        self._face_seen_at = now
        self._last_blinking = obs.is_blinking

        if self._phase != "collect" or obs.is_blinking:
            return
        step = self._current_step
        self._samples.append(obs.model_features().copy())
        if len(self._samples) >= step.samples_needed:
            self._commit_current_target()

    def _commit_current_target(self) -> None:
        step = self._current_step
        if step.kind == "check":
            self._draft.add_check(step.target_xy, self._samples, self._head_gain)
            if self._calibrator.is_calibrated:
                self._previous_checks.append(self._calibrator.measure(step.target_xy, self._samples, self._head_gain))
        elif self._idx in self._repeat_of:
            self._draft.replace_target_samples(self._repeat_of[self._idx], self._samples)
        else:
            self._draft.add_target_samples(step.target_xy, self._samples)
        self._samples = []
        self._idx += 1

        if self._idx >= len(self._steps):
            self._show_result()
            return
        if self._steps[self._idx].kind == "check" and step.kind != "check" and not self._fit_draft():
            return

        self._prev_pos = self._curr_pos
        self._curr_pos = self._steps[self._idx].target_xy
        if self._steps[self._idx].kind != step.kind and self._idx not in self._repeat_of:
            self._display_pos = self._curr_pos
            self._phase = "intro"
        elif self._prev_pos == self._curr_pos:
            self._display_pos = self._curr_pos
            self._phase = "settle"
        else:
            self._phase = "travel"
        self._stage_start = time.perf_counter()

    def _fit_draft(self) -> bool:
        """Fit before the check points; the first time, put targets that do not fit in again."""
        try:
            self._draft.fit()
        except Exception as exc:
            self._stop(f"Kalibrasyon hesaplanamadı: {exc}")
            return False
        if not self._repeats_planned:
            self._repeats_planned = True
            for offset, target in enumerate(self._draft.targets_to_repeat(self._look_count)):
                again = replace(self._steps[target], instruction="Bu noktayı bir kez daha ölçüyoruz.")
                self._steps.insert(self._idx + offset, again)
                self._repeat_of[self._idx + offset] = target
        return True

    # --- Result ---

    def _show_result(self) -> None:
        self._phase = "result"
        self._timer.stop()
        summary = self._draft.summary
        assert summary is not None
        try:
            self._draft.save_samples()
        except OSError:
            pass  # only used to compare models later; the calibration itself is unaffected
        size = (self.width(), self.height())
        errors = summary.check_errors(*size, fused=True)
        average = float(np.mean(errors))
        previous = check_errors(self._previous_checks, *size, fused=True)
        previous_average = float(np.mean(previous)) if previous else None
        worse = previous_average is not None and average > _WORSE_RATIO * previous_average
        poor = summary.quality_label.startswith("Orta")

        panel = QWidget(self)
        panel.setObjectName("Settings")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        panel.setFixedWidth(496)
        column = QVBoxLayout(panel)
        column.setContentsMargins(theme.SPACE_6, theme.SPACE_6, theme.SPACE_6, theme.SPACE_6)
        column.setSpacing(theme.SPACE_3)
        column.addWidget(label(f"Ortalama sapma {format_distance(average, self._px_per_cm)}", "Title"))
        largest = format_distance(max(errors), self._px_per_cm)
        column.addWidget(
            label(f"En büyük sapma {largest}. Çizgiler, baktığın noktadan işaretçinin gösterdiği yere gider.", "Muted", True)
        )
        if previous_average is not None:
            before = format_distance(previous_average, self._px_per_cm)
            text = f"Şu anki kalibrasyonun aynı noktalarda {before} sapıyor."
            column.addWidget(label(f"{text} Eskisi daha iyi." if worse else text, wrap=True))
        if poor and not worse:
            column.addWidget(label("Sapma yüksek. Işığını ve oturuşunu düzeltip bir kez daha dene.", wrap=True))
        choices = {
            "save": ("Kaydet", "check", self._save_result),
            "retry": ("Tekrar kalibre et", "refresh", self._restart),
            "keep": ("Eskisini koru", "x", self._discard),
        }
        order = ("keep", "retry", "save") if worse else ("retry", "save") if poor else ("save", "retry")
        row = QHBoxLayout()
        row.setSpacing(theme.SPACE_2)
        for name in order:
            text, icon, action = choices[name]
            choice = button(text, icon, "Primary" if name == order[0] else "", action)
            row.addWidget(choice)
            if name == order[0]:
                primary = choice
                set_button_icon(primary, icon, theme.text_on(self._accent.name()))
        row.addStretch(1)
        if not worse:
            row.addWidget(button("Vazgeç", "", "", self._discard))
        column.addSpacing(theme.SPACE_1)
        column.addLayout(row)

        self._show_panel(panel)
        primary.setFocus(Qt.FocusReason.OtherFocusReason)
        self._result, self._result_primary = panel, primary
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _close_result(self) -> None:
        if self._result is not None:
            self._result.hide()
            self._result.deleteLater()
        self._result = self._result_primary = None

    def _restart(self) -> None:
        self._close_result()
        self._reset_run()
        self._prepare()
        self._timer.start()

    def _save_result(self) -> None:
        summary: Optional[CalibrationSummary] = self._draft.summary
        self._calibrator.adopt(self._draft)
        try:
            self._calibrator.save()
        except OSError as exc:
            self._stop(f"Kalibrasyon kullanılıyor ama dosyaya yazılamadı: {exc}")
            return
        self._finished = True
        self.close()
        self.calibration_completed.emit(summary)

    def _discard(self) -> None:
        kept = self._calibrator.is_calibrated
        self._stop("Önceki kalibrasyon korundu" if kept else "Kalibrasyon kaydedilmedi")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        super().closeEvent(event)
        if not self._finished:  # closed by the window manager
            self._stop("Kalibrasyon iptal edildi")

    def _stop(self, reason: str) -> None:
        self._finished = True
        self._timer.stop()
        self._placement_timer.stop()
        self.close()
        self.calibration_cancelled.emit(reason)

    def _on_tick(self) -> None:
        if self._finished:
            return
        now = time.perf_counter()
        elapsed = now - self._stage_start
        step = self._current_step

        if self._phase == "intro":
            if elapsed >= self.INTRO_SECONDS:
                self._end_intro()
        elif self._phase == "travel":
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
                self._samples = []
                self._stage_start = now
        else:
            self._display_pos = self._curr_pos

        self.update()

    def _end_intro(self) -> None:
        self._phase = "settle"
        self._stage_start = time.perf_counter()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        key = event.key()
        if self._phase == "prepare":
            if key == Qt.Key.Key_Escape:
                self._stop("Kalibrasyon iptal edildi")
            elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and self._start_btn.isEnabled():
                self._start_btn.click()
            return
        if self._phase == "result":
            if key == Qt.Key.Key_Escape:
                self._discard()
            elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._result_primary is not None:
                focused = self.focusWidget()
                in_panel = self._result is not None and self._result.isAncestorOf(focused) if focused else False
                (focused if in_panel else self._result_primary).click()
            return
        if key == Qt.Key.Key_Escape:
            self._stop("Kalibrasyon iptal edildi")
            return
        if key == Qt.Key.Key_Space:
            if self._phase == "intro":
                self._end_intro()
            elif self._phase == "collect":
                self._samples = []
            return
        super().keyPressEvent(event)

    def _guidance(self, step: CalibrationStep) -> tuple[str, str]:
        """Color and text of the line under the step counter."""
        if time.perf_counter() - self._face_seen_at >= 0.7:
            return theme.ERROR, "Yüzün görünmüyor. Kameraya dön ve ışığını kontrol et."
        if self._last_blinking:
            return theme.WARN, "Göz kırptın, noktaya bakmayı sürdür."
        return theme.TEXT_MUTED, step.instruction

    def _progress_text(self) -> str:
        """Position inside the current stage; repeated targets have a stage of their own."""
        if self._idx in self._repeat_of:
            done = sorted(self._repeat_of).index(self._idx) + 1
            return f"Tekrar {done} / {len(self._repeat_of)}"
        kind = self._current_step.kind
        same = [i for i, step in enumerate(self._steps) if step.kind == kind and i not in self._repeat_of]
        return f"{_STAGE_NAME[kind]} {same.index(self._idx) + 1} / {len(same)}"

    def _paint_intro(self, painter: QPainter, w: float, h: float) -> None:
        title, text = _INTRO[self._current_step.kind]
        center = Qt.AlignmentFlag.AlignCenter
        font = QFont(self.font())
        font.setPixelSize(32)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(QRectF(24, h * 0.5 - 64, w - 48, 44), center, title)
        font.setPixelSize(20)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.drawText(QRectF(24, h * 0.5 - 8, w - 48, 32), center, text)

        # Time left before the first target appears.
        left = 1.0 - min(1.0, (time.perf_counter() - self._stage_start) / self.INTRO_SECONDS)
        bar = QRectF(w * 0.5 - 80, h * 0.5 + 48, 160, 4)
        painter.fillRect(bar, QColor(theme.FIELD))
        painter.fillRect(QRectF(bar.x(), bar.y(), bar.width() * left, bar.height()), self._accent)
        font.setPixelSize(14)
        painter.setFont(font)
        painter.setPen(QColor(theme.TEXT_MUTED))
        painter.drawText(QRectF(24, h * 0.5 + 68, w - 48, 24), center, "Boşluk: hemen başla    Esc: iptal et")

    def _paint_checks(self, painter: QPainter, w: float, h: float) -> None:
        """Every check target, joined to where the marker would have been."""
        summary = self._draft.summary
        for point in summary.checks if summary is not None else ():
            got = point.fused if point.fused is not None else point.iris
            target = QPointF(point.target[0] * w, point.target[1] * h)
            shown = QPointF(got[0] * w, got[1] * h)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(self._accent, 2.0))
            painter.drawLine(target, shown)
            painter.setBrush(QColor(theme.BASE))
            painter.drawEllipse(shown, 12.0, 12.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.TEXT))
            painter.drawEllipse(target, 6.0, 6.0)

    def _paint_guidance(self, painter: QPainter, w: float, h: float, step: CalibrationStep) -> None:
        """Text sits in the half of the screen away from the target, so it never covers it."""
        top = h * (0.22 if self._curr_pos[1] >= 0.45 else 0.62)
        color, text = self._guidance(step)
        center = Qt.AlignmentFlag.AlignCenter

        font = QFont(self.font())
        font.setPixelSize(24)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(theme.TEXT))
        painter.drawText(QRectF(0, top, w, 36), center, self._progress_text())

        font.setPixelSize(16)
        font.setWeight(QFont.Weight.Normal)
        painter.setFont(font)
        painter.setPen(QColor(color))
        painter.drawText(QRectF(24, top + 40, w - 48, 28), center, text)

        font.setPixelSize(14)
        painter.setFont(font)
        painter.setPen(QColor(theme.TEXT_MUTED))
        painter.drawText(QRectF(24, top + 76, w - 48, 24), center, "Boşluk: noktayı baştan al    Esc: iptal et")

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        step = self._current_step
        active_color = self._accent

        backdrop = QColor(theme.BASE)
        backdrop.setAlpha(240)
        painter.fillRect(self.rect(), backdrop)
        if self._phase == "prepare":
            painter.end()
            return
        if self._phase == "result":
            self._paint_checks(painter, w, h)
            painter.end()
            return
        if self._phase == "intro":
            self._paint_intro(painter, w, h)
            painter.end()
            return
        self._paint_guidance(painter, w, h, step)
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
