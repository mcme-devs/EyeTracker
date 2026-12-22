"""Transparent, click-through, always-on-top gaze overlay window."""

from __future__ import annotations

from collections import deque
import math
import sys
import time
from typing import Any, Iterable

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QRadialGradient, QRegion, QScreen
from PyQt6.QtWidgets import QWidget

from ..config import OverlayStyle
from .win32_overlay import apply_click_through_topmost, reinforce_topmost


def overlay_window_flags(platform: str = sys.platform) -> Qt.WindowType:
    """Frameless, always-on-top, click-through window flags for this platform."""
    flags = (
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowStaysOnTopHint
        | Qt.WindowType.Tool
        | Qt.WindowType.WindowTransparentForInput
        | Qt.WindowType.WindowDoesNotAcceptFocus
    )
    if platform.startswith("linux"):
        # A managed screen-sized window gets maximized into the area beside the panels,
        # which shifts the gaze point, and it can end up below fullscreen apps.
        flags |= Qt.WindowType.X11BypassWindowManagerHint
    return flags


class MarkerPainting:
    """Draws the gaze marker in the configured style; shared by the overlay and the style tiles."""

    _style: OverlayStyle
    _color: QColor
    _size: int
    _show_trail: bool
    _fixation_energy: float
    _trail: Iterable[tuple[float, float]]  # normalized positions, oldest first

    def _paint_marker(
        self,
        painter: QPainter,
        w: float,
        h: float,
        cx: float,
        cy: float,
        master_alpha: float,
    ) -> None:
        base_r = self._size * 0.5
        if self._style == "trail":
            self._paint_comet_trail(painter, w, h, base_r, master_alpha)
            self._paint_soft_head(painter, cx, cy, base_r * 0.58, master_alpha)
        elif self._style == "ghost":
            if self._show_trail:
                self._paint_subtle_trail(painter, w, h, base_r, master_alpha * 0.55)
            self._paint_ghost_bubble(painter, cx, cy, base_r, master_alpha)
        elif self._style == "ring":
            if self._show_trail:
                self._paint_subtle_trail(painter, w, h, base_r * 0.7, master_alpha * 0.35)
            self._paint_ring(painter, cx, cy, base_r, master_alpha)
        elif self._style == "dot":
            if self._show_trail:
                self._paint_subtle_trail(painter, w, h, base_r * 0.55, master_alpha * 0.35)
            self._paint_target_dot(painter, cx, cy, base_r, master_alpha)

    def _paint_subtle_trail(
        self,
        painter: QPainter,
        w: float,
        h: float,
        base_r: float,
        alpha: float,
    ) -> None:
        pts = list(self._trail)
        n = len(pts)
        if n < 3:
            return
        painter.setPen(Qt.PenStyle.NoPen)
        for i, (tx, ty) in enumerate(pts[:-1]):
            t = (i + 1) / n
            c = QColor(self._color)
            c.setAlphaF(max(0.0, min(1.0, alpha * (t ** 2.2) * 0.42)))
            painter.setBrush(c)
            r = base_r * (0.20 + 0.42 * t)
            painter.drawEllipse(QPointF(tx * w, ty * h), r, r)

    def _paint_comet_trail(
        self,
        painter: QPainter,
        w: float,
        h: float,
        base_r: float,
        alpha: float,
    ) -> None:
        pts = list(self._trail)
        n = len(pts)
        if n < 2:
            return
        for i in range(1, n):
            t = i / (n - 1)
            p0 = QPointF(pts[i - 1][0] * w, pts[i - 1][1] * h)
            p1 = QPointF(pts[i][0] * w, pts[i][1] * h)
            c = QColor(self._color)
            c.setAlphaF(max(0.0, min(1.0, alpha * (t ** 1.6) * 0.78)))
            pen = QPen(c, max(2.0, base_r * 0.62 * t), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawLine(p0, p1)

    def _paint_soft_head(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        radius: float,
        alpha: float,
    ) -> None:
        grad = QRadialGradient(QPointF(cx, cy), radius * 1.4)
        c_core = QColor(self._color)
        c_core.setAlphaF(max(0.0, min(1.0, alpha * 0.85)))
        c_edge = QColor(self._color)
        c_edge.setAlphaF(0.0)
        grad.setColorAt(0.0, c_core)
        grad.setColorAt(0.55, c_core)
        grad.setColorAt(1.0, c_edge)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawEllipse(QPointF(cx, cy), radius * 1.4, radius * 1.4)

    def _paint_ghost_bubble(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        base_r: float,
        alpha: float,
    ) -> None:
        # Gentle expansion during sustained fixation (Tobii Ghost signature feel).
        r = base_r * (1.0 + 0.14 * self._fixation_energy)

        # Soft outer radial glow so it stands out without obscuring video content.
        grad = QRadialGradient(QPointF(cx, cy), r * 1.35)
        c_inner = QColor(self._color)
        c_inner.setAlphaF(max(0.0, min(1.0, alpha * 0.14)))
        c_mid = QColor(self._color)
        c_mid.setAlphaF(max(0.0, min(1.0, alpha * 0.34)))
        c_out = QColor(self._color)
        c_out.setAlphaF(0.0)
        grad.setColorAt(0.0, c_inner)
        grad.setColorAt(0.68, c_mid)
        grad.setColorAt(1.0, c_out)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawEllipse(QPointF(cx, cy), r * 1.35, r * 1.35)

        # Dark contrast backing ring (visible on white pages).
        shadow = QColor(0, 0, 0)
        shadow.setAlphaF(max(0.0, min(1.0, alpha * 0.45)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(shadow, 5.0))
        painter.drawEllipse(QPointF(cx, cy), r, r)

        # Crisp luminous main ring.
        ring = QColor(self._color)
        ring.setAlphaF(max(0.0, min(1.0, alpha * 0.96)))
        painter.setPen(QPen(ring, 2.8))
        painter.drawEllipse(QPointF(cx, cy), r, r)

        # Subtle center pinpoint for clarity when watching dense scenes.
        dot_c = QColor(255, 255, 255)
        dot_c.setAlphaF(max(0.0, min(1.0, alpha * 0.72)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_c)
        painter.drawEllipse(QPointF(cx, cy), 3.0, 3.0)

    def _paint_ring(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        base_r: float,
        alpha: float,
    ) -> None:
        r = base_r * 0.92
        shadow = QColor(0, 0, 0)
        shadow.setAlphaF(max(0.0, min(1.0, alpha * 0.55)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(shadow, 5.2))
        painter.drawEllipse(QPointF(cx, cy), r, r)

        ring = QColor(self._color)
        ring.setAlphaF(max(0.0, min(1.0, alpha)))
        painter.setPen(QPen(ring, 2.8))
        painter.drawEllipse(QPointF(cx, cy), r, r)

    def _paint_target_dot(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        base_r: float,
        alpha: float,
    ) -> None:
        outer_r = max(14.0, base_r * 0.65)
        inner_r = max(5.0, base_r * 0.18)

        shadow = QColor(0, 0, 0)
        shadow.setAlphaF(max(0.0, min(1.0, alpha * 0.50)))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(shadow, 3.8))
        painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        ring = QColor(self._color)
        ring.setAlphaF(max(0.0, min(1.0, alpha * 0.85)))
        painter.setPen(QPen(ring, 2.0))
        painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        core_shadow = QColor(0, 0, 0)
        core_shadow.setAlphaF(max(0.0, min(1.0, alpha * 0.55)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(core_shadow)
        painter.drawEllipse(QPointF(cx, cy), inner_r + 1.8, inner_r + 1.8)

        core = QColor(self._color)
        core.setAlphaF(max(0.0, min(1.0, alpha)))
        painter.setBrush(core)
        painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)


class GazePoint(MarkerPainting):
    """One person's marker: where it is, how visible it is, and an optional name below it."""

    _LABEL_HEIGHT = 22

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._style: OverlayStyle = "ghost"
        self._color = QColor("#22D3EE")
        self._size = 68
        self._opacity = 0.72
        self._show_trail = True

        self._target_x = 0.5
        self._target_y = 0.5
        self._render_x = 0.5
        self._render_y = 0.5
        self._face_detected = False
        self._visibility_alpha = 0.0
        self._last_gaze_time = 0.0
        self._fixation_energy = 0.0
        self._trail: deque[tuple[float, float]] = deque(maxlen=14)
        self._last_dirty_rect = QRect()

    def configure(self, *, style: OverlayStyle, color_hex: str, size: int, opacity: float, show_trail: bool) -> None:
        self._style = style
        self._color = QColor(color_hex)
        self._size = max(24, min(160, int(size)))
        self._opacity = max(0.15, min(1.0, float(opacity)))
        self._show_trail = bool(show_trail)
        if not self._show_trail and self._style != "trail":
            self._trail.clear()

    def update_gaze(self, x_norm: float, y_norm: float, face_detected: bool) -> None:
        self._face_detected = face_detected
        if face_detected:
            self._target_x = max(0.0, min(1.0, x_norm))
            self._target_y = max(0.0, min(1.0, y_norm))
            self._last_gaze_time = time.perf_counter()

    def advance(self, now: float) -> bool:
        """Move one animation step; False when there is nothing to repaint."""
        active = self._face_detected and (now - self._last_gaze_time) < 0.8

        # Smooth fade-in / fade-out when user enters or leaves camera frame.
        fade_target = 1.0 if active else 0.0
        fade_step = 0.20 if active else 0.12
        self._visibility_alpha += (fade_target - self._visibility_alpha) * fade_step
        if self._visibility_alpha < 0.01 and not active:
            if self._visibility_alpha > 0.0 or self._trail:
                self._visibility_alpha = 0.0
                self._trail.clear()
                return True
            return False

        # Smooth sub-frame interpolation over camera updates.
        dx = self._target_x - self._render_x
        dy = self._target_y - self._render_y
        dist = math.hypot(dx, dy)
        lerp = 0.56 if dist > 0.08 else 0.36
        self._render_x += dx * lerp
        self._render_y += dy * lerp

        # Fixation energy gently pulses radius when staring steadily at one spot.
        if dist < 0.015:
            self._fixation_energy = min(1.0, self._fixation_energy + 0.04)
        else:
            self._fixation_energy = max(0.0, self._fixation_energy - 0.10)

        if self._show_trail or self._style == "trail":
            self._trail.append((self._render_x, self._render_y))
        return True

    def dirty_rect(self, w: int, h: int, metrics: QFontMetrics) -> QRect:
        """Area covered by the marker now and at the previous step."""
        pad = int(self._size * 0.95) + 18
        points = [*self._trail, (self._render_x, self._render_y)]
        xs = [int(p[0] * w) for p in points]
        ys = [int(p[1] * h) for p in points]
        current = QRect(min(xs) - pad, min(ys) - pad, max(xs) - min(xs) + 2 * pad, max(ys) - min(ys) + 2 * pad)
        if self.name:
            current = current.united(self._label_rect(w, h, metrics).toAlignedRect().adjusted(-2, -2, 2, 2))
        dirty = current.united(self._last_dirty_rect)
        self._last_dirty_rect = current
        return dirty

    def _label_rect(self, w: float, h: float, metrics: QFontMetrics) -> QRectF:
        """Below the marker, or above it at the bottom edge; always inside the screen."""
        width = metrics.horizontalAdvance(self.name) + 16
        cx, cy = self._render_x * w, self._render_y * h
        gap = self._size * 0.68 + 4
        x = max(4.0, min(w - width - 4, cx - width / 2))
        y = cy + gap if cy + gap + self._LABEL_HEIGHT + 4 <= h else cy - gap - self._LABEL_HEIGHT
        return QRectF(x, y, width, self._LABEL_HEIGHT)

    def paint(self, painter: QPainter, w: float, h: float) -> None:
        if self._visibility_alpha <= 0.01:
            return
        self._paint_marker(
            painter, w, h, self._render_x * w, self._render_y * h, self._opacity * self._visibility_alpha
        )
        if self.name:
            rect = self._label_rect(w, h, painter.fontMetrics())
            back = QColor(17, 17, 16)
            back.setAlphaF(0.82 * self._visibility_alpha)
            text = QColor(self._color)
            text.setAlphaF(self._visibility_alpha)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(back)
            painter.drawRoundedRect(rect, 4, 4)
            painter.setPen(text)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.name)


class GazeOverlayWindow(QWidget):
    """Gaze markers floating transparently over all applications: the user's own and, while
    hosting a room, one for each guest."""

    def __init__(self, screen: QScreen) -> None:
        super().__init__(None)
        self.setWindowTitle("EyeTracker Overlay")
        self.setWindowFlags(overlay_window_flags())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        font = self.font()
        font.setPixelSize(14)
        font.setWeight(QFont.Weight.DemiBold)
        self.setFont(font)

        self.own = GazePoint()
        self._own_visible = True
        self._look: dict[str, Any] = {"style": "ghost", "size": 68, "opacity": 0.72, "show_trail": True}
        self._guests: dict[str, GazePoint] = {}

        self.set_screen(screen)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(25)  # 40 Hz smooth motion with low DWM overhead
        self._anim_timer.timeout.connect(self._on_tick)
        self._anim_timer.start()

        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(1200)
        self._topmost_timer.timeout.connect(self._reinforce_topmost)
        self._topmost_timer.start()

    def set_screen(self, screen: QScreen) -> None:
        geo: QRect = screen.geometry()
        self.setGeometry(geo)
        if self.isVisible():
            self._apply_native_flags()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._apply_native_flags()

    def _apply_native_flags(self) -> None:
        hwnd = int(self.winId())
        apply_click_through_topmost(hwnd)

    def _reinforce_topmost(self) -> None:
        if self.isVisible():
            reinforce_topmost(int(self.winId()))

    def configure(self, *, style: OverlayStyle, color_hex: str, size: int, opacity: float, show_trail: bool) -> None:
        """Set the look of all markers; guests keep their own color."""
        look = {"style": style, "size": size, "opacity": opacity, "show_trail": show_trail}
        self.own.configure(color_hex=color_hex, **look)
        for guest in self._guests.values():
            guest.configure(color_hex=guest._color.name(), **look)
        self._look = look
        self.update()

    def set_own_visible(self, visible: bool) -> None:
        self._own_visible = visible
        self.update()

    def set_own_name(self, name: str) -> None:
        if name != self.own.name:
            self.own.name = name
            self.update()

    def set_guests(self, guests: Iterable[tuple[str, str, str]]) -> None:
        """Replace the list of (id, name, color); markers of people who stay keep moving."""
        previous, self._guests = self._guests, {}
        for guest_id, name, color in guests:
            point = previous.get(guest_id) or GazePoint()
            point.name = name
            point.configure(color_hex=color, **self._look)
            self._guests[guest_id] = point
        self.update()

    def update_gaze(self, x_norm: float, y_norm: float, face_detected: bool, is_blinking: bool) -> None:
        self.own.update_gaze(x_norm, y_norm, face_detected)

    def update_guest_gaze(self, guest_id: str, x_norm: float, y_norm: float, visible: bool) -> None:
        guest = self._guests.get(guest_id)
        if guest is not None:
            guest.update_gaze(x_norm, y_norm, visible)

    def _points(self) -> list[GazePoint]:
        """Back to front; the user's own marker stays on top."""
        return [*self._guests.values(), *([self.own] if self._own_visible else [])]

    def _on_tick(self) -> None:
        if not self.isVisible():
            return
        # Repaint only around the markers to cut compositor load.
        now = time.perf_counter()
        region = QRegion()
        for point in self._points():
            if point.advance(now):
                region += point.dirty_rect(self.width(), self.height(), self.fontMetrics())
        if not region.isEmpty():
            self.update(region)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for point in self._points():
            point.paint(painter, float(self.width()), float(self.height()))
        painter.end()
