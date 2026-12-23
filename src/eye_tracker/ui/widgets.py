"""Control panel building blocks: camera view, accuracy view, marker tiles, form controls."""

from __future__ import annotations

import math
from typing import Callable, Optional

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QScreen
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..image_quality import Readiness
from . import icons, theme
from .overlay_window import MarkerPainting


def label(text: str = "", role: str = "", wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(role)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(wrap)
    return widget


def button(text: str, icon: str = "", role: str = "", on_click: Optional[Callable[[], None]] = None) -> QPushButton:
    """Push button that shows its focus ring for keyboard focus only."""
    widget = QPushButton(text)
    widget.setObjectName(role)
    widget.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon:
        set_button_icon(widget, icon)
    if on_click is not None:
        widget.clicked.connect(lambda _checked=False: on_click())
    return widget


def set_button_icon(widget: QPushButton, name: str, color: str = theme.TEXT) -> None:
    gap = theme.SPACE_1 if widget.text() else 0
    widget.setIcon(icons.button_icon(name, color, 16, gap))
    widget.setIconSize(QSize(16 + gap, 16))


def field(text: str, control: QWidget, *extra: QWidget) -> QVBoxLayout:
    """A visible label above its control."""
    caption = label(text, "Caption")
    caption.setBuddy(control)
    control.setAccessibleName(text)
    row = QHBoxLayout()
    row.setSpacing(theme.SPACE_1)
    row.addWidget(control, 1)
    for widget in extra:
        row.addWidget(widget)
    box = QVBoxLayout()
    box.setSpacing(theme.SPACE_1)
    box.addWidget(caption)
    box.addLayout(row)
    return box


def pixels_per_cm(screen: QScreen) -> Optional[float]:
    """From the monitor's reported size; None when it reports none or an implausible one."""
    mm, px = screen.physicalSize(), screen.geometry()
    if not 150.0 <= mm.width() <= 3000.0 or mm.height() <= 0.0:
        return None
    across, down = px.width() / mm.width(), px.height() / mm.height()
    return 10.0 * across if abs(across / down - 1.0) <= 0.15 else None


def format_distance(px: float, px_per_cm: Optional[float]) -> str:
    """A length on screen in cm where the monitor's size is known, otherwise in pixels."""
    if px_per_cm is None:
        return f"{px:.0f} px"
    return f"{px / px_per_cm:.1f} cm".replace(".", ",")


class Select(QComboBox):
    """Combo box with a drawn chevron; ignores the wheel so scrolling never changes a setting."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumWidth(80)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        event.ignore()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        super().paintEvent(event)
        painter = QPainter(self)
        painter.drawPixmap(
            self.width() - 16 - theme.SPACE_2,
            (self.height() - 16) // 2,
            icons.pixmap("chevron-down", theme.TEXT_MUTED, 16, self.devicePixelRatioF()),
        )


class Switch(QCheckBox):
    """On/off control; the knob position carries the state, not only the color."""

    _TRACK = QSize(34, 20)

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._accent = theme.TEXT

    def set_accent(self, color: str) -> None:
        self._accent = color
        self.update()

    def sizeHint(self) -> QSize:
        width = self._TRACK.width() + theme.SPACE_2 + self.fontMetrics().horizontalAdvance(self.text()) + 4
        return QSize(width, 28)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def hitButton(self, pos) -> bool:  # type: ignore[override]
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        track = QRectF(1, (self.height() - self._TRACK.height()) / 2, self._TRACK.width(), self._TRACK.height())
        on = self.isChecked()
        hover = self.underMouse()
        painter.setPen(QPen(QColor(self._accent if on else theme.TEXT_MUTED if hover else theme.LINE), 1.5))
        painter.setBrush(QColor(self._accent) if on else QColor(theme.BASE))
        inner = track.adjusted(1, 1, -1, -1)
        painter.drawRoundedRect(inner, inner.height() / 2, inner.height() / 2)
        knob_x = inner.right() - inner.height() / 2 if on else inner.left() + inner.height() / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.text_on(self._accent) if on else theme.TEXT))
        painter.drawEllipse(QPointF(knob_x, inner.center().y()), 5.5, 5.5)
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(theme.TEXT), 2))
            painter.drawRoundedRect(track.adjusted(0, 0, 0, 0), 10, 10)
        painter.setPen(QColor(theme.TEXT))
        text_x = int(track.right()) + theme.SPACE_2
        painter.drawText(
            self.rect().adjusted(text_x, 0, 0, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )


class SliderRow(QWidget):
    """Label and value on one line, slider below, so long labels never squeeze the slider."""

    def __init__(
        self,
        text: str,
        bounds: tuple[int, int],
        value: int,
        fmt: Callable[[int], str],
        on_change: Callable[[int], None],
        hint: str = "",
    ) -> None:
        super().__init__()
        self._value = label(fmt(value), "Muted")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(*bounds)
        self.slider.setValue(value)
        self.slider.setAccessibleName(text)
        self.slider.wheelEvent = lambda event: event.ignore()  # type: ignore[method-assign]
        self.slider.valueChanged.connect(lambda v: (self._value.setText(fmt(v)), on_change(v)))
        name = label(text)
        name.setBuddy(self.slider)
        if hint:
            self.setToolTip(hint)
        top = QHBoxLayout()
        top.addWidget(name)
        top.addStretch(1)
        top.addWidget(self._value)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addLayout(top)
        box.addWidget(self.slider)


class MarkerTile(MarkerPainting, QPushButton):
    """Style choice that draws the real marker instead of naming it only."""

    _MARKER_SIZE = 30

    def __init__(self, style: str, text: str) -> None:
        super().__init__(text)
        self.setObjectName("Tile")
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._style = style  # type: ignore[assignment]
        self._size = self._MARKER_SIZE
        self._color = QColor(theme.TEXT)
        self._opacity = 1.0
        self._show_trail = False
        self._fixation_energy = 0.0
        self._trail = []

    def configure(self, color: str, opacity: float, show_trail: bool) -> None:
        self._color = QColor(color)
        self._opacity = opacity
        self._show_trail = show_trail
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        body = QRectF(1, 1, w - 2, h - 2)
        fill = theme.FIELD_HOVER if self.underMouse() or self.isDown() else theme.FIELD
        painter.setBrush(QColor(fill))
        painter.setPen(QPen(QColor(theme.TEXT), 2) if self.isChecked() else Qt.PenStyle.NoPen)
        painter.drawRoundedRect(body, theme.RADIUS_CONTROL, theme.RADIUS_CONTROL)
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(theme.TEXT), 1, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(body.adjusted(4, 4, -4, -4), 2, 2)

        cx, cy = w * 0.5, 30.0
        if self._style == "trail" or self._show_trail:
            cx = w * 0.62
            steps = 14
            self._trail = [
                ((cx - w * 0.34 * (1 - i / (steps - 1))) / w, (cy + 9 * math.sin((1 - i / (steps - 1)) * 3.0)) / h)
                for i in range(steps)
            ]
        else:
            self._trail = []
        painter.save()
        painter.setClipRect(body.adjusted(2, 2, -2, -22))
        self._paint_marker(painter, w, h, cx, cy, self._opacity)
        painter.restore()

        font = self.font()
        font.setPixelSize(theme.FONT_CAPTION)
        painter.setFont(font)
        painter.setPen(QColor(theme.TEXT if self.isChecked() else theme.TEXT_MUTED))
        painter.drawText(QRectF(0, h - 24, w, 20), Qt.AlignmentFlag.AlignCenter, self.text())


class Swatch(QPushButton):
    """Color choice; the selected one has a ring, so selection does not rely on hue."""

    def __init__(self, name: str, color: str) -> None:
        super().__init__()
        self.setObjectName("Swatch")
        self.color = color
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QPointF(self.width() / 2, self.height() / 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self.color))
        painter.drawEllipse(center, 10, 10)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.isChecked():
            painter.setPen(QPen(QColor(theme.TEXT), 2))
            painter.drawEllipse(center, 14, 14)
        elif self.hasFocus() or self.underMouse():
            painter.setPen(QPen(QColor(theme.LINE), 2))
            painter.drawEllipse(center, 14, 14)
        if self.hasFocus() and self.isChecked():
            painter.setPen(QPen(QColor(theme.BASE), 2))
            painter.drawEllipse(center, 11, 11)


class AccuracyView(QWidget):
    """The monitor at small scale with the average gaze error drawn to that scale."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(112, 72)
        self._screen = (1920.0, 1080.0)
        self._error_px: Optional[float] = None
        self._color = theme.TEXT

    def show_error(self, error_px: Optional[float], screen: tuple[float, float], color: str) -> None:
        self._error_px, self._screen, self._color = error_px, screen, color
        self.setAccessibleName(
            "Kalibrasyon yok" if error_px is None else f"Ortalama sapma {error_px:.0f} piksel"
        )
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        sw, sh = self._screen
        scale = min((self.width() - 2) / sw, (self.height() - 2) / sh)
        w, h = sw * scale, sh * scale
        frame = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        path = QPainterPath()
        path.addRoundedRect(frame, theme.RADIUS_CONTROL, theme.RADIUS_CONTROL)
        painter.fillPath(path, QColor(theme.WELL))
        if self._error_px is not None:
            painter.save()
            painter.setClipPath(path)
            fill = QColor(self._color)
            fill.setAlpha(70)
            painter.setBrush(fill)
            painter.setPen(QPen(QColor(self._color), 1.5))
            radius = max(2.0, self._error_px * scale)
            painter.drawEllipse(frame.center(), radius, radius)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.TEXT))
            painter.drawEllipse(frame.center(), 1.8, 1.8)
            painter.restore()
        style = Qt.PenStyle.SolidLine if self._error_px is not None else Qt.PenStyle.DashLine
        painter.setPen(QPen(QColor(theme.LINE), 1, style))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)


class ReadinessRow(QWidget):
    """One line of the check before calibration: state icon, what is checked, what to do."""

    def __init__(self) -> None:
        super().__init__()
        self._icon = label()
        self._icon.setFixedSize(20, 20)
        self._name = label("", "Heading")
        self._name.setFixedWidth(64)
        self._text = label("", "Muted", wrap=True)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(theme.SPACE_2)
        row.addWidget(self._icon)
        row.addWidget(self._name)
        row.addWidget(self._text, 1)
        self.setFixedHeight(24)
        self._state: Optional[Readiness] = None

    def show_state(self, state: Readiness) -> None:
        if state == self._state:
            return
        self._state = state
        icon, color = ("check", theme.OK) if state.ok else ("alert", theme.WARN)
        self._icon.setPixmap(icons.pixmap(icon, color, 20))
        self._name.setText(state.name)
        self._text.setText(state.text)


class CameraView(QWidget):
    """Camera image, or a message with an optional action when there is no image.

    The message lives outside this widget's own layout, so the size never depends on the
    state and nothing around it moves.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(448, 252)
        self._image: Optional[QImage] = None

        self._icon = label()
        self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._text = label("", "Muted", wrap=True)
        self._text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._action: Optional[Callable[[], None]] = None
        self._button = button("", on_click=lambda: self._action and self._action())
        self._message = QWidget(self)
        box = QVBoxLayout(self._message)
        box.setContentsMargins(theme.SPACE_6, theme.SPACE_4, theme.SPACE_6, theme.SPACE_4)
        box.setSpacing(theme.SPACE_3)
        box.addStretch(1)
        box.addWidget(self._icon)
        box.addWidget(self._text)
        box.addWidget(self._button, 0, Qt.AlignmentFlag.AlignHCenter)
        box.addStretch(1)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        self._message.setGeometry(self.rect())

    def show_image(self, image: QImage) -> None:
        self._image = image
        self._message.hide()
        self.update()

    def show_message(
        self,
        icon: str,
        text: str,
        action_text: str = "",
        action: Optional[Callable[[], None]] = None,
        color: str = theme.TEXT_MUTED,
    ) -> None:
        self._image = None
        self._icon.setPixmap(icons.pixmap(icon, color, 32))
        self._text.setText(text)
        self._action = action
        self._button.setText(action_text)
        self._button.setVisible(action is not None)
        self._message.show()
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), theme.RADIUS_VIEW, theme.RADIUS_VIEW)
        painter.setClipPath(path)
        painter.fillRect(self.rect(), QColor(theme.WELL))
        if self._image is not None and not self._image.isNull():
            size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(
                (self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height()
            )
            painter.drawImage(target, self._image)
