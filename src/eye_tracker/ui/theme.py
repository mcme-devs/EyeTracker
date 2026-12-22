"""Design tokens and stylesheet for the control panel.

Decisions, so later changes follow them instead of picking again:

Typeface: the desktop's own UI font. The panel sits next to OBS, Discord and system
          settings, and that font covers Turkish on every platform without bundling files.
Primary:  the user's marker color. The rest of the window is neutral, so the one color in
          the panel is the one that shows up on screen.
Surfaces: untinted greys, as in video tools, because the camera image and the marker color
          are judged against them.
Radius:   4 px controls, 8 px camera view. Small, so dense rows of controls stay aligned.
Spacing:  4 px base: 4 8 12 16 24.
"""

from __future__ import annotations

from PyQt6.QtGui import QColor

BASE = "#1b1b1a"  # window
RAISED = "#242423"  # settings column
FIELD = "#323230"  # inputs and secondary buttons
FIELD_HOVER = "#3d3d3a"
FIELD_PRESSED = "#2b2b29"
LINE = "#858580"  # control outlines, 3:1 against every surface above
WELL = "#111110"  # camera view background

TEXT = "#f3f1ed"
TEXT_MUTED = "#b9b6af"
TEXT_DISABLED = "#8a8781"
ON_BRIGHT = "#141413"  # text on the accent color

OK = "#7ccf8a"
WARN = "#f0b657"
ERROR = "#ff8a7a"

SPACE_1, SPACE_2, SPACE_3, SPACE_4, SPACE_6 = 4, 8, 12, 16, 24
RADIUS_CONTROL = 4
RADIUS_VIEW = 8
CONTROL_HEIGHT = 36
TILE_HEIGHT = 80

FONT_CAPTION = 12
FONT_BODY = 14
FONT_TITLE = 20


def _luminance(color: QColor) -> float:
    def channel(value: float) -> float:
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * channel(color.redF())
        + 0.7152 * channel(color.greenF())
        + 0.0722 * channel(color.blueF())
    )


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two colors."""
    la, lb = sorted((_luminance(QColor(a)), _luminance(QColor(b))), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def text_on(background: str) -> str:
    """The more readable of the light and dark text colors on `background`."""
    return max((ON_BRIGHT, TEXT), key=lambda c: contrast(c, background))


def stylesheet(accent: str) -> str:
    hover = QColor(accent).lighter(112).name()
    pressed = QColor(accent).darker(118).name()
    return f"""
QWidget#Root {{ background: {BASE}; }}
QWidget#Settings {{ background: {RAISED}; }}
QLabel, QCheckBox, QPushButton, QComboBox {{ color: {TEXT}; font-size: {FONT_BODY}px; }}
QLabel#Title {{ font-size: {FONT_TITLE}px; font-weight: 600; }}
QLabel#Heading {{ font-weight: 600; }}
QLabel#Muted {{ color: {TEXT_MUTED}; }}
QLabel#Caption {{ color: {TEXT_MUTED}; font-size: {FONT_CAPTION}px; }}

QPushButton {{
    background: {FIELD};
    border: 2px solid transparent;
    border-radius: {RADIUS_CONTROL}px;
    padding: 0 {SPACE_3}px;
    min-height: {CONTROL_HEIGHT - 4}px;
}}
QPushButton:hover {{ background: {FIELD_HOVER}; }}
QPushButton:pressed {{ background: {FIELD_PRESSED}; }}
QPushButton:focus {{ border-color: {TEXT}; }}
QPushButton:disabled {{ color: {TEXT_DISABLED}; background: {FIELD_PRESSED}; }}
QPushButton#Primary {{ background: {accent}; color: {text_on(accent)}; font-weight: 600; }}
QPushButton#Primary:hover {{ background: {hover}; }}
QPushButton#Primary:pressed {{ background: {pressed}; }}
QPushButton#Primary:disabled {{ color: {TEXT_DISABLED}; background: {FIELD_PRESSED}; }}
QPushButton#Icon {{ padding: 0; min-width: {CONTROL_HEIGHT - 4}px; max-width: {CONTROL_HEIGHT - 4}px; }}
QPushButton#Tile {{ padding: 0; min-height: {TILE_HEIGHT}px; max-height: {TILE_HEIGHT}px; }}
QPushButton#Swatch {{ padding: 0; min-height: 28px; max-height: 28px; min-width: 28px; max-width: 28px; }}

QPushButton#Tab {{
    background: transparent; color: {TEXT_MUTED}; font-weight: 600;
    border: none; border-bottom: 2px solid {FIELD_HOVER}; border-radius: 0; padding: 0;
}}
QPushButton#Tab:hover {{ color: {TEXT}; }}
QPushButton#Tab:checked {{ color: {TEXT}; border-bottom-color: {accent}; }}
QPushButton#Tab:focus {{ border: 2px solid {TEXT}; border-radius: {RADIUS_CONTROL}px; }}

QLineEdit {{
    background: {FIELD};
    color: {TEXT};
    font-size: {FONT_BODY}px;
    border: 2px solid transparent;
    border-radius: {RADIUS_CONTROL}px;
    padding: 0 {SPACE_2 - 2}px;
    min-height: {CONTROL_HEIGHT - 4}px;
    selection-background-color: {accent};
    selection-color: {text_on(accent)};
}}
QLineEdit:hover {{ background: {FIELD_HOVER}; }}
QLineEdit:focus {{ border-color: {TEXT}; }}
QLineEdit:read-only {{ background: {WELL}; color: {TEXT_MUTED}; }}
QLabel#Error {{ color: {ERROR}; font-size: {FONT_CAPTION}px; }}

QComboBox {{
    background: {FIELD};
    border: 2px solid transparent;
    border-radius: {RADIUS_CONTROL}px;
    padding: 0 {SPACE_6 + SPACE_1}px 0 {SPACE_2}px;
    min-height: {CONTROL_HEIGHT - 4}px;
}}
QComboBox:hover {{ background: {FIELD_HOVER}; }}
QComboBox:focus {{ border-color: {TEXT}; }}
QComboBox::drop-down {{ border: none; width: 0; }}
QComboBox QAbstractItemView {{
    background: {FIELD};
    color: {TEXT};
    border: 1px solid {LINE};
    outline: none;
    selection-background-color: {accent};
    selection-color: {text_on(accent)};
}}

QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -7px 0;
    border-radius: 9px; border: 2px solid {RAISED}; background: {TEXT};
}}
QSlider::handle:horizontal:hover {{ background: {accent}; }}
QSlider::handle:horizontal:focus {{ border-color: {accent}; }}

QMenu {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: {SPACE_1}px; }}
QMenu::item {{ padding: {SPACE_2}px {SPACE_4}px; border-radius: {RADIUS_CONTROL}px; }}
QMenu::item:selected {{ background: {FIELD_HOVER}; }}
QMenu::separator {{ height: 1px; background: {FIELD_HOVER}; margin: {SPACE_1}px; }}
QToolTip {{ background: {FIELD}; color: {TEXT}; border: 1px solid {LINE}; padding: {SPACE_1}px; }}
"""
