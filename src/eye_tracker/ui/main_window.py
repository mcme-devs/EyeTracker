"""Main control panel window, system tray, and app coordinator."""

from __future__ import annotations

import sys
from typing import Any, Optional

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QAction, QColor, QIcon, QImage, QPainter, QPen, QPixmap, QScreen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ..config import COLOR_PRESETS, RESOLUTION_PRESETS, STYLE_LABELS, AppConfig, OverlayStyle
from ..gaze_model import CalibrationSummary, GazeCalibrator
from ..tracker_thread import EyeTrackerThread, enumerate_cameras
from .calibration_window import CalibrationWindow
from .overlay_window import GazeOverlayWindow


def _create_app_icon(color_hex: str = "#22D3EE") -> QIcon:
    """Generate a crisp geometric vector-style icon programmatically (no external asset deps)."""
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor("#11141B"))
    painter.setPen(QPen(QColor(color_hex), 4.0))
    painter.drawEllipse(6, 6, 52, 52)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color_hex))
    painter.drawEllipse(22, 22, 20, 20)
    painter.setBrush(QColor("#F8FAFC"))
    painter.drawEllipse(28, 28, 8, 8)
    painter.end()
    return QIcon(pm)


DARK_STYLESHEET = """
QMainWindow, QWidget#Root {
    background-color: #0E1014;
    color: #E2E8F0;
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}
QFrame#Section {
    background-color: #161920;
    border: 1px solid #232834;
    border-radius: 10px;
}
QLabel#SectionTitle {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.4px;
}
QLabel#Muted {
    color: #94A3B8;
    font-size: 11px;
}
QLabel#ValueBadge {
    color: #E2E8F0;
    font-family: "Consolas", "Segoe UI", monospace;
    font-size: 11px;
}
QLabel#PreviewBox {
    background-color: #090B0E;
    border: 1px solid #232834;
    border-radius: 8px;
    color: #94A3B8;
}
QPushButton {
    background-color: #1F242F;
    color: #F1F5F9;
    border: 1px solid #2E3545;
    border-radius: 7px;
    padding: 7px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #282F3D;
    border-color: #3E475B;
}
QPushButton:pressed {
    background-color: #191D26;
}
QPushButton:focus {
    border-color: #22D3EE;
}
QPushButton:disabled {
    background-color: #151820;
    color: #64748B;
    border-color: #202530;
}
QPushButton#PrimaryButton {
    background-color: #0891B2;
    color: #F8FAFC;
    border: 1px solid #22D3EE;
}
QPushButton#PrimaryButton:hover {
    background-color: #06B6D4;
}
QPushButton#PrimaryButton:pressed {
    background-color: #0E7490;
}
QPushButton#ToggleActive {
    background-color: #13313B;
    color: #67E8F9;
    border: 1px solid #22D3EE;
}
QComboBox {
    background-color: #11141B;
    color: #F1F5F9;
    border: 1px solid #2E3545;
    border-radius: 6px;
    padding: 5px 10px;
}
QComboBox:hover, QComboBox:focus {
    border-color: #22D3EE;
}
QComboBox::drop-down {
    border: none;
    width: 22px;
}
QComboBox QAbstractItemView {
    background-color: #161920;
    color: #F1F5F9;
    border: 1px solid #2E3545;
    selection-background-color: #13313B;
}
QCheckBox {
    spacing: 8px;
    color: #CBD5E1;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #3E475B;
    background-color: #11141B;
}
QCheckBox::indicator:checked {
    background-color: #0891B2;
    border-color: #22D3EE;
}
QSlider::groove:horizontal {
    height: 5px;
    background: #252B37;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background: #22D3EE;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: #F8FAFC;
    border: 2px solid #22D3EE;
}
"""


_BADGE_OK = "#34D399"
_BADGE_WARN = "#FBBF24"


def calibration_badge(calibrator: GazeCalibrator, ai_enabled: bool, screen_diag_px: float) -> tuple[str, str]:
    """Calibration badge text and color for the model in use; suggests recalibrating for AI
    when the AI signal is on but the calibration has no iris+AI model (e.g. an old v6 file)."""

    def px(rmse: float) -> int:
        return int(round(rmse * screen_diag_px * 0.7))

    if not calibrator.is_calibrated:
        return "Kalibre edilmedi (Tahmini mod)", _BADGE_WARN
    s = calibrator.summary
    needs_ai_recalibration = ai_enabled and not calibrator.has_fused
    if s is None:
        if needs_ai_recalibration:
            return "Kayitli kalibrasyon · AI icin yeniden kalibre et", _BADGE_WARN
        return "Kayitli kalibrasyon aktif", _BADGE_OK
    iris_px = px(s.cv_rmse_norm)
    if calibrator.has_fused and s.fused_cv_rmse_norm is not None:
        fused_px = px(s.fused_cv_rmse_norm)
        if ai_enabled:
            return f"{s.quality_label} · AI ~{fused_px} px, Iris ~{iris_px} px", _BADGE_OK
        return f"Iris ~{iris_px} px (AI kapali; AI ile ~{fused_px} px)", _BADGE_OK
    if needs_ai_recalibration:
        return f"Iris ~{iris_px} px · AI icin yeniden kalibre et", _BADGE_WARN
    return f"{s.quality_label} (~{iris_px} px)", _BADGE_OK


class MainWindow(QMainWindow):
    """Compact control window managing camera tracking, calibration, and screen overlay."""

    def __init__(self, app: QApplication) -> None:
        super().__init__()
        self._app = app
        self._config = AppConfig.load()
        self._calibrator = GazeCalibrator()
        self._calibrator.load()

        self._paused = False
        self._calibrating = False
        self._shutting_down = False
        self._calibration_window: Optional[CalibrationWindow] = None
        self._color_buttons: dict[str, QPushButton] = {}
        self._last_camera_state = "loading"
        self._active_res_text = "--"
        self._active_backend = "Yukleniyor"
        self._active_fps = 0.0
        self._ai_enabled = False

        self.setWindowTitle("EyeTracker Overlay")
        self.setWindowIcon(_create_app_icon(self._config.overlay_color))
        self.setMinimumWidth(430)
        self.setMaximumWidth(480)
        self.setStyleSheet(DARK_STYLESHEET)

        # Create overlay bound to configured monitor.
        self._overlay = GazeOverlayWindow(self._get_selected_screen())
        self._sync_overlay_style()

        # Build UI & tray.
        self._build_ui()
        self._setup_tray()
        self._setup_hotkeys()

        # Start tracker thread.
        target_w, target_h = self._config.resolution_wh()
        self._tracker = EyeTrackerThread(
            calibrator=self._calibrator,
            camera_index=self._config.camera_index,
            target_width=target_w,
            target_height=target_h,
            mirror_camera=self._config.mirror_camera,
            smoothing=self._config.smoothing,
            head_gain=self._config.head_gain,
            blink_threshold=self._config.blink_threshold,
            show_preview=self._config.show_preview,
        )
        self._tracker.gaze_updated.connect(self._on_gaze_updated)
        self._tracker.frame_ready.connect(self._on_frame_ready)
        self._tracker.status_changed.connect(self._on_status_changed)
        self._tracker.resolution_changed.connect(self._on_resolution_changed)
        self._tracker.backend_changed.connect(self._on_backend_changed)
        self._tracker.ai_state_changed.connect(self._on_ai_state_changed)
        self._tracker.fps_updated.connect(self._on_fps_updated)
        self._tracker.start()

        if self._config.overlay_enabled:
            self._overlay.show()

        self._refresh_calibration_badge()
        self._refresh_toggle_styles()

    def _get_screens(self) -> list[QScreen]:
        screens = self._app.screens()
        if not screens:
            primary = self._app.primaryScreen()
            return [primary] if primary is not None else []
        return screens

    def _get_selected_screen(self) -> QScreen:
        screens = self._get_screens()
        idx = max(0, min(self._config.monitor_index, len(screens) - 1))
        self._config.monitor_index = idx
        return screens[idx]

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("Root")
        self.setCentralWidget(root)

        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # Header row: status indicator + FPS + quick tray minimize.
        header = QHBoxLayout()
        header.setSpacing(8)
        self._status_dot = QLabel()
        self._status_dot.setFixedSize(10, 10)
        self._set_dot_color("#F59E0B")
        self._status_label = QLabel("Kamera baslatiliyor...")
        self._status_label.setStyleSheet("font-weight: 600; color: #F1F5F9;")
        self._fps_label = QLabel("-- FPS")
        self._fps_label.setObjectName("ValueBadge")
        self._retry_btn = QPushButton("Tekrar Baglan")
        self._retry_btn.setVisible(False)
        self._retry_btn.clicked.connect(self._on_retry_camera)

        header.addWidget(self._status_dot)
        header.addWidget(self._status_label, 1)
        header.addWidget(self._retry_btn)
        header.addWidget(self._fps_label)
        layout.addLayout(header)

        # Camera preview section.
        preview_card = QFrame()
        preview_card.setObjectName("Section")
        preview_lay = QVBoxLayout(preview_card)
        preview_lay.setContentsMargins(10, 10, 10, 10)
        preview_lay.setSpacing(8)

        preview_top = QHBoxLayout()
        lbl_cam = QLabel("KAMERA ONIZLEME")
        lbl_cam.setObjectName("SectionTitle")
        self._preview_toggle = QCheckBox("Onizlemeyi goster")
        self._preview_toggle.setChecked(self._config.show_preview)
        self._preview_toggle.toggled.connect(self._on_preview_toggled)
        preview_top.addWidget(lbl_cam)
        preview_top.addStretch(1)
        preview_top.addWidget(self._preview_toggle)
        preview_lay.addLayout(preview_top)

        self._preview_label = QLabel("Kamera goruntusu bekleniyor...")
        self._preview_label.setObjectName("PreviewBox")
        self._preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_label.setFixedHeight(176)
        self._preview_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._preview_label.setVisible(self._config.show_preview)
        preview_lay.addWidget(self._preview_label)

        # Camera & Monitor pickers.
        device_grid = QGridLayout()
        device_grid.setHorizontalSpacing(8)
        device_grid.setVerticalSpacing(6)

        device_grid.addWidget(QLabel("Kamera"), 0, 0)
        self._camera_combo = QComboBox()
        self._populate_cameras()
        self._camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        device_grid.addWidget(self._camera_combo, 0, 1)

        refresh_cam_btn = QPushButton("Tara")
        refresh_cam_btn.setFixedWidth(64)
        refresh_cam_btn.clicked.connect(self._on_refresh_cameras)
        device_grid.addWidget(refresh_cam_btn, 0, 2)

        device_grid.addWidget(QLabel("Cozunurluk"), 1, 0)
        self._res_combo = QComboBox()
        for key, (label, _w, _h) in RESOLUTION_PRESETS.items():
            self._res_combo.addItem(label, key)
        cur_res_idx = self._res_combo.findData(self._config.camera_resolution)
        if cur_res_idx >= 0:
            self._res_combo.setCurrentIndex(cur_res_idx)
        self._res_combo.currentIndexChanged.connect(self._on_resolution_preset_changed)
        device_grid.addWidget(self._res_combo, 1, 1)

        self._mirror_check = QCheckBox("Ayna")
        self._mirror_check.setChecked(self._config.mirror_camera)
        self._mirror_check.toggled.connect(self._on_mirror_toggled)
        device_grid.addWidget(self._mirror_check, 1, 2)

        device_grid.addWidget(QLabel("Ekran"), 2, 0)
        self._monitor_combo = QComboBox()
        self._populate_monitors()
        self._monitor_combo.currentIndexChanged.connect(self._on_monitor_changed)
        device_grid.addWidget(self._monitor_combo, 2, 1, 1, 2)

        device_grid.setColumnStretch(1, 1)
        preview_lay.addLayout(device_grid)
        layout.addWidget(preview_card)

        # Calibration & Quick Controls section.
        action_card = QFrame()
        action_card.setObjectName("Section")
        action_lay = QVBoxLayout(action_card)
        action_lay.setContentsMargins(10, 10, 10, 10)
        action_lay.setSpacing(8)

        cal_top = QHBoxLayout()
        cal_title = QLabel("KALIBRASYON VE KONTROL")
        cal_title.setObjectName("SectionTitle")
        self._cal_badge = QLabel("Kalibre edilmedi")
        self._cal_badge.setObjectName("Muted")
        cal_top.addWidget(cal_title)
        cal_top.addStretch(1)
        cal_top.addWidget(self._cal_badge)
        action_lay.addLayout(cal_top)

        cal_row = QHBoxLayout()
        cal_row.setSpacing(8)
        self._cal_mode_combo = QComboBox()
        self._cal_mode_combo.addItem("9 Nokta (Hizli)", "9-point")
        self._cal_mode_combo.addItem("13 Nokta (Hassas)", "13-point")
        self._cal_mode_combo.addItem("16 Nokta (Ultra)", "16-point")
        mode_idx = self._cal_mode_combo.findData(self._config.calibration_mode)
        self._cal_mode_combo.setCurrentIndex(mode_idx if mode_idx >= 0 else 1)
        self._cal_mode_combo.currentIndexChanged.connect(self._on_cal_mode_changed)
        self._cal_mode_combo.setFixedWidth(145)

        self._calibrate_btn = QPushButton("Kalibrasyon Baslat  (Ctrl+Shift+C)")
        self._calibrate_btn.setObjectName("PrimaryButton")
        self._calibrate_btn.clicked.connect(self.start_calibration)

        cal_row.addWidget(self._cal_mode_combo)
        cal_row.addWidget(self._calibrate_btn, 1)
        action_lay.addLayout(cal_row)

        toggle_row = QHBoxLayout()
        toggle_row.setSpacing(6)
        self._overlay_btn = QPushButton("Overlay: Acik")
        self._overlay_btn.clicked.connect(self.toggle_overlay)
        self._recenter_btn = QPushButton("Merkezle")
        self._recenter_btn.setToolTip("Ekranin ortasina bakip basin (Ctrl+Shift+R)")
        self._recenter_btn.clicked.connect(self.recenter_gaze)
        self._pause_btn = QPushButton("Duraklat")
        self._pause_btn.clicked.connect(self.toggle_pause)
        self._tray_btn = QPushButton("Tepsi")
        self._tray_btn.clicked.connect(self.hide_to_tray)

        toggle_row.addWidget(self._overlay_btn, 1)
        toggle_row.addWidget(self._recenter_btn)
        toggle_row.addWidget(self._pause_btn)
        toggle_row.addWidget(self._tray_btn)
        action_lay.addLayout(toggle_row)
        layout.addWidget(action_card)

        # Appearance section.
        style_card = QFrame()
        style_card.setObjectName("Section")
        style_lay = QVBoxLayout(style_card)
        style_lay.setContentsMargins(10, 10, 10, 10)
        style_lay.setSpacing(8)

        lbl_style = QLabel("GORUNUM AYARLARI")
        lbl_style.setObjectName("SectionTitle")
        style_lay.addWidget(lbl_style)

        style_grid = QGridLayout()
        style_grid.setHorizontalSpacing(10)
        style_grid.setVerticalSpacing(7)

        style_grid.addWidget(QLabel("Stil"), 0, 0)
        self._style_combo = QComboBox()
        for key, label in STYLE_LABELS.items():
            self._style_combo.addItem(label, key)
        cur_style_idx = self._style_combo.findData(self._config.overlay_style)
        if cur_style_idx >= 0:
            self._style_combo.setCurrentIndex(cur_style_idx)
        self._style_combo.currentIndexChanged.connect(self._on_style_changed)
        style_grid.addWidget(self._style_combo, 0, 1, 1, 2)

        style_grid.addWidget(QLabel("Renk"), 1, 0)
        swatch_row = QHBoxLayout()
        swatch_row.setSpacing(6)
        for key, (name, hex_val) in COLOR_PRESETS.items():
            btn = QPushButton()
            btn.setFixedSize(26, 22)
            btn.setToolTip(name)
            btn.clicked.connect(lambda _checked=False, h=hex_val: self._on_color_selected(h))
            self._color_buttons[hex_val] = btn
            swatch_row.addWidget(btn)
        swatch_row.addStretch(1)
        self._trail_check = QCheckBox("Iz goster")
        self._trail_check.setChecked(self._config.show_trail)
        self._trail_check.toggled.connect(self._on_trail_toggled)
        swatch_row.addWidget(self._trail_check)
        style_grid.addLayout(swatch_row, 1, 1, 1, 2)
        self._refresh_color_swatches()

        # Size slider.
        style_grid.addWidget(QLabel("Boyut"), 2, 0)
        self._size_slider = QSlider(Qt.Orientation.Horizontal)
        self._size_slider.setRange(24, 150)
        self._size_slider.setValue(self._config.overlay_size)
        self._size_slider.valueChanged.connect(self._on_size_changed)
        self._size_val = QLabel(f"{self._config.overlay_size} px")
        self._size_val.setObjectName("ValueBadge")
        self._size_val.setFixedWidth(48)
        self._size_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        style_grid.addWidget(self._size_slider, 2, 1)
        style_grid.addWidget(self._size_val, 2, 2)

        # Opacity slider.
        style_grid.addWidget(QLabel("Saydamlik"), 3, 0)
        self._opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(20, 100)
        self._opacity_slider.setValue(int(round(self._config.overlay_opacity * 100)))
        self._opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self._opacity_val = QLabel(f"%{int(round(self._config.overlay_opacity * 100))}")
        self._opacity_val.setObjectName("ValueBadge")
        self._opacity_val.setFixedWidth(48)
        self._opacity_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        style_grid.addWidget(self._opacity_slider, 3, 1)
        style_grid.addWidget(self._opacity_val, 3, 2)

        # Smoothing slider.
        style_grid.addWidget(QLabel("Yumusaklik"), 4, 0)
        self._smooth_slider = QSlider(Qt.Orientation.Horizontal)
        self._smooth_slider.setRange(0, 100)
        self._smooth_slider.setValue(int(round(self._config.smoothing * 100)))
        self._smooth_slider.valueChanged.connect(self._on_smoothing_changed)
        self._smooth_val = QLabel(f"%{int(round(self._config.smoothing * 100))}")
        self._smooth_val.setObjectName("ValueBadge")
        self._smooth_val.setFixedWidth(48)
        self._smooth_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        style_grid.addWidget(self._smooth_slider, 4, 1)
        style_grid.addWidget(self._smooth_val, 4, 2)

        # Decoupled head-angle gain slider (0% = eyes only, 100% = calibrated eye+head).
        style_grid.addWidget(QLabel("Kafa Etkisi"), 5, 0)
        self._head_slider = QSlider(Qt.Orientation.Horizontal)
        self._head_slider.setRange(0, 180)
        self._head_slider.setValue(int(round(self._config.head_gain * 100)))
        self._head_slider.valueChanged.connect(self._on_head_gain_changed)
        self._head_val = QLabel(f"%{int(round(self._config.head_gain * 100))}")
        self._head_val.setObjectName("ValueBadge")
        self._head_val.setFixedWidth(48)
        self._head_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        style_grid.addWidget(self._head_slider, 5, 1)
        style_grid.addWidget(self._head_val, 5, 2)

        style_grid.setColumnStretch(1, 1)
        style_lay.addLayout(style_grid)
        layout.addWidget(style_card)

        # Concise Discord streaming guidance footer.
        tip = QLabel(
            "Discord yayininda Ekran (Screen) paylasimi secin. "
            "Kisayollar: Ctrl+Shift+E (Gizle/Goster), Ctrl+Shift+C (Kalibre), "
            "Ctrl+Shift+R (Ortaya bakip merkezle), Ctrl+Shift+P (Duraklat)."
        )
        tip.setObjectName("Muted")
        tip.setWordWrap(True)
        layout.addWidget(tip)
        self._hotkey_status = QLabel("")
        self._hotkey_status.setObjectName("Muted")
        self._hotkey_status.setWordWrap(True)
        self._hotkey_status.setVisible(False)
        layout.addWidget(self._hotkey_status)

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(_create_app_icon(self._config.overlay_color), self)
        self._tray.setToolTip("EyeTracker Overlay")
        menu = QMenu(self)

        act_show = QAction("Kontrol Panelini Ac", self)
        act_show.triggered.connect(self._restore_from_tray)
        menu.addAction(act_show)

        self._tray_overlay_act = QAction("Overlay Gizle (Ctrl+Shift+E)", self)
        self._tray_overlay_act.triggered.connect(self.toggle_overlay)
        menu.addAction(self._tray_overlay_act)

        act_cal = QAction("Kalibrasyon Baslat (Ctrl+Shift+C)", self)
        act_cal.triggered.connect(self.start_calibration)
        menu.addAction(act_cal)

        menu.addSeparator()
        act_quit = QAction("Cikis", self)
        act_quit.triggered.connect(self._quit_application)
        menu.addAction(act_quit)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _hotkey_actions(self) -> dict[str, Any]:
        return {
            "toggle-overlay": self.toggle_overlay,
            "calibrate": self.start_calibration,
            "pause": self.toggle_pause,
            "recenter": self.recenter_gaze,
        }

    def _setup_hotkeys(self) -> None:
        """Windows: RegisterHotKey. Linux: the desktop portal. Elsewhere: none."""
        self._hotkeys: Optional[Any] = None
        actions = self._hotkey_actions()
        if sys.platform == "win32":
            from .win32_overlay import MOD_CONTROL, MOD_SHIFT, VK_C, VK_E, VK_P, VK_R, GlobalHotkeyManager

            hotkeys = GlobalHotkeyManager()
            self._app.installNativeEventFilter(hotkeys)
            for hotkey_id, vk, action in (
                (GlobalHotkeyManager.HOTKEY_TOGGLE_OVERLAY, VK_E, "toggle-overlay"),
                (GlobalHotkeyManager.HOTKEY_CALIBRATE, VK_C, "calibrate"),
                (GlobalHotkeyManager.HOTKEY_PAUSE, VK_P, "pause"),
                (GlobalHotkeyManager.HOTKEY_RECENTER, VK_R, "recenter"),
            ):
                hotkeys.register(hotkey_id, MOD_CONTROL | MOD_SHIFT, vk, actions[action])
            self._hotkeys = hotkeys
        elif sys.platform.startswith("linux"):
            from .portal_hotkeys import PortalHotkeyManager

            portal = PortalHotkeyManager()
            portal.status_changed.connect(self._on_hotkey_status)
            portal.register_all(actions)
            self._hotkeys = portal

    def _on_hotkey_status(self, message: str) -> None:
        self._hotkey_status.setText(message)
        self._hotkey_status.setVisible(True)

    def _populate_cameras(self) -> None:
        self._camera_combo.blockSignals(True)
        self._camera_combo.clear()
        cameras = enumerate_cameras()
        known_indices = set()
        for idx, label in cameras:
            self._camera_combo.addItem(label, idx)
            known_indices.add(idx)
        if self._config.camera_index not in known_indices:
            self._camera_combo.addItem(
                f"Kamera {self._config.camera_index}",
                self._config.camera_index,
            )
        cur = self._camera_combo.findData(self._config.camera_index)
        if cur >= 0:
            self._camera_combo.setCurrentIndex(cur)
        self._camera_combo.blockSignals(False)

    def _populate_monitors(self) -> None:
        self._monitor_combo.blockSignals(True)
        self._monitor_combo.clear()
        for i, screen in enumerate(self._get_screens()):
            geo = screen.geometry()
            self._monitor_combo.addItem(
                f"Ekran {i + 1} ({geo.width()}x{geo.height()})",
                i,
            )
        idx = max(0, min(self._config.monitor_index, self._monitor_combo.count() - 1))
        self._monitor_combo.setCurrentIndex(idx)
        self._monitor_combo.blockSignals(False)

    def _set_dot_color(self, hex_color: str) -> None:
        self._status_dot.setStyleSheet(
            f"background-color: {hex_color}; border-radius: 5px;"
        )

    def _refresh_color_swatches(self) -> None:
        for hex_val, btn in self._color_buttons.items():
            selected = hex_val.lower() == self._config.overlay_color.lower()
            border = "2px solid #F8FAFC" if selected else "1px solid #334155"
            btn.setStyleSheet(
                f"background-color: {hex_val}; border: {border}; border-radius: 5px; padding: 0;"
            )

    def _refresh_calibration_badge(self) -> None:
        geo = self._get_selected_screen().geometry()
        diag = (geo.width() ** 2 + geo.height() ** 2) ** 0.5
        text, color = calibration_badge(self._calibrator, self._ai_enabled, diag)
        self._cal_badge.setText(text)
        self._cal_badge.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 600;")

    def _refresh_toggle_styles(self) -> None:
        if self._config.overlay_enabled:
            self._overlay_btn.setText("Overlay: Acik")
            self._overlay_btn.setObjectName("ToggleActive")
            self._tray_overlay_act.setText("Overlay Gizle (Ctrl+Shift+E)")
        else:
            self._overlay_btn.setText("Overlay: Kapali")
            self._overlay_btn.setObjectName("")
            self._tray_overlay_act.setText("Overlay Goster (Ctrl+Shift+E)")
        self._overlay_btn.style().unpolish(self._overlay_btn)
        self._overlay_btn.style().polish(self._overlay_btn)

        self._pause_btn.setText("Devam Et" if self._paused else "Duraklat")

    def _sync_overlay_style(self) -> None:
        self._overlay.configure(
            style=self._config.overlay_style,
            color_hex=self._config.overlay_color,
            size=self._config.overlay_size,
            opacity=self._config.overlay_opacity,
            show_trail=self._config.show_trail,
        )

    # --- Slots & Actions ---

    def _on_status_changed(self, state: str, message: str) -> None:
        self._last_camera_state = state
        self._status_label.setText(message)
        if state == "ready":
            self._set_dot_color("#22C55E")
            self._retry_btn.setVisible(False)
        elif state == "error":
            self._set_dot_color("#EF4444")
            self._retry_btn.setVisible(True)
            self._preview_label.setPixmap(QPixmap())
            self._preview_label.setText(message)
        else:
            self._set_dot_color("#F59E0B")
            self._retry_btn.setVisible(False)

    def _on_resolution_changed(self, width: int, height: int) -> None:
        if width > 0 and height > 0:
            self._active_res_text = f"{width}x{height}"
        else:
            self._active_res_text = "--"
        self._update_metrics_badge()

    def _on_backend_changed(self, label: str) -> None:
        self._active_backend = label
        self._update_metrics_badge()

    def _on_ai_state_changed(self, enabled: bool) -> None:
        self._ai_enabled = bool(enabled)
        self._refresh_calibration_badge()

    def _on_fps_updated(self, fps: float) -> None:
        self._active_fps = fps
        self._update_metrics_badge()

    def _update_metrics_badge(self) -> None:
        if self._active_fps > 0.0:
            self._fps_label.setText(
                f"{self._active_backend} · {self._active_res_text} · {self._active_fps:4.1f} FPS"
            )
        else:
            self._fps_label.setText(f"{self._active_backend} · {self._active_res_text}")

    def _on_gaze_updated(
        self,
        x_norm: float,
        y_norm: float,
        face_ok: bool,
        is_blinking: bool,
    ) -> None:
        if self._paused or self._calibrating:
            return
        self._overlay.update_gaze(x_norm, y_norm, face_ok, is_blinking)
        if self._last_camera_state == "ready":
            if face_ok:
                self._set_dot_color("#22C55E")
                self._status_label.setText("Takip aktif")
            else:
                self._set_dot_color("#F59E0B")
                self._status_label.setText("Yuz bekleniyor...")

    def _on_frame_ready(self, qimg: QImage) -> None:
        if not self._config.show_preview or not self.isVisible():
            return
        pm = QPixmap.fromImage(qimg).scaled(
            self._preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview_label.setPixmap(pm)

    def _on_preview_toggled(self, checked: bool) -> None:
        self._config.show_preview = checked
        self._preview_label.setVisible(checked)
        self._tracker.set_show_preview(checked)
        self._config.save()
        self.adjustSize()

    def _on_refresh_cameras(self) -> None:
        self._populate_cameras()

    def _on_retry_camera(self) -> None:
        self._tracker.request_reconnect()

    def _on_camera_changed(self, _idx: int) -> None:
        cam_idx = self._camera_combo.currentData()
        if cam_idx is None:
            return
        self._config.camera_index = int(cam_idx)
        self._tracker.set_camera_index(self._config.camera_index)
        self._config.save()

    def _on_resolution_preset_changed(self, _idx: int) -> None:
        res_key = self._res_combo.currentData()
        if res_key not in RESOLUTION_PRESETS:
            return
        self._config.camera_resolution = res_key
        w, h = self._config.resolution_wh()
        self._tracker.set_resolution(w, h)
        self._config.save()

    def _on_monitor_changed(self, _idx: int) -> None:
        mon_idx = self._monitor_combo.currentData()
        if mon_idx is None:
            return
        self._config.monitor_index = int(mon_idx)
        self._overlay.set_screen(self._get_selected_screen())
        self._config.save()

    def _on_mirror_toggled(self, checked: bool) -> None:
        self._config.mirror_camera = checked
        self._tracker.set_mirror_camera(checked)
        self._config.save()

    def _on_cal_mode_changed(self, _idx: int) -> None:
        mode = self._cal_mode_combo.currentData()
        if mode in ("9-point", "13-point", "16-point"):
            self._config.calibration_mode = mode
            self._config.save()

    def _on_style_changed(self, _idx: int) -> None:
        style = self._style_combo.currentData()
        if style in STYLE_LABELS:
            self._config.overlay_style = style
            self._sync_overlay_style()
            self._config.save()

    def _on_color_selected(self, hex_val: str) -> None:
        self._config.overlay_color = hex_val
        self._refresh_color_swatches()
        self._sync_overlay_style()
        icon = _create_app_icon(hex_val)
        self.setWindowIcon(icon)
        self._tray.setIcon(icon)
        self._config.save()

    def _on_trail_toggled(self, checked: bool) -> None:
        self._config.show_trail = checked
        self._sync_overlay_style()
        self._config.save()

    def _on_size_changed(self, val: int) -> None:
        self._config.overlay_size = int(val)
        self._size_val.setText(f"{val} px")
        self._sync_overlay_style()
        self._config.save()

    def _on_opacity_changed(self, val: int) -> None:
        self._config.overlay_opacity = val / 100.0
        self._opacity_val.setText(f"%{val}")
        self._sync_overlay_style()
        self._config.save()

    def _on_smoothing_changed(self, val: int) -> None:
        self._config.smoothing = val / 100.0
        self._smooth_val.setText(f"%{val}")
        self._tracker.set_smoothing(self._config.smoothing)
        self._config.save()

    def _on_head_gain_changed(self, val: int) -> None:
        self._config.head_gain = val / 100.0
        self._head_val.setText(f"%{val}")
        self._tracker.set_head_gain(self._config.head_gain)
        self._config.save()

    def toggle_overlay(self) -> None:
        self._config.overlay_enabled = not self._config.overlay_enabled
        if self._config.overlay_enabled and not self._paused and not self._calibrating:
            self._overlay.show()
        else:
            self._overlay.hide()
        self._refresh_toggle_styles()
        self._config.save()

    def toggle_pause(self) -> None:
        self._paused = not self._paused
        self._tracker.set_paused(self._paused)
        if self._paused:
            self._overlay.hide()
            self._set_dot_color("#94A3B8")
            self._status_label.setText("Duraklatildi")
        else:
            if self._config.overlay_enabled and not self._calibrating:
                self._overlay.show()
            self._status_label.setText("Takip devam ediyor...")
        self._refresh_toggle_styles()

    def recenter_gaze(self) -> None:
        if self._tracker.recenter_now():
            self._status_label.setText("Merkez hizalandi (Ctrl+Shift+R)")
        else:
            self._status_label.setText("Once kalibrasyon yapin")

    def start_calibration(self) -> None:
        if self._calibrating:
            return
        if self._paused:
            self.toggle_pause()

        self._calibrating = True
        self._overlay.hide()

        cal_win = CalibrationWindow(
            screen=self._get_selected_screen(),
            calibrator=self._calibrator,
            mode=self._config.calibration_mode,
            accent_color=self._config.overlay_color,
        )
        self._calibration_window = cal_win
        self._tracker.observation_ready.connect(cal_win.on_observation)
        cal_win.calibration_completed.connect(self._on_calibration_completed)
        cal_win.calibration_cancelled.connect(self._on_calibration_cancelled)
        cal_win.start()

    def _cleanup_calibration_window(self) -> None:
        if self._calibration_window is not None:
            try:
                self._tracker.observation_ready.disconnect(
                    self._calibration_window.on_observation
                )
            except TypeError:
                pass
            self._calibration_window.deleteLater()
            self._calibration_window = None
        self._calibrating = False
        if self._config.overlay_enabled and not self._paused:
            self._overlay.show()

    def _on_calibration_completed(self, summary: CalibrationSummary) -> None:
        self._cleanup_calibration_window()
        self._refresh_calibration_badge()
        self._status_label.setText(f"Kalibrasyon tamamlandi ({summary.quality_label})")

    def _on_calibration_cancelled(self, reason: str) -> None:
        self._cleanup_calibration_window()
        self._status_label.setText(reason)

    def hide_to_tray(self) -> None:
        self.hide()
        self._tracker.set_show_preview(False)
        self._tray.showMessage(
            "EyeTracker Overlay",
            "Arka planda calisiyor. Overlay: Ctrl+Shift+E, Kalibrasyon: Ctrl+Shift+C.",
            QSystemTrayIcon.MessageIcon.NoIcon,
            2500,
        )

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()
        self._tracker.set_show_preview(self._config.show_preview)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            if self.isVisible():
                self.hide_to_tray()
            else:
                self._restore_from_tray()

    def _quit_application(self) -> None:
        self._shutdown()
        self._app.quit()

    def _shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._config.save()
        if self._hotkeys is not None:
            self._hotkeys.unregister_all()
        self._tracker.stop()
        self._tracker.wait(2000)
        self._overlay.close()
        self._tray.hide()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._shutdown()
        event.accept()
        self._app.quit()
