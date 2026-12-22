"""Main control panel window, system tray, and app coordinator."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any, Optional

from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtGui import QAction, QColor, QIcon, QImage, QPainter, QPen, QPixmap, QScreen
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QGridLayout,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ..config import COLOR_PRESETS, RESOLUTION_PRESETS, ROOM_PATH, STYLE_LABELS, AppConfig
from ..gaze_model import CalibrationSummary, GazeCalibrator, build_calibration_steps
from ..room import Invite, Peer, RoomState, to_shared
from ..room_link import RoomLink
from ..tracker_thread import EyeTrackerThread, enumerate_cameras
from . import icons, theme
from .calibration_window import CalibrationWindow
from .overlay_window import GazeOverlayWindow
from .room_panel import RoomPanel
from .widgets import (
    AccuracyView,
    CameraView,
    MarkerTile,
    Select,
    SliderRow,
    Swatch,
    Switch,
    button,
    field,
    format_distance,
    label,
    pixels_per_cm,
    set_button_icon,
)

NOTICE_MS = 3500
WARNING_NOTICE_MS = 8000
_CAMERA_FPS = 30.0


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


# Labels as stored in calibration files, and how the panel words them.
_QUALITY_TEXT = {
    "Yuksek Hassasiyet": "Yüksek doğruluk",
    "Iyi": "İyi doğruluk",
    "Orta (Tekrar kalibre edilebilir)": "Orta doğruluk",
}


@dataclass(frozen=True)
class CalibrationStatus:
    title: str
    detail: str
    color: str
    error_px: Optional[float] = None  # average error of the model in use


def calibration_status(
    calibrator: GazeCalibrator,
    ai_enabled: bool,
    screen_px: tuple[float, float],
    px_per_cm: Optional[float] = None,
) -> CalibrationStatus:
    """What the panel says about the calibration in use; suggests recalibrating for AI when
    the AI signal is on but the calibration has no iris+AI model (e.g. an old v6 file)."""
    if not calibrator.is_calibrated:
        return CalibrationStatus(
            "Kalibre edilmedi", "İşaretçi şimdilik tahmini bir konum gösteriyor.", theme.WARN
        )
    needs_ai = ai_enabled and not calibrator.has_fused
    ai_hint = "AI için yeniden kalibre et."
    s = calibrator.summary
    if s is None:
        return CalibrationStatus(
            "Kayıtlı kalibrasyon",
            ai_hint if needs_ai else "Sapma bilgisi bu dosyada yok.",
            theme.WARN if needs_ai else theme.OK,
        )

    def error_px(fused: bool) -> int:
        """Measured at the check points; older calibrations only have the estimate from fitting."""
        measured = s.check_errors(*screen_px, fused=fused)
        if measured:
            return int(round(sum(measured) / len(measured)))
        rmse = s.fused_cv_rmse_norm if fused and s.fused_cv_rmse_norm is not None else s.cv_rmse_norm
        return int(round(rmse * (screen_px[0] ** 2 + screen_px[1] ** 2) ** 0.5 * 0.7))

    def text(px: int) -> str:
        return format_distance(px, px_per_cm)

    name = "Ölçülen sapma" if s.checks else "Ortalama sapma"
    title = _QUALITY_TEXT.get(s.quality_label, s.quality_label)
    color = theme.WARN if s.quality_label.startswith("Orta") else theme.OK
    iris_px = error_px(fused=False)
    if calibrator.has_fused and s.fused_cv_rmse_norm is not None:
        fused_px = error_px(fused=True)
        if ai_enabled:
            detail, used = f"{name} {text(fused_px)}. Yalnızca iris ile {text(iris_px)}.", fused_px
        else:
            detail, used = f"AI kapalı. {name} {text(iris_px)}, AI ile {text(fused_px)}.", iris_px
        return CalibrationStatus(title, detail, color, used)
    if needs_ai:
        return CalibrationStatus(title, f"{name} {text(iris_px)}. {ai_hint}", theme.WARN, iris_px)
    return CalibrationStatus(title, f"{name} {text(iris_px)}.", color, iris_px)


def _calibration_seconds(mode: str) -> int:
    """Usual run time of a calibration mode without the preparation and repeated targets, rounded to 5 s."""
    steps = build_calibration_steps(mode)
    total = CalibrationWindow.INTRO_SECONDS * len({step.kind for step in steps})
    for step in steps:
        total += CalibrationWindow.TRAVEL_SECONDS + step.settle_seconds + step.samples_needed / _CAMERA_FPS
    return int(round(total / 5.0) * 5)


class MainWindow(QMainWindow):
    """Control panel: camera and tracking state on the left, settings on the right."""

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
        self._tiles: dict[str, MarkerTile] = {}
        self._camera_state = "loading"
        self._camera_message = "Kamera açılıyor"
        self._reconnecting = False
        self._face_ok = False
        self._active_res_text = ""
        self._active_backend = ""
        self._active_fps = 0.0
        self._ai_enabled = False
        self._room: Optional[RoomLink] = None
        self._room_state = RoomState()
        self._guest_marker_shown = False
        self._notice: Optional[tuple[str, str, str]] = None
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self._clear_notice)

        self.setWindowTitle("EyeTracker Overlay")
        self.setWindowIcon(_create_app_icon(self._config.overlay_color))

        self._size_corrections = 0
        self._default_size = QSize()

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
        self._tracker.finished.connect(self._on_tracker_finished)
        self._tracker.start()

        self._refresh_overlay()
        self._refresh_calibration()
        self._refresh_toggles()
        self._refresh_status()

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

    # --- Layout ---

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("Root")
        self.setCentralWidget(root)
        columns = QHBoxLayout(root)
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(0)
        columns.addLayout(self._build_tracking_column(), 1)
        columns.addWidget(self._build_settings_column())
        self._apply_accent()
        root.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        root.setFocus()  # otherwise the first button opens with a focus ring
        self._default_size = QSize(1000, self.minimumSizeHint().height())
        self.resize(self._default_size)

    def _build_tracking_column(self) -> QVBoxLayout:
        self._status_icon = label()
        self._status_icon.setFixedSize(24, 28)
        self._status_title = label("", "Title")
        self._status_detail = label("", "Muted")
        self._status_detail.setMinimumHeight(20)
        self._tray_btn = button("", "minimize", "Icon", self.hide_to_tray)
        self._tray_btn.setAccessibleName("Tepsiye küçült")
        self._tray_btn.setToolTip("Tepsiye küçült, takip arka planda sürer")

        title_row = QHBoxLayout()
        title_row.setSpacing(theme.SPACE_1)
        title_row.addWidget(self._status_icon)
        title_row.addWidget(self._status_title, 1)
        title_row.addWidget(self._tray_btn)
        header = QVBoxLayout()
        header.setSpacing(0)
        header.addLayout(title_row)
        header.addWidget(self._status_detail)

        self._camera_view = CameraView()

        column = QVBoxLayout()
        column.setContentsMargins(theme.SPACE_6, theme.SPACE_4, theme.SPACE_6, theme.SPACE_6)
        column.setSpacing(theme.SPACE_4)
        column.addLayout(header)
        column.addWidget(self._camera_view, 1)
        column.addLayout(self._build_actions())
        column.addLayout(self._build_sources())
        return column

    def _build_actions(self) -> QGridLayout:
        self._calibrate_btn = button("Kalibre et", "target", "Primary", self.start_calibration)
        self._recenter_btn = button("Ortala", "crosshair", "", self.recenter_gaze)
        self._recenter_btn.setToolTip("Ekranın ortasına bakarken bas; kayan işaretçiyi düzeltir")
        self._pause_btn = button("Duraklat", "pause", "", self.toggle_pause)
        self._overlay_btn = button("İşaretçiyi göster", "eye", "", self.toggle_overlay)
        # Reserve room for the longer label, so toggling does not move the other buttons.
        self._overlay_btn.setMinimumWidth(self._overlay_btn.sizeHint().width() + theme.SPACE_6)

        grid = QGridLayout()
        grid.setHorizontalSpacing(theme.SPACE_2)
        grid.setVerticalSpacing(theme.SPACE_1)
        self._shortcut_labels = []
        for col, (btn, keys, stretch) in enumerate(
            (
                (self._calibrate_btn, "Ctrl+Shift+C", 4),
                (self._recenter_btn, "Ctrl+Shift+R", 3),
                (self._pause_btn, "Ctrl+Shift+P", 3),
                (self._overlay_btn, "Ctrl+Shift+E", 4),
            )
        ):
            caption = label(keys, "Caption")
            caption.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            self._shortcut_labels.append(caption)
            grid.addWidget(btn, 0, col)
            grid.addWidget(caption, 1, col)
            grid.setColumnStretch(col, stretch)
        self._hotkey_status = label("", "Caption", wrap=True)
        self._hotkey_status.setVisible(False)
        grid.addWidget(self._hotkey_status, 1, 0, 1, 4)
        return grid

    def _build_sources(self) -> QGridLayout:
        self._camera_combo = Select()
        self._populate_cameras()
        self._camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        rescan = button("", "refresh", "Icon", self._on_refresh_cameras)
        rescan.setAccessibleName("Kameraları yeniden tara")
        rescan.setToolTip("Kameraları yeniden tara")

        self._res_combo = Select()
        for key, (text, _w, _h) in RESOLUTION_PRESETS.items():
            self._res_combo.addItem(text, key)
        self._res_combo.setCurrentIndex(max(0, self._res_combo.findData(self._config.camera_resolution)))
        self._res_combo.currentIndexChanged.connect(self._on_resolution_preset_changed)

        self._monitor_combo = Select()
        self._populate_monitors()
        self._monitor_combo.setToolTip("İşaretçi ve kalibrasyon bu ekranda açılır")
        self._monitor_combo.currentIndexChanged.connect(self._on_monitor_changed)

        self._preview_toggle = Switch("Önizleme")
        self._preview_toggle.setChecked(self._config.show_preview)
        self._preview_toggle.toggled.connect(self._on_preview_toggled)
        self._mirror_check = Switch("Aynala")
        self._mirror_check.setChecked(self._config.mirror_camera)
        self._mirror_check.toggled.connect(self._on_mirror_toggled)
        switches = QHBoxLayout()
        switches.setSpacing(theme.SPACE_4)
        switches.addWidget(self._preview_toggle)
        switches.addWidget(self._mirror_check)
        switches.addStretch(1)

        grid = QGridLayout()
        grid.setHorizontalSpacing(theme.SPACE_4)
        grid.setVerticalSpacing(theme.SPACE_3)
        grid.addLayout(field("Kamera", self._camera_combo, rescan), 0, 0)
        grid.addLayout(field("Çözünürlük", self._res_combo), 0, 1)
        grid.addLayout(field("Ekran", self._monitor_combo), 1, 0)
        grid.addLayout(switches, 1, 1, Qt.AlignmentFlag.AlignBottom)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        return grid

    def _build_settings_column(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Settings")
        panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        panel.setFixedWidth(344)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(theme.SPACE_6, theme.SPACE_3, theme.SPACE_6, theme.SPACE_6)
        outer.setSpacing(theme.SPACE_4)
        self._pages = QStackedWidget()
        self._room_panel = RoomPanel(self._config.room_name)
        self._room_panel.open_requested.connect(self._on_open_room)
        self._room_panel.join_requested.connect(self._on_join_room)
        self._room_panel.leave_requested.connect(self._leave_room)
        self._room_panel.kick_requested.connect(self._on_kick)

        tabs = QHBoxLayout()
        tabs.setSpacing(0)
        tab_group = QButtonGroup(self)
        self._tabs = []
        for index, (text, page) in enumerate((("Ayarlar", self._build_settings()), ("Oda", self._room_panel))):
            tab = button(text, "", "Tab", lambda i=index: self._pages.setCurrentIndex(i))
            tab.setCheckable(True)
            tab.setChecked(index == 0)
            tab_group.addButton(tab)
            tabs.addWidget(tab, 1)
            self._tabs.append(tab)
            self._pages.addWidget(page)
        outer.addLayout(tabs)
        outer.addWidget(self._pages, 1)
        return panel

    def _build_settings(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(theme.SPACE_3)

        # Calibration
        self._accuracy_view = AccuracyView()
        self._cal_title = label("", "Heading")
        self._cal_detail = label("", "Caption", wrap=True)
        self._cal_detail.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._cal_detail.setMinimumHeight(48)
        text = QVBoxLayout()
        text.setSpacing(theme.SPACE_1)
        text.addWidget(self._cal_title)
        text.addWidget(self._cal_detail, 1)
        accuracy_row = QWidget()
        accuracy_row.setFixedHeight(self._accuracy_view.height() + theme.SPACE_1)
        accuracy = QHBoxLayout(accuracy_row)
        accuracy.setContentsMargins(0, 0, 0, 0)
        accuracy.setSpacing(theme.SPACE_3)
        accuracy.addWidget(self._accuracy_view, 0, Qt.AlignmentFlag.AlignTop)
        accuracy.addLayout(text, 1)

        self._cal_mode_combo = Select()
        for mode in ("9-point", "13-point", "16-point"):
            points = mode.split("-")[0]
            self._cal_mode_combo.addItem(f"{points} nokta, yaklaşık {_calibration_seconds(mode)} sn", mode)
        mode_idx = self._cal_mode_combo.findData(self._config.calibration_mode)
        self._cal_mode_combo.setCurrentIndex(mode_idx if mode_idx >= 0 else 1)
        self._cal_mode_combo.currentIndexChanged.connect(self._on_cal_mode_changed)
        column.addWidget(accuracy_row)
        column.addLayout(field("Kalibrasyon ayrıntısı", self._cal_mode_combo))
        column.addSpacing(theme.SPACE_3)

        # Marker
        column.addWidget(label("İşaretçi", "Heading"))
        tiles = QHBoxLayout()
        tiles.setSpacing(theme.SPACE_2)
        tile_group = QButtonGroup(self)
        for key, name in STYLE_LABELS.items():
            tile = MarkerTile(key, name)
            tile.setChecked(key == self._config.overlay_style)
            tile.clicked.connect(lambda _checked=False, k=key: self._on_style_selected(k))
            self._tiles[key] = tile
            tile_group.addButton(tile)
            tiles.addWidget(tile)
        column.addLayout(tiles)
        column.addSpacing(theme.SPACE_1)

        colors = QHBoxLayout()
        colors.setSpacing(theme.SPACE_1)
        swatch_group = QButtonGroup(self)
        for name, hex_val in COLOR_PRESETS.values():
            swatch = Swatch(name, hex_val)
            swatch.setChecked(hex_val.lower() == self._config.overlay_color.lower())
            swatch.clicked.connect(lambda _checked=False, h=hex_val: self._on_color_selected(h))
            swatch_group.addButton(swatch)
            colors.addWidget(swatch)
        colors.addStretch(1)
        self._trail_check = Switch("İz bırak")
        self._trail_check.setChecked(self._config.show_trail)
        self._trail_check.toggled.connect(self._on_trail_toggled)
        colors.addWidget(self._trail_check)
        column.addLayout(colors)

        column.addWidget(
            SliderRow("Boyut", (24, 150), self._config.overlay_size, lambda v: f"{v} px", self._on_size_changed)
        )
        column.addWidget(
            SliderRow(
                "Opaklık",
                (20, 100),
                int(round(self._config.overlay_opacity * 100)),
                lambda v: f"%{v}",
                self._on_opacity_changed,
            )
        )
        column.addSpacing(theme.SPACE_3)

        # Tracking
        column.addWidget(label("Takip", "Heading"))
        column.addWidget(
            SliderRow(
                "Yumuşatma",
                (0, 100),
                int(round(self._config.smoothing * 100)),
                lambda v: f"%{v}",
                self._on_smoothing_changed,
                "Yüksek değer titremeyi azaltır, işaretçiyi biraz geciktirir",
            )
        )
        column.addWidget(
            SliderRow(
                "Baş hareketinin etkisi",
                (0, 180),
                int(round(self._config.head_gain * 100)),
                lambda v: f"%{v}",
                self._on_head_gain_changed,
                "%0 yalnızca gözleri izler, %100 kalibrasyondaki orandır",
            )
        )
        column.addStretch(1)
        column.addWidget(label("Discord yayınında pencereyi değil, tüm ekranı paylaş.", "Caption", wrap=True))
        return page

    def _apply_accent(self) -> None:
        """The marker color is also the panel's accent."""
        accent = self._config.overlay_color
        self.setStyleSheet(theme.stylesheet(accent))
        set_button_icon(self._calibrate_btn, "target", theme.text_on(accent))
        for switch in (self._preview_toggle, self._mirror_check, self._trail_check):
            switch.set_accent(accent)
        self._refresh_tiles()

    def _refresh_tiles(self) -> None:
        for tile in self._tiles.values():
            tile.configure(self._config.overlay_color, self._config.overlay_opacity, self._config.show_trail)

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(_create_app_icon(self._config.overlay_color), self)
        self._tray.setToolTip("EyeTracker Overlay")
        menu = QMenu(self)

        act_show = QAction("Kontrol panelini aç", self)
        act_show.triggered.connect(self._restore_from_tray)
        menu.addAction(act_show)

        self._tray_overlay_act = QAction("İşaretçiyi gizle", self)
        self._tray_overlay_act.triggered.connect(self.toggle_overlay)
        menu.addAction(self._tray_overlay_act)

        act_cal = QAction("Kalibre et", self)
        act_cal.triggered.connect(self.start_calibration)
        menu.addAction(act_cal)

        menu.addSeparator()
        act_quit = QAction("Çıkış", self)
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
        from .portal_hotkeys import BOUND_MESSAGE

        bound = message == BOUND_MESSAGE
        for caption in self._shortcut_labels:
            caption.setVisible(bound)
        self._hotkey_status.setText("" if bound else message)
        self._hotkey_status.setVisible(not bound)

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
            self._monitor_combo.addItem(
                f"Ekran {i + 1}, {self._screen_px(screen)}",
                i,
            )
        idx = max(0, min(self._config.monitor_index, self._monitor_combo.count() - 1))
        self._monitor_combo.setCurrentIndex(idx)
        self._monitor_combo.blockSignals(False)

    @staticmethod
    def _screen_px(screen: QScreen) -> str:
        size, dpr = screen.geometry().size(), screen.devicePixelRatio()
        return f"{round(size.width() * dpr)} × {round(size.height() * dpr)}"

    def _refresh_calibration(self) -> None:
        screen = self._get_selected_screen()
        geo = screen.geometry()
        status = calibration_status(
            self._calibrator, self._ai_enabled, (geo.width(), geo.height()), pixels_per_cm(screen)
        )
        self._cal_title.setText(status.title)
        self._cal_detail.setText(status.detail)
        self._accuracy_view.show_error(status.error_px, (geo.width(), geo.height()), status.color)

    def _refresh_toggles(self) -> None:
        shown = self._own_marker_shown()
        text = "İşaretçiyi gizle" if shown else "İşaretçiyi göster"
        self._overlay_btn.setText(text)
        set_button_icon(self._overlay_btn, "eye-off" if shown else "eye")
        self._tray_overlay_act.setText(text)
        self._pause_btn.setText("Devam et" if self._paused else "Duraklat")
        set_button_icon(self._pause_btn, "play" if self._paused else "pause")

    # --- Status line and camera view ---

    def _metrics_text(self) -> str:
        fps = f"{self._active_fps:.0f} FPS" if self._active_fps > 0.0 else ""
        return " · ".join(part for part in (self._active_backend, self._active_res_text, fps) if part)

    def _status(self) -> tuple[str, str, str, str]:
        """Icon, color, title and detail for the current state, most urgent first."""
        if self._camera_state == "error":
            title, _, _hint = self._camera_message.partition(". ")
            return "alert", theme.ERROR, title.rstrip("."), "Bağlantı kendiliğinden yeniden deneniyor."
        if self._camera_state == "fatal":
            return "alert", theme.ERROR, "Takip başlatılamadı", "Ayrıntı kamera alanında."
        if self._notice is not None:
            icon, color, text = self._notice
            return icon, color, text, self._metrics_text()
        if self._paused:
            return "pause", theme.TEXT_MUTED, "Duraklatıldı", "İşaretçi gizli, kamera görüntüsü işlenmiyor."
        if self._camera_state == "loading":
            return "loader", theme.TEXT_MUTED, "Hazırlanıyor", self._camera_message
        if not self._face_ok:
            return "user-x", theme.WARN, "Yüzün görünmüyor", "Kameraya dön ve yüzünün aydınlık olduğundan emin ol."
        return "check", theme.OK, "Takip ediliyor", self._metrics_text()

    def _refresh_status(self) -> None:
        icon, color, title, detail = self._status()
        if (icon, color) != getattr(self, "_status_icon_key", None):
            self._status_icon_key = (icon, color)
            self._status_icon.setPixmap(icons.pixmap(icon, color, 20))
        self._status_title.setText(title)
        self._status_detail.setText(detail)
        self._refresh_camera_view()

    def _refresh_camera_view(self) -> None:
        """Pick the message for the camera area; live frames replace it in `_on_frame_ready`."""
        if self._camera_state == "error":
            _title, _, hint = self._camera_message.partition(". ")
            key: tuple[Any, ...] = (
                "video-off", hint or self._camera_message, "Yeniden bağlan", self._on_retry_camera, theme.ERROR
            )
        elif self._camera_state == "fatal":
            key = ("alert", self._camera_message, "Yeniden dene", self._on_retry_camera, theme.ERROR)
        elif self._camera_state == "loading":
            key = ("loader", self._camera_message)
        elif not self._config.show_preview:
            key = ("eye-off", "Önizleme kapalı, takip sürüyor.", "Önizlemeyi aç", self._open_preview)
        elif self._paused:
            key = ("pause", "Takip duraklatıldı.", "Devam et", self.toggle_pause)
        else:
            key = ("live",)
        if key == getattr(self, "_camera_view_key", None):
            return
        self._camera_view_key = key
        if key == ("live",):
            self._camera_view.show_message("loader", "Görüntü bekleniyor")
        else:
            self._camera_view.show_message(*key)

    def _open_preview(self) -> None:
        self._preview_toggle.setChecked(True)

    def _show_notice(self, text: str, icon: str = "check", color: str = theme.OK, ms: int = NOTICE_MS) -> None:
        """Hold a message in the status line; frames keep arriving and must not erase it."""
        self._notice = (icon, color, text)
        self._notice_timer.start(ms)
        self._refresh_status()

    def _clear_notice(self) -> None:
        self._notice = None
        self._refresh_status()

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
        if state == "loading" and self._camera_state == "error" and not self._reconnecting:
            return  # automatic retry every 1.5 s; keep the error on screen instead of flickering
        self._reconnecting = False
        if state == "ready" and self._camera_state == "ready":
            self._show_notice(message, "alert", theme.WARN, WARNING_NOTICE_MS)
            return
        self._camera_state = state
        self._camera_message = message
        if state != "ready":
            self._active_fps = 0.0
            self._face_ok = False
        self._refresh_status()

    def _on_tracker_finished(self) -> None:
        """The thread ends by itself only when its models could not be loaded."""
        if not self._shutting_down:
            self._camera_state = "fatal"
            self._refresh_status()

    def _on_resolution_changed(self, width: int, height: int) -> None:
        self._active_res_text = f"{width} × {height}" if width > 0 and height > 0 else ""
        self._refresh_status()

    def _on_backend_changed(self, text: str) -> None:
        self._active_backend = text
        self._refresh_status()

    def _on_ai_state_changed(self, enabled: bool) -> None:
        self._ai_enabled = bool(enabled)
        self._refresh_calibration()

    def _on_fps_updated(self, fps: float) -> None:
        self._active_fps = fps
        self._refresh_status()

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
        if self._room is not None and self._room_state.role == "guest":
            shared = to_shared(x_norm, y_norm, self._screen_size(), self._room_state.screen) if face_ok else None
            self._room.send_gaze(*(shared or (0.5, 0.5)), shared is not None)
        if face_ok != self._face_ok:
            self._face_ok = face_ok
            self._refresh_status()

    def _on_frame_ready(self, qimg: QImage) -> None:
        if self.isVisible() and getattr(self, "_camera_view_key", None) == ("live",):
            self._camera_view.show_image(qimg)

    def _on_preview_toggled(self, checked: bool) -> None:
        self._config.show_preview = checked
        self._tracker.set_show_preview(checked)
        self._config.save()
        self._refresh_camera_view()

    def _on_refresh_cameras(self) -> None:
        self._populate_cameras()

    def _on_retry_camera(self) -> None:
        self._reconnecting = True
        if self._tracker.isRunning():
            self._tracker.request_reconnect()
        else:
            self._tracker.start()  # model loading failed earlier; run it again
        self._on_status_changed("loading", "Yeniden bağlanılıyor")

    def _on_camera_changed(self, _idx: int) -> None:
        cam_idx = self._camera_combo.currentData()
        if cam_idx is None:
            return
        self._config.camera_index = int(cam_idx)
        self._reconnecting = True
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
        if self._room is not None:
            self._room.set_screen(self._screen_size())
            self._refresh_room()
        self._config.save()
        self._refresh_calibration()

    def _on_mirror_toggled(self, checked: bool) -> None:
        self._config.mirror_camera = checked
        self._tracker.set_mirror_camera(checked)
        self._config.save()

    def _on_cal_mode_changed(self, _idx: int) -> None:
        mode = self._cal_mode_combo.currentData()
        if mode in ("9-point", "13-point", "16-point"):
            self._config.calibration_mode = mode
            self._config.save()

    def _on_style_selected(self, style: str) -> None:
        if style in STYLE_LABELS:
            self._config.overlay_style = style  # type: ignore[assignment]
            self._sync_overlay_style()
            self._config.save()

    def _on_color_selected(self, hex_val: str) -> None:
        self._config.overlay_color = hex_val
        self._sync_overlay_style()
        self._apply_accent()
        icon = _create_app_icon(hex_val)
        self.setWindowIcon(icon)
        self._tray.setIcon(icon)
        if self._room is not None:
            self._room.set_color(hex_val)
        self._config.save()

    def _on_trail_toggled(self, checked: bool) -> None:
        self._config.show_trail = checked
        self._sync_overlay_style()
        self._refresh_tiles()
        self._config.save()

    def _on_size_changed(self, val: int) -> None:
        self._config.overlay_size = int(val)
        self._sync_overlay_style()
        self._config.save()

    def _on_opacity_changed(self, val: int) -> None:
        self._config.overlay_opacity = val / 100.0
        self._sync_overlay_style()
        self._refresh_tiles()
        self._config.save()

    def _on_smoothing_changed(self, val: int) -> None:
        self._config.smoothing = val / 100.0
        self._tracker.set_smoothing(self._config.smoothing)
        self._config.save()

    def _on_head_gain_changed(self, val: int) -> None:
        self._config.head_gain = val / 100.0
        self._tracker.set_head_gain(self._config.head_gain)
        self._config.save()

    # --- Markers on screen ---

    def _own_marker_shown(self) -> bool:
        """A guest's own marker comes back inside the stream, so it starts hidden in a room."""
        return self._guest_marker_shown if self._room_state.role == "guest" else self._config.overlay_enabled

    def _refresh_overlay(self) -> None:
        own = self._own_marker_shown() and not self._paused
        self._overlay.set_own_visible(own)
        self._overlay.setVisible((own or bool(self._room_state.peers)) and not self._calibrating)

    def toggle_overlay(self) -> None:
        if self._room_state.role == "guest":
            self._guest_marker_shown = not self._guest_marker_shown
        else:
            self._config.overlay_enabled = not self._config.overlay_enabled
            self._config.save()
        self._refresh_overlay()
        self._refresh_toggles()

    def toggle_pause(self) -> None:
        self._paused = not self._paused
        self._tracker.set_paused(self._paused)
        self._refresh_overlay()
        self._refresh_toggles()
        self._refresh_status()

    # --- Room ---

    def _screen_size(self) -> tuple[int, int]:
        size = self._get_selected_screen().geometry().size()
        return size.width(), size.height()

    def _on_open_room(self, name: str) -> None:
        self._start_room(name)

    def _on_join_room(self, name: str, invite: Invite) -> None:
        self._start_room(name, invite)

    def _start_room(self, name: str, invite: Optional[Invite] = None) -> None:
        if self._room is not None:
            return
        self._config.room_name = name
        self._config.save()
        self._guest_marker_shown = False
        self._room = RoomLink(
            name=name,
            color=self._config.overlay_color,
            screen=self._screen_size(),
            invite=invite,
            identity_path=ROOM_PATH,
        )
        self._room.changed.connect(self._on_room_changed)
        self._room.peer_gaze.connect(self._overlay.update_guest_gaze)
        self._room.finished.connect(self._on_room_finished)
        self._on_room_changed(self._room.state)
        self._room.start()

    def _leave_room(self) -> None:
        if self._room is not None:
            self._room.stop()

    def _on_kick(self, peer: Peer) -> None:
        if self._room is not None:
            self._room.kick(peer.id)
            self._show_notice(f"{peer.name} çıkarıldı, oda kodu yenilendi")

    def _on_room_changed(self, state: RoomState) -> None:
        previous, self._room_state = self._room_state, state
        if state.role == "host" and previous.role == "host":
            before, after = {p.id for p in previous.peers}, {p.id for p in state.peers}
            for peer in state.peers:
                if peer.id not in before:
                    self._show_notice(f"{peer.name} odaya katıldı", "users")
            for peer in previous.peers:
                if peer.id not in after and self._notice is None:
                    self._show_notice(f"{peer.name} odadan ayrıldı", "users", theme.TEXT_MUTED)
            if state.error and state.error != previous.error:
                self._show_notice(state.error, "alert", theme.WARN, WARNING_NOTICE_MS)
        elif state.error:
            self._show_notice(state.error.partition(". ")[0].rstrip("."), "alert", theme.WARN, WARNING_NOTICE_MS)
        self._overlay.set_guests((p.id, p.name, p.color) for p in state.peers)
        self._overlay.set_own_name(self._config.room_name if state.peers else "")
        self._refresh_room()
        self._refresh_overlay()
        self._refresh_toggles()

    def _refresh_room(self) -> None:
        state = self._room_state
        self._room_panel.show_state(state, f"Ekran {self._config.monitor_index + 1}")
        active = state.role and state.phase != "connecting"
        self._tabs[1].setText(f"Oda ({len(state.peers) + 1})" if state.role == "host" and active else
                              "Oda (bağlı)" if active else "Oda")

    def _on_room_finished(self) -> None:
        self._room = None

    def recenter_gaze(self) -> None:
        if self._tracker.recenter_now():
            self._show_notice("Merkez hizalandı")
        else:
            self._show_notice("Ortalamak için önce kalibre et", "alert", theme.WARN)

    def start_calibration(self) -> None:
        if self._calibrating:
            return
        if self._paused:
            self.toggle_pause()

        self._calibrating = True
        self._refresh_overlay()

        cal_win = CalibrationWindow(
            screen=self._get_selected_screen(),
            calibrator=self._calibrator,
            mode=self._config.calibration_mode,
            accent_color=self._config.overlay_color,
            head_gain=self._config.head_gain,
        )
        self._calibration_window = cal_win
        self._tracker.observation_ready.connect(cal_win.on_observation)
        self._tracker.frame_ready.connect(cal_win.on_frame)
        self._tracker.reading_ready.connect(cal_win.on_reading)
        cal_win.preparing_changed.connect(self._on_preparing_changed)
        cal_win.calibration_completed.connect(self._on_calibration_completed)
        cal_win.calibration_cancelled.connect(self._on_calibration_cancelled)
        cal_win.start()

    def _on_preparing_changed(self, preparing: bool) -> None:
        """The check before calibration shows the camera even when the panel's preview is off."""
        self._tracker.set_measure_camera(preparing)
        self._tracker.set_show_preview(preparing or (self._config.show_preview and self.isVisible()))

    def _cleanup_calibration_window(self) -> None:
        if self._calibration_window is not None:
            self._on_preparing_changed(False)
            for signal, slot in (
                (self._tracker.observation_ready, self._calibration_window.on_observation),
                (self._tracker.frame_ready, self._calibration_window.on_frame),
                (self._tracker.reading_ready, self._calibration_window.on_reading),
            ):
                try:
                    signal.disconnect(slot)
                except TypeError:
                    pass
            self._calibration_window.deleteLater()
            self._calibration_window = None
        self._calibrating = False
        self._refresh_overlay()

    def _on_calibration_completed(self, summary: CalibrationSummary) -> None:
        self._cleanup_calibration_window()
        self._refresh_calibration()
        quality = _QUALITY_TEXT.get(summary.quality_label, summary.quality_label)
        self._show_notice(f"Kalibrasyon bitti: {quality.lower()}")

    def _on_calibration_cancelled(self, reason: str) -> None:
        self._cleanup_calibration_window()
        self._refresh_calibration()  # a result that could not be written is still in use
        self._show_notice(reason, "alert", theme.WARN)

    def hide_to_tray(self) -> None:
        self.hide()
        self._tracker.set_show_preview(False)
        self._tray.showMessage(
            "EyeTracker Overlay",
            "Takip arka planda sürüyor. Paneli tepsi simgesinden açabilirsin.",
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
        room = self._room
        if room is not None:
            room.stop()
        self._tracker.stop()
        self._tracker.wait(2000)
        if room is not None:
            room.wait(5000)
        self._overlay.close()
        self._tray.hide()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        # Window manager scripts that restore a remembered size ignore the minimum size and
        # would cut the panel off. Capped, so a tiling window manager wins in the end.
        needed = self.minimumSizeHint()
        too_small = event.size().width() < needed.width() or event.size().height() < needed.height()
        if too_small and self._size_corrections < 3:
            self._size_corrections += 1
            QTimer.singleShot(0, lambda: self.resize(self.size().expandedTo(self._default_size)))

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self._shutdown()
        event.accept()
        self._app.quit()
