"""Room page of the control panel: open a room, join one, and see who is in it."""

from __future__ import annotations

import html
from typing import Optional

from PyQt6.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLineEdit, QStackedLayout, QVBoxLayout, QWidget

from ..room import MAX_NAME, Invite, InviteError, Peer, RoomState, clean_name
from . import theme
from .widgets import button, field, label, set_button_icon

_COPIED_MS = 2000


def path_text(direct: Optional[bool], rtt_ms: Optional[int]) -> str:
    if direct is None or rtt_ms is None:
        return "bağlanıyor"
    return f"{'doğrudan' if direct else 'relay ile'} · {rtt_ms} ms"


class ColorDot(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(12, 20)
        self.color = theme.TEXT

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self.color))
        painter.drawEllipse(QPointF(self.width() / 2, self.height() / 2), 5, 5)


class _PeerRow(QWidget):
    def __init__(self, on_kick) -> None:
        super().__init__()
        self._peer: Optional[Peer] = None
        self._dot = ColorDot()
        self._name = label()
        self._path = label("", "Caption")
        self._kick = button("", "x", "Icon", lambda: on_kick(self._peer))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(theme.SPACE_2)
        row.addWidget(self._dot)
        row.addWidget(self._name, 1)
        row.addWidget(self._path)
        row.addWidget(self._kick)

    def show_peer(self, peer: Peer) -> None:
        self._peer = peer
        self._dot.color = peer.color
        self._dot.update()
        self._name.setText(self.fontMetrics().elidedText(peer.name, Qt.TextElideMode.ElideRight, 120))
        # Tooltips have no plain-text mode, and the name comes from someone else's computer.
        self._name.setToolTip(f"<span>{html.escape(peer.name)}</span>")
        self._path.setText(path_text(peer.direct, peer.rtt_ms))
        self._kick.setAccessibleName(f"{peer.name} kişisini odadan çıkar")
        self._kick.setToolTip("Odadan çıkar ve oda kodunu yenile")


class RoomPanel(QWidget):
    open_requested = pyqtSignal(str)  # name
    join_requested = pyqtSignal(str, object)  # name, Invite
    leave_requested = pyqtSignal()
    kick_requested = pyqtSignal(object)  # Peer

    def __init__(self, name: str) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._pages = QStackedLayout(self)
        self._pages.setContentsMargins(0, 0, 0, 0)
        self._rows: list[_PeerRow] = []
        self._copied = QTimer(self)
        self._copied.setSingleShot(True)
        self._copied.timeout.connect(self._reset_copy)
        for page in (self._build_start(name), self._build_wait(), self._build_host(), self._build_guest()):
            self._pages.addWidget(page)

    @staticmethod
    def _page() -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(theme.SPACE_3)
        return page, column

    def _build_start(self, name: str) -> QWidget:
        page, column = self._page()
        self._name = QLineEdit(name)
        self._name.setMaxLength(MAX_NAME)
        self._error = label("", "Error", wrap=True)
        self._error.setMinimumHeight(32)
        self._error.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._code = QLineEdit()
        self._code.setPlaceholderText("EYE1.")
        self._code.returnPressed.connect(self._join)

        column.addWidget(
            label("Yayını izleyenlerin nereye baktığı, yayını açanın ekranında görünür.", "Caption", wrap=True)
        )
        column.addLayout(field("İşaretçinin altında yazacak ad", self._name))
        column.addSpacing(theme.SPACE_3)
        column.addWidget(label("Yayını sen açıyorsan", "Heading"))
        column.addWidget(button("Oda aç", "users", "", self._open))
        column.addSpacing(theme.SPACE_3)
        column.addWidget(label("Yayını izliyorsan", "Heading"))
        column.addLayout(field("Yayıncıdan aldığın oda kodu", self._code))
        column.addWidget(button("Odaya katıl", "", "", self._join))
        column.addWidget(self._error)
        column.addStretch(1)
        column.addWidget(
            label(
                "Yalnızca bakış noktası ve adın gönderilir, kamera görüntüsü gönderilmez. "
                "Bağlantı doğrudan kurulduğu için odadakiler IP adresini görebilir.",
                "Caption",
                wrap=True,
            )
        )
        return page

    def _build_wait(self) -> QWidget:
        page, column = self._page()
        self._wait_title = label("", "Heading")
        column.addWidget(self._wait_title)
        column.addWidget(label("Birkaç saniye sürebilir.", "Caption"))
        column.addWidget(button("Vazgeç", "", "", self.leave_requested.emit))
        column.addStretch(1)
        return page

    def _build_host(self) -> QWidget:
        page, column = self._page()
        self._shown_code = QLineEdit()
        self._shown_code.setReadOnly(True)
        self._copy = button("Kopyala", "copy", "", self._copy_code)
        self._copy.setMinimumWidth(116)
        column.addWidget(label("Odan açık", "Heading"))
        column.addLayout(field("Oda kodu", self._shown_code, self._copy))
        column.addWidget(label("Kodu yalnızca katılmasını istediklerine gönder.", "Caption", wrap=True))
        column.addSpacing(theme.SPACE_3)
        self._people = label("", "Heading")
        self._empty = label("Henüz kimse katılmadı.", "Muted")
        self._list = QVBoxLayout()
        self._list.setSpacing(theme.SPACE_1)
        column.addWidget(self._people)
        column.addWidget(self._empty)
        column.addLayout(self._list)
        column.addStretch(1)
        column.addWidget(label("Discord'da pencereyi değil, bu ekranın tamamını paylaş.", "Caption", wrap=True))
        column.addWidget(button("Odayı kapat", "", "", self.leave_requested.emit))
        return page

    def _build_guest(self) -> QWidget:
        page, column = self._page()
        self._guest_title = label("", "Heading")
        self._guest_path = label("", "Caption")
        self._own_dot = ColorDot()
        own = QHBoxLayout()
        own.setSpacing(theme.SPACE_2)
        own.addWidget(self._own_dot)
        own.addWidget(label("Yayında bu renkle görünüyorsun."), 1)
        column.addWidget(self._guest_title)
        column.addWidget(self._guest_path)
        column.addLayout(own)
        column.addSpacing(theme.SPACE_3)
        column.addWidget(label("Doğru yeri göstermesi için", "Heading"))
        self._guest_steps = label("", "", wrap=True)
        column.addWidget(self._guest_steps)
        column.addWidget(
            label("Kendi işaretçin bu ekranda gizli, çünkü yayının içinde zaten görünüyor.", "Caption", wrap=True)
        )
        column.addStretch(1)
        column.addWidget(button("Odadan ayrıl", "", "", self.leave_requested.emit))
        return page

    # --- State ---

    def show_state(self, state: RoomState, screen_name: str) -> None:
        if not state.role:
            self._error.setText(state.error)
            self._show_page(0)
        elif state.phase == "connecting":
            self._wait_title.setText("Oda açılıyor" if state.role == "host" else "Odaya bağlanılıyor")
            self._show_page(1)
        elif state.role == "host":
            self._show_host(state)
            self._show_page(2)
        else:
            self._guest_title.setText(f"Yayıncı: {state.host_name or 'adsız'}")
            self._guest_path.setText(
                "Bağlantı koptu, yeniden deneniyor."
                if state.phase == "reconnecting"
                else f"Bağlı, {path_text(state.direct, state.rtt_ms)}"
            )
            self._own_dot.color = state.color
            self._own_dot.update()
            self._guest_steps.setText(
                f"1. Yayını {screen_name} üzerinde tam ekran yap.\n2. Bu ekran için kalibre et."
            )
            self._show_page(3)

    def _show_page(self, index: int) -> None:
        if index != self._pages.currentIndex():
            self._pages.setCurrentIndex(index)
            self.setFocus()  # Qt would focus the new page's button, and a stray space would press it

    def _show_host(self, state: RoomState) -> None:
        if self._shown_code.text() != state.code:
            self._shown_code.setText(state.code)
            self._shown_code.setCursorPosition(0)
            self._reset_copy()
        count = len(state.peers)
        self._people.setText(f"Katılanlar ({count})" if count else "Katılanlar")
        self._empty.setVisible(not count)
        while len(self._rows) < count:
            row = _PeerRow(self.kick_requested.emit)
            self._rows.append(row)
            self._list.addWidget(row)
        for i, row in enumerate(self._rows):
            row.setVisible(i < count)
            if i < count:
                row.show_peer(state.peers[i])

    def _copy_code(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._shown_code.text())
        self._copy.setText("Kopyalandı")
        set_button_icon(self._copy, "check")
        self._copied.start(_COPIED_MS)

    def _reset_copy(self) -> None:
        self._copy.setText("Kopyala")
        set_button_icon(self._copy, "copy")

    def _valid_name(self) -> str:
        name = clean_name(self._name.text())
        if not name:
            self._error.setText("Önce adını yaz.")
            self._name.setFocus()
        return name

    def _open(self) -> None:
        name = self._valid_name()
        if name:
            self.open_requested.emit(name)

    def _join(self) -> None:
        name = self._valid_name()
        if not name:
            return
        try:
            invite = Invite.decode(self._code.text())
        except InviteError as exc:
            self._error.setText(str(exc))
            self._code.setFocus()
            return
        self.join_requested.emit(name, invite)
