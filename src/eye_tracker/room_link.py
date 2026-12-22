"""Connects the people in a room directly over iroh (QUIC, end-to-end encrypted).

Nobody needs a static address or an open port: the invite names the host's public key and
iroh finds a route to it, through a relay when the networks allow no direct one.

Each guest keeps one connection to the host. A stream carries the handshake and rare changes
as JSON; gaze goes as datagrams, because a late position is worth less than the next one.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
import hmac
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Coroutine, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from .room import (
    MAX_GUESTS,
    Invite,
    InviteError,
    Peer,
    RoomIdentity,
    RoomState,
    assign_colors,
    clean_color,
    clean_name,
    clean_screen,
    pack_gaze,
    unpack_gaze,
)

ALPN = b"eyetracker/room/1"

# Close codes: why the host ended a connection. Anything else counts as a lost connection.
CLOSED, KICKED, DENIED, FULL = 1, 2, 3, 4
UNFINISHED = 5  # the handshake was cut short; says nothing about the code, so trying again is fine
_END_MESSAGES = {
    CLOSED: "Oda kapatıldı.",
    KICKED: "Yayıncı seni odadan çıkardı.",
    DENIED: "Oda kodu artık geçerli değil. Yenisini iste.",
    FULL: "Oda dolu.",
}

_ONLINE_TIMEOUT = 30.0
_CONNECT_TIMEOUT = 20.0
_HANDSHAKE_TIMEOUT = 10.0
_HELLO_TIMEOUT = 4.0  # once connected, a real guest says hello at once
_WRITE_TIMEOUT = 10.0
_RECONNECT_WINDOW = 120.0
_PATH_INTERVAL = 2.0
_MAX_MESSAGE = 2048
_MAX_HANDSHAKES = 32
# A guest cannot flood the host with updates.
_MIN_GAZE_GAP = 0.008
_CHANGE_INTERVAL = 0.25


class _RoomError(Exception):
    """Ends the room; the message is shown to the user."""


class Network:
    """How endpoints are set up and found; tests replace it to stay on this computer."""

    def options(self, **kwargs: Any) -> Any:
        import iroh

        return iroh.EndpointOptions(preset=iroh.preset_n0(), **kwargs)

    async def online(self, endpoint: Any) -> None:
        await asyncio.wait_for(endpoint.online(), _ONLINE_TIMEOUT)

    def address(self, host: bytes) -> Any:
        import iroh

        return iroh.EndpointAddr(iroh.EndpointId.from_bytes(host), None, [])


@dataclass
class _Guest:
    connection: Any
    send: Any
    name: str
    wanted_color: str
    color: str = ""
    last_sequence: int = -1
    last_gaze: float = 0.0
    outbox: dict[str, Any] = field(default_factory=dict)  # latest values not sent yet
    wake: asyncio.Event = field(default_factory=asyncio.Event)


async def _write(stream: Any, message: dict[str, Any]) -> None:
    data = json.dumps(message, ensure_ascii=False).encode()
    await stream.write_all(len(data).to_bytes(2, "big") + data)


async def _read(stream: Any) -> dict[str, Any]:
    size = int.from_bytes(await stream.read_exact(2), "big")
    if size > _MAX_MESSAGE:
        raise ValueError("message too long")
    message = json.loads(await stream.read_exact(size))
    if not isinstance(message, dict):
        raise ValueError("not an object")
    return message


def _close_code(connection: Any) -> Optional[int]:
    # iroh offers the code only as text: "closed by peer: 2", or "... reason (code 2)".
    match = re.search(r"closed by peer: (?:.*\(code )?(\d+)\)?$", connection.close_reason() or "", re.DOTALL)
    return int(match.group(1)) if match else None


def _path(connection: Any) -> tuple[Optional[bool], Optional[int]]:
    selected = next((p for p in connection.paths() if p.is_selected), None)
    return (None, None) if selected is None else (not selected.is_relay, int(selected.rtt_ms))


class RoomLink(QThread):
    """One room, hosted or joined. Runs its own asyncio loop; every public method is thread-safe."""

    changed = pyqtSignal(object)  # RoomState
    peer_gaze = pyqtSignal(str, float, float, bool)  # peer id, x, y, visible

    def __init__(
        self,
        *,
        name: str,
        color: str,
        screen: tuple[int, int],
        invite: Optional[Invite] = None,
        identity_path: Optional[Path] = None,
        network: Optional[Network] = None,
    ) -> None:
        """Joins the room of `invite`, or hosts one with the identity kept in `identity_path`."""
        super().__init__()
        self._name = clean_name(name)
        self._color = clean_color(color)
        self._screen = screen
        self._invite = invite
        self._identity_path = identity_path
        self._identity = RoomIdentity()
        self._network = network or Network()
        self._state = RoomState(role="guest" if invite else "host", phase="connecting")
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop: Optional[asyncio.Event] = None
        self._stop_requested = False
        self._endpoint: Any = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._guests: dict[str, _Guest] = {}
        self._handshakes: list[asyncio.Task[Any]] = []  # oldest first
        self._connection: Any = None
        self._control: Any = None
        self._sequence = 0

    @property
    def state(self) -> RoomState:
        return self._state

    # --- Called from the window ---

    def stop(self) -> None:
        self._stop_requested = True
        self._call(lambda: self._stop.set() if self._stop else None)

    def send_gaze(self, x: float, y: float, visible: bool) -> None:
        self._call(self._send_gaze, x, y, visible)

    def set_color(self, color: str) -> None:
        self._call(self._change_color, clean_color(color))

    def set_screen(self, screen: tuple[int, int]) -> None:
        self._call(self._change_screen, screen)

    def kick(self, peer_id: str) -> None:
        self._call(self._kick, peer_id)

    def _call(self, func: Callable[..., Any], *args: Any) -> None:
        loop = self._loop
        if loop is not None:
            try:
                loop.call_soon_threadsafe(func, *args)
            except RuntimeError:
                pass  # the loop closed in the meantime

    # --- Thread ---

    def run(self) -> None:
        try:
            asyncio.run(self._main())
        finally:
            self._loop = None

    async def _main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        if self._stop_requested:
            self._stop.set()
        self._set(self._state)
        error = ""
        role = asyncio.ensure_future(self._join() if self._invite else self._host())
        stop = asyncio.ensure_future(self._stop.wait())
        await asyncio.wait({role, stop}, return_when=asyncio.FIRST_COMPLETED)
        if role.done():
            exc = role.exception()
            if isinstance(exc, _RoomError):
                error = str(exc)
            elif isinstance(exc, ImportError):
                error = "iroh paketi yüklenemedi. Proje klasöründe kurulumu yenile (uv sync)."
            elif exc is not None:
                error = f"Bağlantı hatası: {self._describe(exc)}"
        for task in (role, stop, *self._tasks):
            task.cancel()
        await asyncio.gather(role, stop, *self._tasks, return_exceptions=True)
        for guest in self._guests.values():
            self._close(guest.connection, CLOSED)
        if self._connection is not None:
            self._close(self._connection, CLOSED)
        if self._endpoint is not None:
            try:
                await asyncio.wait_for(self._endpoint.close(), 3.0)
            except Exception:
                pass  # leaving anyway; the peers time out
        self._set(RoomState(error=error))

    @staticmethod
    def _describe(exc: BaseException) -> str:
        message = getattr(exc, "message", None)
        return (message() if callable(message) else str(exc)).split("\n")[0][:120] or type(exc).__name__

    def _set(self, state: RoomState) -> None:
        self._state = state
        self.changed.emit(state)

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._forget)
        return task

    def _forget(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled():
            task.exception()  # a dropped connection ends its task; the owner has already reacted

    @staticmethod
    def _close(connection: Any, code: int) -> None:
        try:
            connection.close(code, b"")
        except Exception:
            pass  # already closed

    async def _bind(self, **options: Any) -> None:
        import iroh

        self._endpoint = await iroh.Endpoint.bind(self._network.options(**options))

    # --- Host ---

    async def _host(self) -> None:
        import iroh

        if self._identity_path is not None:
            self._identity = RoomIdentity.load(self._identity_path)
        if self._identity.key is None:
            self._identity.key = iroh.SecretKey.generate().to_bytes()
            self._save_identity()
        await self._bind(secret_key=self._identity.key, alpns=[ALPN])
        try:
            await self._network.online(self._endpoint)
        except asyncio.TimeoutError:
            raise _RoomError("İnternete ulaşılamadı. Bağlantını kontrol edip yeniden dene.") from None
        self._set(replace(self._state, phase="open", code=self._code()))
        self._spawn(self._watch_guest_paths())
        while True:
            incoming = await self._endpoint.accept_next()
            if incoming is None:
                raise _RoomError("Oda bağlantısı kapandı.")
            if len(self._handshakes) >= _MAX_HANDSHAKES:
                # Someone who connects and stays silent must not keep others out.
                self._handshakes.pop(0).cancel()
            self._handshakes.append(self._spawn(self._serve(incoming)))

    def _code(self) -> str:
        return Invite(self._endpoint.id().to_bytes(), self._identity.secret).encode()

    def _save_identity(self) -> bool:
        """False when an outdated identity is left on disk and would come back on the next start."""
        if self._identity_path is None:
            return True
        try:
            self._identity.save(self._identity_path)
        except OSError:
            try:
                self._identity_path.unlink(missing_ok=True)  # the next start makes a new one
            except OSError:
                return False
        return True

    async def _serve(self, incoming: Any) -> None:
        """One guest, from handshake to disconnect."""
        try:
            async with asyncio.timeout(_HANDSHAKE_TIMEOUT):  # keeps the current task, unlike wait_for on 3.11
                admitted = await self._admit(incoming)
        finally:
            self._end_handshake()
        if admitted is None:
            return
        peer_id, guest, recv = admitted
        try:
            await _first_done(
                self._read_guest_gaze(peer_id, guest), self._read_guest_changes(guest, recv), self._write_guest(guest)
            )
        finally:
            self._close(guest.connection, CLOSED)
            if self._guests.get(peer_id) is guest:
                del self._guests[peer_id]
                self._refresh_guests()

    def _end_handshake(self) -> None:
        """From here on the current task can no longer be dropped to make room."""
        task = asyncio.current_task()
        if task in self._handshakes:
            self._handshakes.remove(task)

    async def _admit(self, incoming: Any) -> Optional[tuple[str, _Guest, Any]]:
        connection = await (await incoming.accept()).connect()
        try:
            async with asyncio.timeout(_HELLO_TIMEOUT):
                stream = await connection.accept_bi()
                recv = stream.recv()
                hello = await _read(recv)
            given = hello.get("secret")
            if not isinstance(given, str) or not hmac.compare_digest(
                given.encode(), self._identity.secret.hex().encode()
            ):
                self._close(connection, DENIED)
                return None
            self._end_handshake()
            peer_id = str(connection.remote_id())
            previous = self._guests.pop(peer_id, None)  # reconnected before the old link timed out
            if previous is not None:
                self._close(previous.connection, CLOSED)
            if len(self._guests) >= MAX_GUESTS:
                self._close(connection, FULL)
                return None
            guest = _Guest(
                connection, stream.send(), clean_name(hello.get("name")) or "Misafir", clean_color(hello.get("color"))
            )
            self._guests[peer_id] = guest
            self._refresh_guests()
            await _write(
                guest.send,
                {"host": self._name, "screen": list(self._screen), "color": guest.color},
            )
            return peer_id, guest, recv
        except BaseException:
            self._close(connection, UNFINISHED)
            peer_id = str(connection.remote_id())
            if peer_id in self._guests and self._guests[peer_id].connection is connection:
                del self._guests[peer_id]
                self._refresh_guests()
            raise

    async def _read_guest_gaze(self, peer_id: str, guest: _Guest) -> None:
        while True:
            gaze = unpack_gaze(await guest.connection.read_datagram())
            now = time.monotonic()
            if gaze is None or gaze[0] <= guest.last_sequence or now - guest.last_gaze < _MIN_GAZE_GAP:
                continue
            guest.last_sequence, x, y, visible = gaze
            guest.last_gaze = now
            self.peer_gaze.emit(peer_id, x, y, visible)

    async def _read_guest_changes(self, guest: _Guest, recv: Any) -> None:
        while True:
            message = await _read(recv)
            color = clean_color(message.get("color", guest.wanted_color))
            if color != guest.wanted_color:
                guest.wanted_color = color
                self._refresh_guests()
            await asyncio.sleep(_CHANGE_INTERVAL)

    @staticmethod
    async def _write_guest(guest: _Guest) -> None:
        """The only writer to a guest. One who stops reading is dropped, not queued for."""
        while True:
            await guest.wake.wait()
            guest.wake.clear()
            message, guest.outbox = guest.outbox, {}
            await asyncio.wait_for(_write(guest.send, message), _WRITE_TIMEOUT)

    def _refresh_guests(self) -> None:
        """Hand out colors again and publish the list."""
        guests = list(self._guests.items())
        colors = assign_colors(self._color, (g.wanted_color for _id, g in guests))
        for (_id, guest), color in zip(guests, colors):
            if guest.color and guest.color != color:
                self._tell(guest, {"color": color})
            guest.color = color
        self._publish_guests()

    def _publish_guests(self) -> None:
        peers = tuple(Peer(i, g.name, g.color, *_path(g.connection)) for i, g in self._guests.items())
        if peers != self._state.peers:
            self._set(replace(self._state, peers=peers))

    async def _watch_guest_paths(self) -> None:
        while True:
            await asyncio.sleep(_PATH_INTERVAL)
            self._publish_guests()

    @staticmethod
    def _tell(guest: _Guest, message: dict[str, Any]) -> None:
        guest.outbox.update(message)
        guest.wake.set()

    def _kick(self, peer_id: str) -> None:
        guest = self._guests.pop(peer_id, None)
        if guest is None:
            return
        self._close(guest.connection, KICKED)
        # They still have the old code, so it must stop working. The others get the new one.
        self._identity.renew_secret()
        saved = self._save_identity()
        for other in self._guests.values():
            self._tell(other, {"secret": self._identity.secret.hex()})
        error = "" if saved else "Yeni oda kodu kaydedilemedi. Uygulamayı yeniden açarsan eski kod yine geçerli olur."
        self._state = replace(self._state, code=self._code(), error=error)
        self._refresh_guests()

    # --- Guest ---

    async def _join(self) -> None:
        assert self._invite is not None
        await self._bind()
        try:
            address = self._network.address(self._invite.host)
        except Exception:
            raise _RoomError("Oda kodu bozuk. Tamamını kopyala.") from None
        joined = False
        lost_at = 0.0
        delay = 1.0
        while True:
            try:
                recv = await asyncio.wait_for(self._enter(address), _CONNECT_TIMEOUT)
                joined, lost_at, delay = True, 0.0, 1.0
                await _first_done(self._read_host_changes(recv), self._watch_host_path(), self._connection.closed())
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # why it ended is read from the connection below
            code = _close_code(self._connection) if self._connection is not None else None
            if code in _END_MESSAGES:
                raise _RoomError(_END_MESSAGES[code])
            if self._connection is not None:
                self._close(self._connection, CLOSED)
            self._connection = self._control = None
            if not joined:
                raise _RoomError("Odaya ulaşılamadı. Yayıncının odası açık mı?")
            now = time.monotonic()
            lost_at = lost_at or now
            if now - lost_at > _RECONNECT_WINDOW:
                raise _RoomError("Odayla bağlantı koptu.")
            self._set(replace(self._state, phase="reconnecting", direct=None, rtt_ms=None))
            await asyncio.sleep(delay)
            delay = min(delay * 2, 10.0)

    async def _enter(self, address: Any) -> Any:
        assert self._invite is not None
        self._connection = await self._endpoint.connect(address, ALPN)
        stream = await self._connection.open_bi()
        self._control = stream.send()
        recv = stream.recv()
        await _write(self._control, {"secret": self._invite.secret.hex(), "name": self._name, "color": self._color})
        self._set(replace(self._state, phase="open", **self._host_fields(await _read(recv))))
        return recv

    def _host_fields(self, message: dict[str, Any]) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if "host" in message:
            fields["host_name"] = clean_name(message["host"])
        if "screen" in message:
            fields["screen"] = clean_screen(message["screen"])
        if "color" in message:
            fields["color"] = clean_color(message["color"])
        return fields

    async def _read_host_changes(self, recv: Any) -> None:
        assert self._invite is not None
        while True:
            message = await _read(recv)
            if isinstance(message.get("secret"), str):
                self._invite = replace(self._invite, secret=bytes.fromhex(message["secret"]))
            self._set(replace(self._state, **self._host_fields(message)))

    async def _watch_host_path(self) -> None:
        while True:
            direct, rtt = _path(self._connection)
            if (direct, rtt) != (self._state.direct, self._state.rtt_ms):
                self._set(replace(self._state, direct=direct, rtt_ms=rtt))
            await asyncio.sleep(_PATH_INTERVAL)

    # --- Changes from the window, on the loop ---

    def _send_gaze(self, x: float, y: float, visible: bool) -> None:
        if self._connection is None or self._state.phase != "open":
            return
        self._sequence += 1
        try:
            self._connection.send_datagram(pack_gaze(self._sequence, x, y, visible))
        except Exception:
            pass  # a lost position; the next one follows in 33 ms

    def _change_color(self, color: str) -> None:
        self._color = color
        if self._invite is None:
            self._refresh_guests()
        elif self._control is not None:
            self._spawn(_write(self._control, {"color": color}))

    def _change_screen(self, screen: tuple[int, int]) -> None:
        self._screen = screen
        if self._invite is None:
            for guest in self._guests.values():
                self._tell(guest, {"screen": list(screen)})


async def _first_done(*coros: Coroutine[Any, Any, Any]) -> None:
    """Run until one of them ends, then cancel the others and raise what it raised."""
    tasks = [asyncio.ensure_future(c) for c in coros]
    try:
        done, _pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


__all__ = ["InviteError", "Network", "RoomLink"]
