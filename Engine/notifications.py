from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from queue import Empty, Full, Queue
from threading import RLock
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Notification:
    event_type: str
    message: str
    symbol: str | None = None
    timestamp: int | None = None
    sequence_id: str | None = None
    state: str | None = None
    direction: str | None = None
    reason_code: str | None = None
    relevant_zone: str | None = None
    candle_close_timestamp: int | None = None
    trade_id: str | None = None


class Notifier(Protocol):
    def notify(self, notification: Notification) -> None: ...


class ConsoleNotifier:
    def __init__(self, writer: ConsoleWriter | None = None) -> None:
        self.writer = writer or ConsoleWriter()

    def notify(self, notification: Notification) -> None:
        symbol = f" [{notification.symbol}]" if notification.symbol else ""
        self.writer.write(
            f"ATLAS {notification.event_type}{symbol}: {notification.message}"
        )


class FileNotifier:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        logger_name = f"atlas.notifications.{self.path.resolve()}"
        self._logger = logging.getLogger(logger_name)
        self._logger.propagate = False
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            handler = RotatingFileHandler(
                self.path,
                maxBytes=5 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)

    def notify(self, notification: Notification) -> None:
        timestamp = notification.timestamp or int(
            datetime.now(timezone.utc).timestamp() * 1000
        )
        moment = datetime.fromtimestamp(timestamp / 1000, timezone.utc).isoformat()
        symbol = notification.symbol or "runtime"
        self._logger.info(
            "%s | %s | %s | sequence=%s | trade=%s | reason=%s | %s",
            moment,
            notification.event_type,
            symbol,
            notification.sequence_id or "-",
            notification.trade_id or "-",
            notification.reason_code or "-",
            notification.message,
        )


class ConsoleWriter:
    """Serializes intentional console writes from a single renderer."""

    def __init__(self) -> None:
        self._lock = RLock()

    def write(self, message: str = "") -> None:
        with self._lock:
            print(message)


class NotificationQueue:
    """Thread-safe bridge between background work and the CLI renderer."""

    def __init__(self, *, maximum_size: int = 1_000) -> None:
        self._queue: Queue[Notification] = Queue(maxsize=maximum_size)

    def put(self, notification: Notification) -> None:
        try:
            self._queue.put_nowait(notification)
        except Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except Empty:
                pass
            self._queue.put_nowait(notification)

    def drain(self, *, limit: int = 100) -> tuple[Notification, ...]:
        items: deque[Notification] = deque()
        while len(items) < limit:
            try:
                items.append(self._queue.get_nowait())
            except Empty:
                break
            else:
                self._queue.task_done()
        return tuple(items)

    def empty(self) -> bool:
        return self._queue.empty()


class QueueNotifier:
    def __init__(self, queue: NotificationQueue) -> None:
        self.queue = queue

    def notify(self, notification: Notification) -> None:
        self.queue.put(notification)


class DeduplicatingNotifier:
    """Suppresses unchanged scanner chatter while preserving trade events."""

    _ALWAYS_DELIVER = frozenset(
        {
            "PAPER_TRADE_OPENED",
            "PENDING_ENTRY",
            "PENDING_ORDER",
            "FILL",
            "PARTIAL_TP",
            "TP1_HIT",
            "TARGET_HIT",
            "CLOSED_TP2",
            "STOPPED",
            "BREAK_EVEN",
            "BREAK_EVEN_EXIT",
            "TRAILING",
            "INVALIDATED",
            "EXPIRED",
            "CANCELLED",
        }
    )

    def __init__(self, notifier: Notifier, *, reminder_after_ms: int = 900_000) -> None:
        self.notifier = notifier
        self.reminder_after_ms = reminder_after_ms
        self._last_seen: dict[tuple[object, ...], int] = {}
        self._lock = RLock()

    def notify(self, notification: Notification) -> None:
        if notification.event_type in self._ALWAYS_DELIVER or notification.trade_id:
            self.notifier.notify(notification)
            return
        timestamp = notification.timestamp or int(
            datetime.now(timezone.utc).timestamp() * 1000
        )
        key = (
            notification.event_type,
            notification.symbol,
            notification.sequence_id,
            notification.state,
            notification.direction,
            notification.reason_code,
            notification.relevant_zone,
            notification.candle_close_timestamp,
            notification.message,
        )
        with self._lock:
            previous = self._last_seen.get(key)
            if previous is not None and timestamp - previous < self.reminder_after_ms:
                return
            self._last_seen[key] = timestamp
        self.notifier.notify(notification)


class CompositeNotifier:
    def __init__(self, notifiers: tuple[Notifier, ...] = ()) -> None:
        self.notifiers = notifiers

    def notify(self, notification: Notification) -> None:
        for notifier in self.notifiers:
            try:
                notifier.notify(notification)
            except (OSError, UnicodeError):
                continue


class NullNotifier:
    def notify(self, notification: Notification) -> None:
        del notification
